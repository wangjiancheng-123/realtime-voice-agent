import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    WebSocket,
    WebSocketDisconnect,
)

from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from conversation.session import SessionState
from conversation.service import ConversationService
from config import Settings


# ============================================================
# FastAPI
# ============================================================

load_dotenv()

vad_model: Any = None
asr_model: Any = None
llm_client: Any = None
tts_client: Any = None
settings: Settings | None = None
asr_executor: ThreadPoolExecutor | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global vad_model, asr_model, llm_client, tts_client, settings, asr_executor

    settings = Settings.from_env()

    # Imports and model construction stay inside startup so importing app.py in
    # pure unit tests does not download models or open external clients.
    from asr.whisper_asr import WhisperASR
    from llm.client import LLMClient
    from tts.edge_tts_client import EdgeTTSClient
    from vad.detector import SileroVAD

    try:
        llm_client = LLMClient(settings.dashscope_api_key, settings.llm_model)
        tts_client = EdgeTTSClient()
        vad_model = SileroVAD()
        asr_model = WhisperASR(settings.whisper_model)
        asr_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="voice-asr",
        )

        yield
    finally:
        if llm_client is not None:
            await llm_client.close()
        if asr_executor is not None:
            asr_executor.shutdown(wait=True, cancel_futures=True)


app = FastAPI(lifespan=lifespan)

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)


conversation_service = ConversationService()

connection_guard = asyncio.Lock()
active_connection = False


# ============================================================
# Audio Config
# ============================================================

SAMPLE_RATE = 16000

# 512 samples * 2 bytes
# 约 32ms
VAD_CHUNK_BYTES = 1024

VAD_THRESHOLD = 0.5

# 3 * 32ms ≈ 96ms
SPEECH_START_FRAMES = 3

# 15 * 32ms ≈ 480ms
SPEECH_END_FRAMES = 15

# 10 * 32ms = 320ms
PRE_ROLL_FRAMES = 10

PARTIAL_INTERVAL = 0.8


# ============================================================
# TTS Chunk Config
# ============================================================

# 强句末标点至少多少字符才能立即切
TTS_STRONG_MIN_CHARS = 8

# 弱停顿标点至少多少字符才能切
TTS_WEAK_MIN_CHARS = 15

# 再长都没标点时强制切
TTS_MAX_CHARS = 35


STRONG_PUNCTUATION = set(
    "。！？!?"
)

WEAK_PUNCTUATION = set(
    "，、；;：:"
)


# ============================================================
# Home
# ============================================================

@app.get("/")
async def home():

    with open(
        "static/index.html",
        "r",
        encoding="utf-8",
    ) as f:

        return HTMLResponse(
            f.read()
        )


# ============================================================
# PCM16 -> Float32
# ============================================================

def bytes_to_float32(
    audio_bytes: bytes,
) -> np.ndarray:

    pcm16 = np.frombuffer(
        audio_bytes,
        dtype=np.int16,
    )

    return (
        pcm16.astype(np.float32)
        / 32768.0
    )


# ============================================================
# TTS Text Segment
#
# 输入：
#   "今天天气不错，下午比较暖和。明天..."
#
# 输出可能：
#   segment = "今天天气不错，下午比较暖和。"
#   remaining = "明天..."
#
# 如果暂时不应该切：
#   segment = None
# ============================================================

def pop_tts_segment(
    text_buffer: str,
):

    if not text_buffer:
        return None, text_buffer


    # 去掉开头无意义空格
    buffer = text_buffer.lstrip()

    if not buffer:
        return None, ""


    # --------------------------------------------------------
    # 从左到右扫描
    # --------------------------------------------------------

    for index, char in enumerate(
        buffer
    ):

        current_text = (
            buffer[:index + 1]
        )

        clean_text = (
            current_text.strip()
        )

        current_length = len(
            clean_text
        )


        # ====================================================
        # 强标点
        #
        # 比如：
        # 。
        # ！
        # ？
        #
        # 至少 8 字再切
        # ====================================================

        if (
            char in STRONG_PUNCTUATION
            and
            current_length
            >= TTS_STRONG_MIN_CHARS
        ):

            remaining = (
                buffer[index + 1:]
            )

            return (
                clean_text,
                remaining,
            )


        # ====================================================
        # 弱标点
        #
        # 比如：
        # ，
        # ；
        #
        # 至少 15 字再切
        # ====================================================

        if (
            char in WEAK_PUNCTUATION
            and
            current_length
            >= TTS_WEAK_MIN_CHARS
        ):

            remaining = (
                buffer[index + 1:]
            )

            return (
                clean_text,
                remaining,
            )


        # ====================================================
        # 最大长度保护
        #
        # 连续 35 字都没有适合的标点，
        # 强制切一次。
        # ====================================================

        if (
            current_length
            >= TTS_MAX_CHARS
        ):

            remaining = (
                buffer[index + 1:]
            )

            return (
                clean_text,
                remaining,
            )


    # 暂时还不够切
    return None, buffer


# ============================================================
# Partial ASR
# ============================================================

async def run_partial_asr(
    websocket: WebSocket,
    session: SessionState,
    audio_snapshot: bytes,
    current_turn_id: int,
):

    try:

        audio_float = (
            bytes_to_float32(
                audio_snapshot
            )
        )


        duration = (
            len(audio_float)
            / SAMPLE_RATE
        )


        if duration < 0.5:
            return


        text = await asyncio.get_running_loop().run_in_executor(
            asr_executor,
            asr_model.transcribe,
            audio_float,
        )


        # ----------------------------------------------------
        # Partial 已经过期
        # ----------------------------------------------------

        if (
            current_turn_id
            != session.turn_id
            or
            not session.user_speaking
        ):
            return


        if not text:
            return


        print(
            f"[ASR PARTIAL] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}, "
            f"chars={len(text)}"
        )


        await websocket.send_json({
            "type": "asr_partial",
            "text": text,
            "turn_id": current_turn_id,
        })


    except Exception as exc:

        print(
            f"[ASR PARTIAL ERROR] "
            f"type={type(exc).__name__}"
        )


    finally:

        session.partial_asr_running = (
            False
        )


# ============================================================
# LLM + TTS Pipeline
#
#
# LLM Streaming
#       ↓
# sentence buffer
#       ↓
# TTS text queue
#       ↓
# TTS Worker
#       ↓
# MP3 chunks
#       ↓
# Browser Audio Queue
#
# ============================================================

async def generate_response(
    websocket: WebSocket,
    session: SessionState,
    current_turn_id: int,
):

    # TTS 文本队列
    tts_queue = asyncio.Queue()

    # TTS chunk 编号
    audio_chunk_id = 0

    # 保存完整 Assistant 回复
    assistant_text = ""

    # 暂存尚未送 TTS 的文字
    tts_text_buffer = ""

    # 保存 TTS worker task
    tts_worker_task = None


    # ========================================================
    # TTS Worker
    # ========================================================

    async def tts_worker():

        nonlocal audio_chunk_id

        try:

            while True:

                text_for_tts = (
                    await tts_queue.get()
                )


                # None 代表所有文本结束
                if text_for_tts is None:
                    break


                # ------------------------------------------------
                # 已经被新 Turn 淘汰
                # ------------------------------------------------

                if (
                    current_turn_id
                    != session.turn_id
                ):
                    return


                audio_chunk_id += 1

                chunk_id = (
                    audio_chunk_id
                )


                print(
                    f"[TTS CHUNK START] "
                    f"session={session.session_id}, "
                    f"turn={current_turn_id}, "
                    f"chunk={chunk_id}, "
                    f"chars={len(text_for_tts)}"
                )


                # =================================================
                # TTS
                # =================================================

                audio_bytes = (
                    await tts_client.synthesize(
                        text_for_tts
                    )
                )


                # 合成过程中发生 Barge-in
                if (
                    current_turn_id
                    != session.turn_id
                ):
                    return


                print(
                    f"[TTS CHUNK DONE] "
                    f"session={session.session_id}, "
                    f"turn={current_turn_id}, "
                    f"chunk={chunk_id}, "
                    f"bytes={len(audio_bytes)}"
                )


                # =================================================
                # 先发送 metadata
                # =================================================

                await websocket.send_json({
                    "type": "tts_audio",
                    "turn_id": current_turn_id,
                    "chunk_id": chunk_id,
                    "format": "audio/mpeg",
                })


                # =================================================
                # 再发送 MP3
                # =================================================

                await websocket.send_bytes(
                    audio_bytes
                )


        except asyncio.CancelledError:

            print(
                f"[TTS WORKER CANCELLED] "
                f"session={session.session_id}, "
                f"turn={current_turn_id}"
            )

            raise


    # ========================================================
    # Main Response Task
    # ========================================================

    try:

        # ----------------------------------------------------
        # 启动 TTS Worker
        # ----------------------------------------------------

        tts_worker_task = (
            asyncio.create_task(
                tts_worker()
            )
        )


        # ====================================================
        # LLM START
        # ====================================================

        await websocket.send_json({
            "type": "llm_start",
            "turn_id": current_turn_id,
        })


        # ====================================================
        # LLM Streaming
        # ====================================================

        async for token in (
            llm_client.stream_chat(
                session.history
            )
        ):

            # ------------------------------------------------
            # Barge-in / 新 Turn
            # ------------------------------------------------

            if (
                current_turn_id
                != session.turn_id
            ):
                return


            # 完整 Assistant 文本
            assistant_text += token

            # TTS 临时 buffer
            tts_text_buffer += token


            # ------------------------------------------------
            # 页面实时显示 token
            # ------------------------------------------------

            await websocket.send_json({
                "type": "llm_token",
                "token": token,
                "turn_id": current_turn_id,
            })


            # =================================================
            # 一次 token 可能包含多个句子
            #
            # 所以不是 if，
            # 而是 while 一直尝试取 segment。
            # =================================================

            while True:

                segment, remaining = (
                    pop_tts_segment(
                        tts_text_buffer
                    )
                )


                if segment is None:

                    tts_text_buffer = (
                        remaining
                    )

                    break


                print(
                    f"[TTS TEXT SEGMENT] "
                    f"turn={current_turn_id}, "
                    f"chars={len(segment)}"
                )


                # 把切好的文字放入 TTS Queue
                await tts_queue.put(
                    segment
                )


                tts_text_buffer = (
                    remaining
                )


        # ====================================================
        # LLM 完成
        # ====================================================

        if (
            current_turn_id
            != session.turn_id
        ):
            return


        # ----------------------------------------------------
        # 剩余没有满足切分条件的文字
        # 也要送给 TTS
        # ----------------------------------------------------

        remaining_text = (
            tts_text_buffer.strip()
        )


        if remaining_text:

            print(
                f"[TTS TEXT FINAL] "
                f"turn={current_turn_id}, "
                f"chars={len(remaining_text)}"
            )


            await tts_queue.put(
                remaining_text
            )


        # ----------------------------------------------------
        # 告诉 TTS Worker：
        # 不会再有新的文本了
        # ----------------------------------------------------

        await tts_queue.put(
            None
        )


        # ====================================================
        # LLM 完整文本已经生成
        # ====================================================

        if not assistant_text:
            return


        # ====================================================
        # 保存 History
        # ====================================================

        conversation_service.add_assistant_message(
            session,
            assistant_text,
        )


        await websocket.send_json({
            "type": "llm_end",
            "text": assistant_text,
            "turn_id": current_turn_id,
        })


        print(
            f"[LLM DONE] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}, "
            f"chars={len(assistant_text)}, "
            f"history_messages={len(session.history)}"
        )


        # ====================================================
        # 等所有已经排队的 TTS 都生成完成
        # ====================================================

        await tts_worker_task


        # Barge-in 后不要继续发送
        if (
            current_turn_id
            != session.turn_id
        ):
            return


        # ====================================================
        # TTS END
        # ====================================================

        await websocket.send_json({
            "type": "tts_end",
            "turn_id": current_turn_id,
            "total_chunks": audio_chunk_id,
        })


        print(
            f"[TTS ALL DONE] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}, "
            f"chunks={audio_chunk_id}"
        )


    # ========================================================
    # Barge-in
    # ========================================================

    except asyncio.CancelledError:

        print(
            f"[RESPONSE CANCELLED] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}"
        )


        # 子 TTS Worker 也必须取消
        if (
            tts_worker_task
            is not None
            and
            not tts_worker_task.done()
        ):

            tts_worker_task.cancel()


            try:

                await tts_worker_task

            except asyncio.CancelledError:
                pass


        raise


    except Exception as exc:

        print(
            f"[RESPONSE ERROR] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}, "
            f"type={type(exc).__name__}"
        )


        if (
            tts_worker_task
            is not None
            and
            not tts_worker_task.done()
        ):

            tts_worker_task.cancel()

            try:
                await tts_worker_task
            except asyncio.CancelledError:
                pass

        if current_turn_id == session.turn_id:
            await websocket.send_json({
                "type": "server_error",
                "message": "生成回复失败，请检查服务配置后重试。",
                "turn_id": current_turn_id,
            })


    finally:

        current_task = (
            asyncio.current_task()
        )


        if (
            session.response_task
            is current_task
        ):

            session.response_task = None


# ============================================================
# Speech Start
# ============================================================

async def handle_speech_start(
    websocket: WebSocket,
    session: SessionState,
):

    # ========================================================
    # 新 Turn
    # ========================================================

    session.user_speaking = True

    session.turn_id += 1

    current_turn_id = (
        session.turn_id
    )


    # ========================================================
    # Barge-in
    #
    # 取消后台 LLM/TTS
    # ========================================================

    if (
        session.response_task
        is not None
        and
        not session.response_task.done()
    ):

        print(
            f"[BARGE IN] "
            f"session={session.session_id}, "
            f"new_turn={current_turn_id}"
        )


        session.response_task.cancel()

        session.response_task = None


    # ========================================================
    # 前端无条件停止旧音频
    #
    # 即使后端 TTS 已经发送完，
    # 浏览器也可能还在播放。
    # ========================================================

    await websocket.send_json({
        "type": "stop_audio",
        "turn_id": current_turn_id,
    })


    # ========================================================
    # 初始化当前讲话
    # ========================================================

    session.speech_buffer.clear()


    # --------------------------------------------------------
    # Pre-roll
    # --------------------------------------------------------

    for chunk in (
        session.pre_roll_buffer
    ):

        session.speech_buffer.extend(
            chunk
        )


    session.pre_roll_buffer.clear()


    session.last_partial_time = (
        time.monotonic()
    )


    print(
        f"\n[USER START SPEAKING] "
        f"session={session.session_id}, "
        f"turn={current_turn_id}"
    )


    await websocket.send_json({
        "type": "speech_start",
        "turn_id": current_turn_id,
    })


# ============================================================
# Speech End
# ============================================================

async def handle_speech_end(
    websocket: WebSocket,
    session: SessionState,
):

    session.user_speaking = False


    current_turn_id = (
        session.turn_id
    )


    print(
        f"[USER STOP SPEAKING] "
        f"session={session.session_id}, "
        f"turn={current_turn_id}"
    )


    await websocket.send_json({
        "type": "speech_end",
        "turn_id": current_turn_id,
    })


    # ========================================================
    # Copy speech buffer
    # ========================================================

    utterance_bytes = bytes(
        session.speech_buffer
    )


    session.reset_turn()


    # ========================================================
    # Final ASR
    # ========================================================

    audio_float = (
        bytes_to_float32(
            utterance_bytes
        )
    )


    duration = (
        len(audio_float)
        / SAMPLE_RATE
    )


    print(
        f"[ASR] "
        f"audio_duration={duration:.2f}s"
    )


    try:

        text = await asyncio.get_running_loop().run_in_executor(
            asr_executor,
            asr_model.transcribe,
            audio_float,
        )


        if not text:
            return


        print(
            f"[ASR FINAL] "
            f"session={session.session_id}, "
            f"turn={current_turn_id}, "
            f"chars={len(text)}"
        )


        await websocket.send_json({
            "type": "asr_final",
            "text": text,
            "turn_id": current_turn_id,
        })


        # ====================================================
        # Add User History
        # ====================================================

        conversation_service.add_user_message(
            session,
            text,
        )


        print(
            f"[HISTORY] "
            f"messages={len(session.history)}"
        )


        # ====================================================
        # 后台运行 LLM + TTS
        #
        # WebSocket 主循环继续收麦克风。
        # ====================================================

        session.response_task = (
            asyncio.create_task(
                generate_response(
                    websocket,
                    session,
                    current_turn_id,
                )
            )
        )


    except Exception as exc:

        print(
            f"[ASR FINAL ERROR] "
            f"type={type(exc).__name__}"
        )

        await websocket.send_json({
            "type": "server_error",
            "message": "语音识别失败，请稍后重试。",
            "turn_id": current_turn_id,
        })


# ============================================================
# Process VAD Chunk
# ============================================================

async def process_vad_chunk(
    websocket: WebSocket,
    session: SessionState,
    chunk: bytes,
):

    audio_float = (
        vad_model.pcm16_to_float32(
            chunk
        )
    )


    speech_prob = (
        vad_model.get_speech_probability(
            audio_float
        )
    )


    # ========================================================
    # Speech
    # ========================================================

    if (
        speech_prob
        > VAD_THRESHOLD
    ):

        session.speech_count += 1

        session.silence_count = 0


        # ----------------------------------------------------
        # 当前还没正式开始说话
        # ----------------------------------------------------

        if not session.user_speaking:

            session.pre_roll_buffer.append(
                chunk
            )


            if (
                session.speech_count
                >= SPEECH_START_FRAMES
            ):

                await handle_speech_start(
                    websocket,
                    session,
                )


        # ----------------------------------------------------
        # 正在讲话
        # ----------------------------------------------------

        else:

            session.speech_buffer.extend(
                chunk
            )


            current_time = (
                time.monotonic()
            )


            # =================================================
            # Partial ASR
            # =================================================

            if (
                current_time
                - session.last_partial_time
                >= PARTIAL_INTERVAL
                and
                not session.partial_asr_running
            ):

                session.last_partial_time = (
                    current_time
                )

                session.partial_asr_running = (
                    True
                )


                audio_snapshot = bytes(
                    session.speech_buffer
                )


                partial_task = asyncio.create_task(
                    run_partial_asr(
                        websocket,
                        session,
                        audio_snapshot,
                        session.turn_id,
                    )
                )

                session.partial_tasks.add(partial_task)
                partial_task.add_done_callback(
                    session.partial_tasks.discard
                )


    # ========================================================
    # Silence
    # ========================================================

    else:

        session.silence_count += 1

        session.speech_count = 0


        if session.user_speaking:

            # 中间静音也保存
            session.speech_buffer.extend(
                chunk
            )


            if (
                session.silence_count
                >= SPEECH_END_FRAMES
            ):

                await handle_speech_end(
                    websocket,
                    session,
                )


        else:

            # 持续保存 pre-roll
            session.pre_roll_buffer.append(
                chunk
            )


# ============================================================
# WebSocket
# ============================================================

@app.websocket("/ws/audio")
async def audio_websocket(
    websocket: WebSocket,
):

    global active_connection

    async with connection_guard:
        if active_connection:
            await websocket.close(
                code=1013,
                reason="This demo supports one active session at a time.",
            )
            return
        active_connection = True

    await websocket.accept()

    if settings is None:
        await websocket.close(code=1011, reason="Server is not ready.")
        async with connection_guard:
            active_connection = False
        return

    vad_model.reset()


    session_id = str(
        uuid.uuid4()
    )


    session = SessionState(
        session_id=session_id,
        pre_roll_frames=PRE_ROLL_FRAMES,
        max_history_messages=settings.max_history_messages,
    )


    print(
        f"\n[CONNECTED] "
        f"session_id={session_id}"
    )


    try:

        while True:

            # Browser -> Server
            audio_bytes = (
                await websocket.receive_bytes()
            )

            if len(audio_bytes) > settings.max_audio_message_bytes:
                await websocket.close(
                    code=1009,
                    reason="Audio message is too large.",
                )
                break


            session.audio_buffer.extend(
                audio_bytes
            )


            # =================================================
            # 凑 VAD chunk
            # =================================================

            while (
                len(session.audio_buffer)
                >= VAD_CHUNK_BYTES
            ):

                chunk = bytes(
                    session.audio_buffer[
                        :VAD_CHUNK_BYTES
                    ]
                )


                del session.audio_buffer[
                    :VAD_CHUNK_BYTES
                ]


                await process_vad_chunk(
                    websocket,
                    session,
                    chunk,
                )

                max_utterance_bytes = (
                    settings.max_utterance_seconds
                    * SAMPLE_RATE
                    * 2
                )

                if (
                    session.user_speaking
                    and len(session.speech_buffer) >= max_utterance_bytes
                ):
                    print(
                        f"[UTTERANCE LIMIT] "
                        f"session={session_id}, "
                        f"seconds={settings.max_utterance_seconds}"
                    )
                    await handle_speech_end(websocket, session)


    except WebSocketDisconnect:

        print(
            f"\n[DISCONNECTED] "
            f"session_id={session_id}"
        )


    except Exception as exc:

        print(
            f"\n[WEBSOCKET ERROR] "
            f"session={session_id}, "
            f"type={type(exc).__name__}"
        )


    finally:

        if (
            session.response_task
            is not None
            and
            not session.response_task.done()
        ):

            session.response_task.cancel()

            try:
                await session.response_task
            except asyncio.CancelledError:
                pass

        for partial_task in tuple(session.partial_tasks):
            partial_task.cancel()

        if session.partial_tasks:
            await asyncio.gather(
                *session.partial_tasks,
                return_exceptions=True,
            )

        vad_model.reset()

        async with connection_guard:
            active_connection = False
