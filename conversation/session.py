from collections import deque


class SessionState:
    def __init__(
        self,
        session_id: str,
        pre_roll_frames: int = 10,
        max_history_messages: int = 12,
    ):
        self.session_id = session_id

        # WebSocket 收到的小音频包
        self.audio_buffer = bytearray()

        # 当前这一整句话
        self.speech_buffer = bytearray()

        # 防止 VAD 吞掉句首
        self.pre_roll_buffer = deque(
            maxlen=pre_roll_frames
        )

        # 用户当前是否讲话
        self.user_speaking = False

        # VAD 连续帧计数
        self.speech_count = 0
        self.silence_count = 0

        # 当前对话轮次
        self.turn_id = 0

        # Partial ASR 状态
        self.partial_asr_running = False
        self.last_partial_time = 0.0

        # 多轮对话历史
        self.history = []
        self.max_history_messages = max_history_messages

        # 当前 LLM + TTS 回复任务
        # Barge-in 时取消
        self.response_task = None

        # Partial ASR tasks need explicit cleanup on disconnect.
        self.partial_tasks = set()

    def reset_turn(self):
        """
        清理当前语音轮的状态。
        history 不清空。
        """

        self.speech_buffer.clear()

        self.speech_count = 0
        self.silence_count = 0
