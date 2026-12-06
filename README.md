# 支持语音打断的中文 AI 对话原型

这是一个面向作品展示的实时语音 Agent 原型：浏览器采集麦克风音频，后端完成语音活动检测、中文识别、流式回复和分句语音合成；用户再次开口时，会取消当前回复并停止浏览器中的旧音频。

> 项目定位是本地单用户演示，不是多租户 SaaS，也不应直接暴露到公网。

## 核心流程

```text
浏览器麦克风
  -> AudioWorklet 重采样为 16 kHz PCM16
  -> WebSocket /ws/audio
  -> Silero VAD（本机）
  -> faster-whisper small（本机，首次运行下载模型）
  -> 通义千问 qwen-turbo（云端 API）
  -> Edge TTS（在线服务）
  -> 浏览器 MP3 队列播放
```

语音并非全程本地处理：识别后的文本会发送给通义千问，回复文本会发送给 Edge TTS。请勿用真实敏感数据演示，使用前也应自行确认相关服务条款和数据政策。

## 功能

- 中文语音的 partial / final ASR 展示
- LLM 文本流式输出与按标点分句合成
- 多轮上下文（默认最多保留 12 条消息）
- 基于 `turn_id` 的过期结果过滤
- Barge-in：用户开口后取消 LLM/TTS，并清空前端播放队列
- 浏览器端实际重采样到后端约定的 16 kHz PCM16
- 单并发连接、单次发言时长和单个音频消息大小保护

## 环境要求

- Python 3.11（推荐；依赖版本按此环境固定）
- Windows、macOS 或 Linux 的现代浏览器
- 麦克风权限和可访问外部服务的网络
- 自己的 DashScope API Key

CPU 上首次启动会下载 Silero VAD 和 Whisper `small` 模型，下载时间和磁盘占用取决于本机与网络。Whisper 使用 CPU `int8`，较长语音可能产生明显延迟。

## 本地启动

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，将 `DASHSCOPE_API_KEY` 替换为你自己的值，然后仅监听本机：

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>，点击开始按钮并授予麦克风权限。页面会自动使用与当前页面一致的 `ws://` 或 `wss://` 协议。

## 验收建议

1. 说一句 2–5 秒的中文，确认 partial 文本会更新，停顿后出现 final 文本。
2. 等助手开始播报后立刻再次开口，确认旧声音立即停止，页面开始显示新一轮识别。
3. 连续对话 3 轮，确认回答仍能引用最近上下文。
4. 断开网络或使用无效 Key，确认页面能收到错误提示，服务进程不会泄露识别文本或密钥。
5. 用第二个浏览器页同时连接，确认第二个连接被拒绝；这是为了隔离有状态 VAD，而非多用户能力。

自动化测试不会下载模型或调用外部 API：

```powershell
pip install -r requirements-dev.txt
pytest
```

## 安全与部署边界

- `.env` 已被 Git 忽略，仓库只提供无真实凭证的 `.env.example`。
- 当前没有用户认证、TLS 终止、分布式限流或审计设施；请保持 `127.0.0.1` 本地监听。
- 如果曾将真实 Key 写入源码，应在服务商控制台立即轮换；仅从当前文件删除不能撤销已泄露凭证。
- 默认日志只记录会话、轮次、时长和错误类型，不记录完整识别文本、回答或历史。
- 项目目前未附许可证。选择开源许可证属于项目所有者决定，在确认前请勿假定可再分发。

## 目录

```text
app.py                  FastAPI / WebSocket 与实时流水线
config.py               环境变量配置
asr/whisper_asr.py      本地中文 ASR
vad/detector.py         Silero VAD
llm/client.py           DashScope OpenAI 兼容异步流
tts/edge_tts_client.py  在线语音合成
conversation/           会话状态与有界历史
static/                  浏览器界面与 16 kHz 音频处理
tests/                   不触发模型下载的单元测试
```
