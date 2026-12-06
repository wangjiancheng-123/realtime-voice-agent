from collections.abc import AsyncIterator

from openai import AsyncOpenAI


class LLMClient:
    def __init__(self, api_key: str | None, model: str = "qwen-turbo"):
        if not api_key:
            raise RuntimeError(
                "DASHSCOPE_API_KEY is not set. Copy .env.example to .env "
                "and provide your own key before starting the server."
            )

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.model = model

    async def stream_chat(self, history: list[dict[str, str]]) -> AsyncIterator[str]:
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个实时语音助手。请用自然、简短的中文回答。"
                    "通常控制在两三句话以内。"
                ),
            },
            *history,
        ]

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            max_tokens=256,
            temperature=0.7,
        )

        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        finally:
            await stream.close()

    async def close(self) -> None:
        await self.client.close()
