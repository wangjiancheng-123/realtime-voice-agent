import edge_tts


class EdgeTTSClient:

    def __init__(self):
        # 中文女声
        self.voice = "zh-CN-XiaoxiaoNeural"

    async def synthesize(
        self,
        text: str,
    ) -> bytes:

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.voice,
        )

        audio_data = bytearray()

        async for chunk in communicate.stream():

            if chunk["type"] == "audio":
                audio_data.extend(
                    chunk["data"]
                )

        return bytes(audio_data)