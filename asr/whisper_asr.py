import numpy as np
from faster_whisper import WhisperModel


class WhisperASR:

    def __init__(self, model_name: str = "small"):
        print("[ASR] Loading model...")

        self.model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
        )

        print("[ASR] Loaded")

    def transcribe(
        self,
        audio_float: np.ndarray,
    ) -> str:

        segments, _ = self.model.transcribe(
            audio_float,
            language="zh",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )

        texts = []

        for segment in segments:
            text = segment.text.strip()

            if text:
                texts.append(text)

        return "".join(texts)
