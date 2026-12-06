import numpy as np
import torch
from silero_vad import load_silero_vad


class SileroVAD:

    def __init__(self):
        print("[VAD] Loading Silero VAD...")
        self.model = load_silero_vad()
        print("[VAD] Loaded")

    @staticmethod
    def pcm16_to_float32(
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

    def get_speech_probability(
        self,
        audio_float: np.ndarray,
    ) -> float:

        audio_tensor = torch.from_numpy(
            audio_float
        )

        with torch.no_grad():
            return self.model(
                audio_tensor,
                16000,
            ).item()

    def reset(self) -> None:
        """Clear Silero's recurrent state between browser sessions."""
        self.model.reset_states()
