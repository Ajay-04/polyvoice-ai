"""
Voice Activity Detection (VAD)
Uses energy-based detection with zero-crossing rate as secondary signal.
Falls back to Silero VAD if available for higher accuracy.
"""

import logging
import numpy as np
from typing import Optional

logger = logging.getLogger("polyvoice.vad")

try:
    import torch
    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False


class VoiceActivityDetector:
    """
    Dual-mode VAD:
    - Primary: Silero VAD (neural, high accuracy) if torch is available
    - Fallback: Energy + zero-crossing rate (lightweight, no dependencies)
    """

    def __init__(
        self,
        energy_threshold: float = 0.01,
        zcr_threshold: float = 0.1,
        use_silero: bool = True
    ):
        self.energy_threshold = energy_threshold
        self.zcr_threshold = zcr_threshold
        self.silero_model = None

        if use_silero and SILERO_AVAILABLE:
            try:
                self.silero_model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    trust_repo=True
                )
                logger.info("Silero VAD loaded")
            except Exception as e:
                logger.warning(f"Silero VAD failed to load, using energy-based: {e}")

        self._ring_buffer = []
        self._ring_size = 5  # smoothing window

    def detect(self, audio_chunk: bytes) -> bool:
        """
        Detect speech in an audio chunk.
        
        Args:
            audio_chunk: Raw 16-bit PCM audio at 16kHz
            
        Returns:
            True if speech is detected
        """
        samples = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0

        if len(samples) == 0:
            return False

        if self.silero_model is not None:
            return self._silero_detect(samples)

        return self._energy_detect(samples)

    def _silero_detect(self, samples: np.ndarray) -> bool:
        """Use Silero VAD model."""
        try:
            tensor = torch.from_numpy(samples)
            # Silero expects 512-sample chunks at 16kHz
            if len(tensor) < 512:
                tensor = torch.nn.functional.pad(tensor, (0, 512 - len(tensor)))

            confidence = self.silero_model(tensor[:512], 16000).item()
            is_speech = confidence > 0.5

            # Smooth with ring buffer
            self._ring_buffer.append(is_speech)
            if len(self._ring_buffer) > self._ring_size:
                self._ring_buffer.pop(0)

            return sum(self._ring_buffer) > len(self._ring_buffer) / 2

        except Exception as e:
            logger.warning(f"Silero VAD error, falling back: {e}")
            return self._energy_detect(samples)

    def _energy_detect(self, samples: np.ndarray) -> bool:
        """Energy + zero-crossing rate based VAD."""
        # RMS energy
        energy = np.sqrt(np.mean(samples ** 2))

        # Zero-crossing rate
        signs = np.sign(samples)
        zcr = np.mean(np.abs(np.diff(signs))) / 2

        is_speech = energy > self.energy_threshold and zcr < self.zcr_threshold

        # Smooth
        self._ring_buffer.append(is_speech)
        if len(self._ring_buffer) > self._ring_size:
            self._ring_buffer.pop(0)

        return sum(self._ring_buffer) > len(self._ring_buffer) / 2

    def reset(self):
        """Reset the ring buffer between utterances."""
        self._ring_buffer.clear()
