"""
Audio Preprocessor
Handles resampling, normalization, and format conversion for the ASR pipeline.
"""

import struct
import numpy as np
import logging

logger = logging.getLogger("polyvoice.audio")


class AudioPreprocessor:
    """Preprocesses raw audio chunks for the ASR pipeline."""

    def __init__(self, target_sample_rate: int = 16000):
        self.target_sr = target_sample_rate

    def process(self, raw_bytes: bytes, source_sr: int = 48000) -> bytes:
        """
        Process raw audio bytes:
        1. Convert to numpy array
        2. Downsample from source rate to 16kHz
        3. Normalize amplitude
        4. Convert back to 16-bit PCM bytes
        """
        if len(raw_bytes) < 4:
            return raw_bytes

        try:
            samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)

            # Stereo to mono (if stereo, take left channel)
            if len(samples) % 2 == 0 and source_sr > self.target_sr:
                pass  # Already mono from WebSocket typically

            # Downsample
            if source_sr != self.target_sr:
                samples = self._resample(samples, source_sr, self.target_sr)

            # Normalize
            samples = self._normalize(samples)

            # Convert back to int16 PCM
            pcm = (samples * 32767).astype(np.int16)
            return pcm.tobytes()

        except Exception as e:
            logger.warning(f"Audio preprocessing error: {e}")
            return raw_bytes

    def _resample(self, samples: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
        """Simple linear interpolation resampling."""
        if src_sr == tgt_sr:
            return samples

        ratio = tgt_sr / src_sr
        output_length = int(len(samples) * ratio)

        if output_length == 0:
            return samples

        indices = np.linspace(0, len(samples) - 1, output_length)
        resampled = np.interp(indices, np.arange(len(samples)), samples)
        return resampled

    def _normalize(self, samples: np.ndarray, target_db: float = -3.0) -> np.ndarray:
        """Normalize audio to target dB level."""
        if len(samples) == 0:
            return samples

        max_val = np.max(np.abs(samples))
        if max_val < 1e-6:
            return samples

        # Normalize to [-1, 1] range
        normalized = samples / max_val

        # Scale to target dB
        target_amplitude = 10 ** (target_db / 20)
        return normalized * target_amplitude
