"""
ASR Client - Speech-to-text using faster-whisper.
Supports multilingual transcription with language detection.
"""

import io
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger("polyvoice.asr")

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    logger.warning("faster-whisper not installed. ASR will use mock mode.")


class ASRClient:
    """Whisper-based automatic speech recognition."""

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.model = None

        if WHISPER_AVAILABLE:
            logger.info(f"Loading Whisper model: {model_size} on {device}")
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
            logger.info("Whisper model loaded")

    async def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text.
        
        Args:
            audio_bytes: Raw 16-bit PCM audio at 16kHz
            language: Optional language hint (ISO 639-1 code)
        
        Returns:
            Transcribed text
        """
        if not self.model:
            return self._mock_transcribe(audio_bytes)

        try:
            # Convert raw PCM bytes to float32 numpy array
            audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            segments, info = self.model.transcribe(
                audio_array,
                language=language,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=200
                )
            )

            text = " ".join(segment.text.strip() for segment in segments)
            logger.info(f"ASR: '{text[:80]}...' (lang={info.language}, prob={info.language_probability:.2f})")
            return text

        except Exception as e:
            logger.error(f"ASR error: {e}")
            return ""

    def _mock_transcribe(self, audio_bytes: bytes) -> str:
        """Mock transcription for testing without whisper model."""
        duration_ms = len(audio_bytes) / 32  # 16kHz * 2 bytes per sample
        logger.info(f"Mock ASR: {duration_ms:.0f}ms of audio")
        return "[Mock transcription - install faster-whisper for real ASR]"
