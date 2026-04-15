"""
TTS Engine - Text-to-speech synthesis.
Uses edge-tts (Microsoft Edge TTS) for multilingual, low-latency speech synthesis.
"""

import io
import logging
from typing import Optional

logger = logging.getLogger("polyvoice.tts")

try:
    import edge_tts
    import asyncio
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False
    logger.warning("edge-tts not installed. TTS will be disabled.")


# Voice mapping per language
VOICE_MAP = {
    "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural",
    "es": "es-ES-ElviraNeural",
    "te": "te-IN-ShrutiNeural",
    "ta": "ta-IN-PallaviNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
}


class TTSEngine:
    """Multilingual text-to-speech using edge-tts."""

    def __init__(self):
        self.default_voice = "en-US-AriaNeural"

    def synthesize(self, text: str, language: str = "en") -> Optional[bytes]:
        """
        Synthesize text to speech audio bytes.
        
        Args:
            text: Text to speak
            language: ISO 639-1 language code
            
        Returns:
            MP3 audio bytes or None if TTS unavailable
        """
        if not EDGE_TTS_AVAILABLE:
            logger.warning("TTS unavailable - edge-tts not installed")
            return None

        if not text or not text.strip():
            return None

        voice = VOICE_MAP.get(language, self.default_voice)

        try:
            # Run async edge-tts in sync context
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Already in async context, create task
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        result = pool.submit(self._sync_synthesize, text, voice).result()
                    return result
            except RuntimeError:
                pass

            return asyncio.run(self._async_synthesize(text, voice))

        except Exception as e:
            logger.error(f"TTS error: {e}")
            return None

    def _sync_synthesize(self, text: str, voice: str) -> Optional[bytes]:
        """Sync wrapper for edge-tts."""
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._async_synthesize(text, voice))
        finally:
            loop.close()

    async def _async_synthesize(self, text: str, voice: str) -> Optional[bytes]:
        """Async TTS synthesis."""
        communicate = edge_tts.Communicate(text, voice)
        audio_buffer = io.BytesIO()

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])

        audio_bytes = audio_buffer.getvalue()
        logger.info(f"TTS: {len(text)} chars -> {len(audio_bytes)} bytes ({voice})")
        return audio_bytes if audio_bytes else None
