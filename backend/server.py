"""
PolyVoice AI - Backend Server
Real-time multilingual voicebot with code-switching detection.
Handles WebSocket audio streaming, ASR, NLP, TTS, and LLM integration.
"""

import asyncio
import json
import logging
import uuid
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from audio.vad import VoiceActivityDetector
from audio.preprocessor import AudioPreprocessor
from audio.tts_engine import TTSEngine
from nlp.language_detector import LanguageDetector
from nlp.sentiment import SentimentAnalyzer
from nlp.ner_extractor import NERExtractor
from nlp.code_switch_tracker import CodeSwitchTracker
from backend.asr_client import ASRClient
from backend.llm_client import LLMClient
from backend.session_manager import SessionManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("polyvoice")

app = FastAPI(title="PolyVoice AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
vad = VoiceActivityDetector()
preprocessor = AudioPreprocessor(target_sample_rate=16000)
asr = ASRClient()
tts = TTSEngine()
lang_detector = LanguageDetector()
sentiment_analyzer = SentimentAnalyzer()
ner_extractor = NERExtractor()
code_switch_tracker = CodeSwitchTracker()
llm = LLMClient()
sessions = SessionManager()


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.websocket("/ws/voice")
async def voice_stream(websocket: WebSocket):
    """
    Bidirectional WebSocket for real-time voice conversation.
    
    Client sends: raw audio chunks (16-bit PCM, any sample rate)
    Server sends: JSON messages with transcription, NLP analysis, and TTS audio
    """
    await websocket.accept()
    session_id = str(uuid.uuid4())
    session = sessions.create(session_id)
    logger.info(f"Session {session_id[:8]} connected")

    audio_buffer = bytearray()
    silence_frames = 0
    is_speaking = False

    try:
        while True:
            data = await websocket.receive_bytes()

            # Preprocess: resample to 16kHz mono
            audio_chunk = preprocessor.process(data)

            # Voice Activity Detection
            speech_detected = vad.detect(audio_chunk)

            if speech_detected:
                audio_buffer.extend(audio_chunk)
                silence_frames = 0
                is_speaking = True

                # Send speaking indicator
                await websocket.send_json({
                    "type": "vad",
                    "speaking": True,
                    "buffer_ms": len(audio_buffer) / 32  # 16kHz * 2 bytes
                })

            elif is_speaking:
                silence_frames += 1

                # End of utterance: 500ms of silence after speech
                if silence_frames >= 8:  # ~500ms at typical chunk sizes
                    is_speaking = False

                    await websocket.send_json({"type": "vad", "speaking": False})

                    if len(audio_buffer) > 3200:  # at least 100ms of audio
                        # Process the complete utterance
                        result = await process_utterance(
                            bytes(audio_buffer), session, websocket
                        )

                    audio_buffer.clear()
                    silence_frames = 0

    except WebSocketDisconnect:
        logger.info(f"Session {session_id[:8]} disconnected")
        sessions.remove(session_id)
    except Exception as e:
        logger.error(f"Session {session_id[:8]} error: {e}")
        await websocket.close(code=1011, reason=str(e))
        sessions.remove(session_id)


async def process_utterance(audio_bytes: bytes, session: dict, websocket: WebSocket):
    """Process a complete speech utterance through the full pipeline."""

    # Step 1: ASR - Speech to text
    transcript = await asr.transcribe(audio_bytes)

    if not transcript or not transcript.strip():
        return

    await websocket.send_json({
        "type": "transcript",
        "text": transcript,
        "is_final": True
    })

    # Step 2: NLP Analysis (parallel)
    nlp_tasks = await asyncio.gather(
        asyncio.to_thread(lang_detector.detect_per_word, transcript),
        asyncio.to_thread(sentiment_analyzer.analyze, transcript),
        asyncio.to_thread(ner_extractor.extract, transcript),
    )

    word_languages, sentiment, entities = nlp_tasks

    # Step 3: Code-switch tracking
    code_switches = code_switch_tracker.track(word_languages)
    dominant_lang = code_switch_tracker.get_dominant_language(word_languages)

    # Send NLP results
    await websocket.send_json({
        "type": "nlp",
        "word_languages": word_languages,
        "sentiment": sentiment,
        "entities": entities,
        "code_switches": code_switches,
        "dominant_language": dominant_lang
    })

    # Step 4: Update session context
    session["history"].append({
        "role": "user",
        "text": transcript,
        "language": dominant_lang,
        "sentiment": sentiment["label"]
    })

    # Step 5: LLM response with SSE-style streaming
    response_text = ""
    async for chunk in llm.stream_response(
        transcript,
        session["history"],
        language=dominant_lang,
        sentiment=sentiment["label"]
    ):
        response_text += chunk
        await websocket.send_json({
            "type": "llm_chunk",
            "text": chunk,
            "done": False
        })

    await websocket.send_json({
        "type": "llm_chunk",
        "text": "",
        "done": True,
        "full_response": response_text
    })

    # Step 6: TTS - Text to speech
    tts_audio = await asyncio.to_thread(
        tts.synthesize, response_text, language=dominant_lang
    )

    if tts_audio:
        await websocket.send_bytes(tts_audio)

    # Update session
    session["history"].append({
        "role": "assistant",
        "text": response_text,
        "language": dominant_lang
    })

    return {
        "transcript": transcript,
        "response": response_text,
        "language": dominant_lang
    }


@app.get("/api/sessions")
async def list_sessions():
    """List active sessions."""
    return {"sessions": sessions.list_active()}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session conversation history."""
    session = sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    return session


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
