# PolyVoice AI - Code-Switching Voicebot

A real-time multilingual voicebot with per-word language detection, code-switching tracking, and sentiment-aware responses. Built with FastAPI, WebSockets, Whisper ASR, and Claude for conversational AI.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  React Frontend                       │
│  Mic Capture → 16kHz PCM → WebSocket → Audio Playback│
└────────────────────┬─────────────────────────────────┘
                     │ Bidirectional WebSocket
┌────────────────────▼─────────────────────────────────┐
│              FastAPI Backend (server.py)               │
│                                                        │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐  │
│  │   VAD    │→ │  16kHz   │→ │   Whisper ASR      │  │
│  │ (Silero/ │  │ Resample │  │ (faster-whisper)   │  │
│  │ Energy)  │  │          │  │                    │  │
│  └──────────┘  └──────────┘  └─────────┬──────────┘  │
│                                         │              │
│  ┌──────────────────────────────────────▼───────────┐ │
│  │              NLP Pipeline (parallel)              │ │
│  │  ┌─────────────┐ ┌───────────┐ ┌──────────────┐ │ │
│  │  │ Per-Word     │ │ Sentiment │ │ NER          │ │ │
│  │  │ Language Det │ │ Analyzer  │ │ Extractor    │ │ │
│  │  └──────┬──────┘ └───────────┘ └──────────────┘ │ │
│  │         │                                        │ │
│  │  ┌──────▼──────┐                                 │ │
│  │  │ Code-Switch │                                 │ │
│  │  │ Tracker     │                                 │ │
│  │  └─────────────┘                                 │ │
│  └──────────────────────────────┬───────────────────┘ │
│                                  │                     │
│  ┌───────────────────────────────▼──────────────────┐ │
│  │        Claude LLM (SSE streaming)                 │ │
│  │  Language-aware + Sentiment-aware responses       │ │
│  └───────────────────────────────┬──────────────────┘ │
│                                  │                     │
│  ┌───────────────────────────────▼──────────────────┐ │
│  │        Edge TTS (multilingual synthesis)          │ │
│  │  Auto-selects voice by detected language          │ │
│  └──────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

## Key Features

### Per-Word Language Detection
Every word in the user's utterance is individually classified by language using a 3-step pipeline: Unicode script detection (for non-Latin scripts like Devanagari, Telugu), dictionary lookup (common words in English, Hindi, Spanish, Telugu), and character pattern heuristics (romanized Hindi detection). The frontend color-codes each word by language in real-time.

### Code-Switch Tracking
Identifies exact transition points where the speaker switches languages mid-sentence. Tracks switch count, switch density (switches per word), language distribution, and dominant language per utterance. This metadata is sent to the LLM so it can naturally code-switch in its responses.

### Dual-Mode VAD
Primary: Silero VAD (neural network based, high accuracy) when PyTorch is available. Fallback: Energy + zero-crossing rate (lightweight, no GPU needed). Both use a ring buffer for smoothing to prevent false triggers.

### Sentiment-Aware Responses
The LLM receives the user's detected sentiment alongside their message. If the user sounds frustrated, the bot responds empathetically. If happy, it matches the energy. Works across languages.

### Low-Latency Audio Pipeline
- Browser captures audio at native rate, streams via WebSocket
- Server resamples to 16kHz mono using linear interpolation
- VAD detects end-of-utterance after 500ms silence
- NLP analysis runs in parallel (language, sentiment, NER)
- LLM streams response chunks via SSE pattern over WebSocket
- TTS auto-selects voice by detected language

## Setup

### Prerequisites
- Python 3.10+
- Anthropic API key

### Installation

```bash
git clone https://github.com/ajaysathyarapu/polyvoice-ai.git
cd polyvoice-ai
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
```

### Running

```bash
# Start backend
python -m backend.server

# Open frontend
# Navigate to frontend/index.html in your browser
# Or serve it:
python -m http.server 3000 --directory frontend
```

Backend runs on `http://localhost:8000`, frontend connects via WebSocket.

## Supported Languages

| Language | Script Detection | Dictionary | TTS Voice |
|----------|-----------------|------------|-----------|
| English | - | Yes | en-US-AriaNeural |
| Hindi | Devanagari | Yes (+ romanized) | hi-IN-SwaraNeural |
| Spanish | - | Yes | es-ES-ElviraNeural |
| Telugu | Telugu script | Yes | te-IN-ShrutiNeural |
| Tamil | Tamil script | - | ta-IN-PallaviNeural |
| French | - | - | fr-FR-DeniseNeural |
| Japanese | Hiragana/Katakana | - | ja-JP-NanamiNeural |
| Korean | Hangul | - | ko-KR-SunHiNeural |
| Chinese | CJK | - | zh-CN-XiaoxiaoNeural |

## Project Structure

```
polyvoice-ai/
├── backend/
│   ├── server.py           # FastAPI + WebSocket endpoint
│   ├── asr_client.py       # Whisper ASR integration
│   ├── llm_client.py       # Claude streaming with language/sentiment context
│   └── session_manager.py  # Conversation session tracking
├── audio/
│   ├── vad.py              # Dual-mode VAD (Silero + energy fallback)
│   ├── preprocessor.py     # 16kHz resampling and normalization
│   └── tts_engine.py       # Edge TTS multilingual synthesis
├── nlp/
│   ├── language_detector.py    # Per-word language classification
│   ├── sentiment.py            # Multilingual sentiment analysis
│   ├── ner_extractor.py        # Named entity extraction
│   └── code_switch_tracker.py  # Language transition tracking
├── frontend/
│   └── index.html          # Voice interface with word-level language coloring
├── requirements.txt
└── README.md
```

## License

MIT
