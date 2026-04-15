"""
LLM Client - Streaming responses via Claude API with conversation context.
Adapts response language and tone based on detected user language and sentiment.
"""

import logging
from typing import AsyncGenerator

import anthropic

logger = logging.getLogger("polyvoice.llm")

MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are PolyVoice, a multilingual conversational AI assistant. You are having a spoken conversation.

Rules:
- Keep responses concise (2-3 sentences max) since this is a voice conversation
- Match the user's language. If they speak in Hindi, reply in Hindi. If they mix languages (code-switch), you can mix too.
- Be natural and conversational, not robotic
- If the user seems frustrated or upset (based on sentiment), be empathetic
- If the user seems happy, match their energy
- Never use markdown formatting, bullet points, or special characters - this will be spoken aloud
- Respond in plain text only"""


class LLMClient:
    """Claude-based conversational LLM with streaming support."""

    def __init__(self):
        self.client = anthropic.Anthropic()

    async def stream_response(
        self,
        user_text: str,
        history: list[dict],
        language: str = "en",
        sentiment: str = "neutral"
    ) -> AsyncGenerator[str, None]:
        """
        Stream LLM response chunks.
        
        Args:
            user_text: Current user utterance
            history: Conversation history
            language: Detected dominant language
            sentiment: Detected sentiment label
        """
        messages = self._build_messages(history)

        context_hint = f"[User is speaking in {language}. Their tone is {sentiment}.]"

        try:
            with self.client.messages.stream(
                model=MODEL,
                max_tokens=256,
                system=f"{SYSTEM_PROMPT}\n\n{context_hint}",
                messages=messages
            ) as stream:
                for text in stream.text_stream:
                    yield text

        except Exception as e:
            logger.error(f"LLM streaming error: {e}")
            yield "Sorry, I had trouble processing that. Could you say it again?"

    def _build_messages(self, history: list[dict]) -> list[dict]:
        """Convert session history to Claude message format."""
        messages = []

        # Keep last 10 turns for context window management
        recent = history[-10:]

        for entry in recent:
            role = entry.get("role", "user")
            text = entry.get("text", "")
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text})

        # Ensure messages alternate and start with user
        if not messages or messages[0]["role"] != "user":
            return [{"role": "user", "content": "Hello"}]

        cleaned = [messages[0]]
        for msg in messages[1:]:
            if msg["role"] != cleaned[-1]["role"]:
                cleaned.append(msg)

        return cleaned
