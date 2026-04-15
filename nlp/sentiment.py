"""Lightweight sentiment analysis using lexicon scoring."""

import re

POSITIVE = {
    "good": 1, "great": 2, "awesome": 2, "love": 2, "amazing": 3, "happy": 2,
    "nice": 1, "perfect": 3, "excellent": 3, "wonderful": 2, "fantastic": 2,
    "thanks": 1, "thank": 1, "please": 0.5, "sure": 0.5, "yes": 0.5,
    "accha": 1, "bahut": 0.5, "shukriya": 1, "dhanyavaad": 1, "theek": 0.5,
    "bueno": 1, "bien": 1, "gracias": 1, "excelente": 2, "genial": 2
}

NEGATIVE = {
    "bad": 1, "terrible": 3, "hate": 3, "awful": 3, "horrible": 3, "angry": 2,
    "annoying": 2, "frustrated": 2, "wrong": 1, "problem": 1, "issue": 1,
    "no": 0.5, "not": 0.5, "never": 1, "worst": 3, "stupid": 2, "useless": 2,
    "bura": 1, "nahi": 0.5, "kharab": 1, "galat": 1,
    "malo": 1, "terrible": 3, "feo": 1
}


class SentimentAnalyzer:
    """Multilingual sentiment analysis."""

    def analyze(self, text: str) -> dict:
        words = re.findall(r'\b\w+\b', text.lower())
        pos = sum(POSITIVE.get(w, 0) for w in words)
        neg = sum(NEGATIVE.get(w, 0) for w in words)

        total = pos + neg
        if total == 0:
            return {"label": "neutral", "positive": 0, "negative": 0, "confidence": 0.5}

        if pos > neg * 1.5:
            label = "positive"
            confidence = min(pos / total, 0.95)
        elif neg > pos * 1.5:
            label = "negative"
            confidence = min(neg / total, 0.95)
        else:
            label = "neutral"
            confidence = 0.5

        return {
            "label": label,
            "positive": round(pos, 2),
            "negative": round(neg, 2),
            "confidence": round(confidence, 2)
        }
