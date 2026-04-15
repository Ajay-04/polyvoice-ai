"""
Per-Word Language Detection
Detects the language of each word in a sentence to identify code-switching points.
Uses a combination of Unicode script detection and dictionary lookup.
"""

import re
import unicodedata
from typing import Optional


# Common words per language for dictionary-based detection
LANG_DICTIONARIES = {
    "en": {
        "the", "is", "are", "was", "were", "have", "has", "had", "do", "does",
        "will", "would", "could", "should", "can", "may", "might", "shall",
        "been", "being", "for", "and", "but", "not", "you", "all", "can",
        "her", "his", "one", "our", "out", "are", "this", "that", "with",
        "from", "they", "what", "when", "where", "how", "why", "which",
        "each", "she", "him", "them", "then", "than", "some", "into",
        "could", "about", "after", "over", "such", "just", "also",
        "hello", "please", "thanks", "okay", "yes", "no", "sorry",
        "good", "great", "need", "want", "know", "think", "like", "work",
        "help", "time", "make", "take", "come", "give", "tell", "call"
    },
    "hi": {
        "hai", "hain", "ka", "ki", "ke", "ko", "se", "me", "par", "ne",
        "aur", "ya", "nahi", "nhi", "kya", "kaise", "kab", "kahan",
        "yeh", "woh", "mera", "tera", "uska", "hamara", "tumhara",
        "accha", "bahut", "abhi", "phir", "lekin", "magar", "agar",
        "toh", "bhi", "sab", "kuch", "bohot", "theek", "haan", "ji",
        "namaste", "dhanyavaad", "shukriya", "karo", "karna", "raha",
        "hua", "hoga", "kar", "ho", "tha", "thi", "rahi", "wala",
        "bhai", "didi", "yaar", "chalo", "dekho", "bolo", "suno"
    },
    "es": {
        "el", "la", "los", "las", "un", "una", "de", "del", "en", "por",
        "para", "con", "sin", "que", "como", "pero", "muy", "bien",
        "hola", "gracias", "si", "no", "esta", "esto", "ese", "esa",
        "tiene", "puede", "hacer", "decir", "saber", "querer", "todo",
        "mas", "cuando", "donde", "quien", "cual", "porque", "tambien"
    },
    "te": {
        "undi", "lo", "ki", "ga", "ni", "ku", "nu", "na", "nenu",
        "meeru", "emi", "ela", "eppudu", "ekkada", "enduku",
        "chala", "baaga", "inka", "kaani", "aithe", "ante",
        "avunu", "ledu", "kaadu", "dhanyavaadaalu"
    }
}

# Unicode block ranges for script detection
SCRIPT_LANG_MAP = {
    "DEVANAGARI": "hi",
    "TELUGU": "te",
    "TAMIL": "ta",
    "ARABIC": "ar",
    "CJK": "zh",
    "HANGUL": "ko",
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
}


class LanguageDetector:
    """Detect language at per-word granularity for code-switching analysis."""

    def detect_per_word(self, text: str) -> list[dict]:
        """
        Detect language for each word in the text.
        
        Returns:
            List of dicts: [{"word": "hello", "language": "en", "confidence": 0.9}, ...]
        """
        words = text.split()
        results = []

        for word in words:
            clean = re.sub(r'[^\w]', '', word).lower()
            if not clean:
                results.append({"word": word, "language": "unknown", "confidence": 0.0})
                continue

            lang, conf = self._detect_word(clean)
            results.append({"word": word, "language": lang, "confidence": round(conf, 2)})

        return results

    def detect_sentence(self, text: str) -> dict:
        """Detect the dominant language of a sentence."""
        word_results = self.detect_per_word(text)
        if not word_results:
            return {"language": "unknown", "confidence": 0.0}

        lang_scores = {}
        for wr in word_results:
            lang = wr["language"]
            if lang != "unknown":
                lang_scores[lang] = lang_scores.get(lang, 0) + wr["confidence"]

        if not lang_scores:
            return {"language": "unknown", "confidence": 0.0}

        best_lang = max(lang_scores, key=lang_scores.get)
        total = sum(lang_scores.values())
        confidence = lang_scores[best_lang] / total if total > 0 else 0

        return {"language": best_lang, "confidence": round(confidence, 2)}

    def _detect_word(self, word: str) -> tuple[str, float]:
        """Detect language of a single word."""
        # Step 1: Script-based detection (non-Latin scripts)
        script_lang = self._detect_by_script(word)
        if script_lang:
            return script_lang, 0.95

        # Step 2: Dictionary lookup
        for lang, dictionary in LANG_DICTIONARIES.items():
            if word in dictionary:
                return lang, 0.85

        # Step 3: Character pattern heuristics for romanized text
        if self._looks_hindi_romanized(word):
            return "hi", 0.6

        if self._looks_spanish(word):
            return "es", 0.6

        # Default: assume English for Latin script
        if all(c.isascii() for c in word):
            return "en", 0.5

        return "unknown", 0.3

    def _detect_by_script(self, word: str) -> Optional[str]:
        """Detect language by Unicode script of characters."""
        for char in word:
            try:
                script = unicodedata.name(char, "").split()[0]
                if script in SCRIPT_LANG_MAP:
                    return SCRIPT_LANG_MAP[script]
            except (ValueError, IndexError):
                continue
        return None

    def _looks_hindi_romanized(self, word: str) -> bool:
        """Heuristic check for romanized Hindi words."""
        hindi_patterns = [
            r'aa$', r'ee$', r'oo$', r'^ch', r'^sh', r'^bh',
            r'^dh', r'^gh', r'^kh', r'^ph', r'^th',
            r'ji$', r'wala$', r'wali$'
        ]
        return any(re.search(p, word) for p in hindi_patterns)

    def _looks_spanish(self, word: str) -> bool:
        """Heuristic check for Spanish words."""
        spanish_patterns = [r'cion$', r'dad$', r'mente$', r'ando$', r'iendo$']
        return any(re.search(p, word) for p in spanish_patterns)
