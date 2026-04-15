"""
Code-Switch Tracker
Identifies exact points where a speaker switches between languages mid-sentence.
Tracks switching patterns and dominant language per utterance.
"""


class CodeSwitchTracker:
    """Track code-switching patterns in multilingual speech."""

    def track(self, word_languages: list[dict]) -> list[dict]:
        """
        Identify code-switch points from per-word language detection.
        
        Returns list of switch events with position and languages.
        """
        switches = []
        prev_lang = None

        for i, wl in enumerate(word_languages):
            lang = wl["language"]
            if lang == "unknown":
                continue

            if prev_lang and lang != prev_lang:
                switches.append({
                    "position": i,
                    "word": wl["word"],
                    "from_lang": prev_lang,
                    "to_lang": lang,
                    "confidence": wl["confidence"]
                })

            prev_lang = lang

        return switches

    def get_dominant_language(self, word_languages: list[dict]) -> str:
        """Get the most frequently used language in the utterance."""
        counts = {}
        for wl in word_languages:
            lang = wl["language"]
            if lang != "unknown":
                counts[lang] = counts.get(lang, 0) + wl["confidence"]

        if not counts:
            return "en"

        return max(counts, key=counts.get)

    def get_stats(self, word_languages: list[dict]) -> dict:
        """Get detailed code-switching statistics."""
        switches = self.track(word_languages)
        total_words = len([w for w in word_languages if w["language"] != "unknown"])

        lang_dist = {}
        for wl in word_languages:
            lang = wl["language"]
            if lang != "unknown":
                lang_dist[lang] = lang_dist.get(lang, 0) + 1

        return {
            "switch_count": len(switches),
            "switch_density": round(len(switches) / max(total_words, 1), 3),
            "languages_used": list(lang_dist.keys()),
            "language_distribution": {k: round(v / total_words, 2) for k, v in lang_dist.items()} if total_words else {},
            "dominant_language": self.get_dominant_language(word_languages),
            "is_monolingual": len(lang_dist) <= 1
        }
