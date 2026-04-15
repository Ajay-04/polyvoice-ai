"""Named Entity Recognition using regex patterns."""

import re


PATTERNS = {
    "PERSON": r'\b(?:Mr|Mrs|Ms|Dr|Prof)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
    "EMAIL": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "PHONE": r'(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}',
    "DATE": r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b',
    "TIME": r'\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?\b',
    "MONEY": r'\$[\d,]+(?:\.\d{2})?',
    "URL": r'https?://[^\s]+',
    "NUMBER": r'\b\d+(?:\.\d+)?%?\b',
}


class NERExtractor:
    """Extract named entities from text using pattern matching."""

    def extract(self, text: str) -> list[dict]:
        entities = []
        for ent_type, pattern in PATTERNS.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "text": match.group(),
                    "type": ent_type,
                    "start": match.start(),
                    "end": match.end()
                })

        # Deduplicate by position
        seen = set()
        unique = []
        for e in entities:
            key = (e["start"], e["end"])
            if key not in seen:
                seen.add(key)
                unique.append(e)

        return sorted(unique, key=lambda x: x["start"])
