"""Session manager for tracking active voice conversations."""

from datetime import datetime
from typing import Optional


class SessionManager:
    """Manages active voice conversation sessions."""

    def __init__(self):
        self.sessions: dict[str, dict] = {}

    def create(self, session_id: str) -> dict:
        session = {
            "id": session_id,
            "created_at": datetime.now().isoformat(),
            "history": [],
            "language_stats": {},
            "turn_count": 0
        }
        self.sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Optional[dict]:
        return self.sessions.get(session_id)

    def remove(self, session_id: str):
        self.sessions.pop(session_id, None)

    def list_active(self) -> list[dict]:
        return [
            {
                "id": s["id"],
                "created_at": s["created_at"],
                "turns": len(s["history"]),
            }
            for s in self.sessions.values()
        ]
