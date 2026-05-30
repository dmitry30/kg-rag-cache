from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EdgeLayer(str, Enum):
    CONFIRMED = "confirmed"
    PROVISIONAL = "provisional"


@dataclass
class Triple:
    subject: str
    relation: str
    object: str
    confidence: float = 1.0

    def __str__(self) -> str:
        return f"({self.subject}, {self.relation}, {self.object})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Triple):
            return False
        return (
            self.subject.lower() == other.subject.lower()
            and self.relation.lower() == other.relation.lower()
            and self.object.lower() == other.object.lower()
        )

    def __hash__(self) -> int:
        return hash((self.subject.lower(), self.relation.lower(), self.object.lower()))
