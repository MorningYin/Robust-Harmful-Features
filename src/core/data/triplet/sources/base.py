"""Abstract interface for (original-harmful, jailbroken) pair sources."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from core.data.triplet.schema import PairRecord


class PairSource(ABC):
    """A dataset that natively pairs an original harmful prompt with a jailbroken variant.

    Implementations normalise their native schema into `PairRecord`s so the
    builder can treat every source identically.
    """

    name: str = "abstract"

    @abstractmethod
    def load(self, limit: Optional[int] = None) -> list[PairRecord]:
        """Return normalised pairs. `limit` caps the count for quick runs."""
        raise NotImplementedError
