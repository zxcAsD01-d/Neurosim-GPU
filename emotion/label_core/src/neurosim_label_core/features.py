"""Public 119D event contract, matching the original label-window encoding."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class LabelEvent:
    probs96: list[float]
    is_self: bool
    dt_seconds: float
    flags: int = 0
    media_type: int = 0


class EventEncoder:
    """Tracks SELF recency for one stream; use a separate instance per session."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.elapsed_seconds = 0.0
        self.last_self_seconds: float | None = None

    @staticmethod
    def _validate(event: LabelEvent) -> torch.Tensor:
        if not isinstance(event.is_self, bool):
            raise ValueError("is_self must be a boolean")
        if not isinstance(event.flags, int) or not 0 <= event.flags <= 65535:
            raise ValueError("flags must be an unsigned 16-bit integer")
        if not isinstance(event.media_type, int) or event.media_type < 0:
            raise ValueError("media_type must be a nonnegative integer")
        if not math.isfinite(event.dt_seconds) or not 0 <= event.dt_seconds <= 1209600:
            raise ValueError("dt_seconds must be finite and within [0, 1209600]")
        labels = torch.tensor(event.probs96, dtype=torch.float32)
        if labels.shape != (96,) or not bool(torch.isfinite(labels).all()):
            raise ValueError("probs96 must contain 96 finite values")
        if bool(((labels < 0) | (labels > 1)).any()):
            raise ValueError("probs96 values must be in [0, 1]")
        for section in (labels[:16], labels[16:32], labels[32:]):
            if not torch.isclose(section.sum(), torch.tensor(1.0), atol=0.002, rtol=0):
                raise ValueError("motivation/emotion/behavior distributions must each sum to 1")
        return labels

    def encode(self, event: LabelEvent) -> tuple[torch.Tensor, torch.Tensor]:
        labels = self._validate(event)
        self.elapsed_seconds += event.dt_seconds
        features = torch.zeros(119, dtype=torch.float32)
        if event.flags & (4 | 8):
            return features, torch.tensor(event.dt_seconds, dtype=torch.float32)
        if event.is_self:
            self.last_self_seconds = self.elapsed_seconds
        recency = (0.0 if self.last_self_seconds is None else
                   math.exp(-(self.elapsed_seconds - self.last_self_seconds) / 300.0))
        at, reply = float(bool(event.flags & 16)), float(bool(event.flags & 32))
        features[:96] = labels
        features[96:103] = torch.tensor([
            float(event.is_self), float(not event.is_self), math.log1p(event.dt_seconds) / 14.0,
            at, reply, float(not event.is_self and (at or reply) and recency > 0.3), recency,
        ])
        features[103:109] = torch.tensor([float(bool(event.flags & (1 << bit))) for bit in range(6)])
        features[109 + min(event.media_type, 9)] = 1.0
        return features, torch.tensor(event.dt_seconds, dtype=torch.float32)
