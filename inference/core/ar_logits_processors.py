"""Logit processors for TrackingAnything autoregressive decoding."""

from __future__ import annotations

import math

import torch
from transformers import LogitsProcessor


class BoxNonePenaltyLogitsProcessor(LogitsProcessor):
    """Suppress ``none`` only at the decision immediately after ``<box>``.

    TrackingAnything represents a negative answer as ``<box>none</box>``.
    A positive ``penalty`` is therefore subtracted from the ``none`` logit
    only for rows whose most recently generated token is ``<box>``.  All
    other vocabulary entries and generation positions remain unchanged.

    A zero penalty is a strict no-op and returns the original score tensor.
    """

    def __init__(
        self,
        box_token_id: int,
        none_token_id: int,
        penalty: float = 0.0,
    ) -> None:
        super().__init__()
        if int(box_token_id) < 0 or int(none_token_id) < 0:
            raise ValueError("token IDs must be non-negative")
        if int(box_token_id) == int(none_token_id):
            raise ValueError("box_token_id and none_token_id must differ")
        if not math.isfinite(float(penalty)) or float(penalty) < 0.0:
            raise ValueError("penalty must be a finite non-negative value")
        self.box_token_id = int(box_token_id)
        self.none_token_id = int(none_token_id)
        self.penalty = float(penalty)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if self.penalty == 0.0 or input_ids.shape[1] == 0:
            return scores
        if self.none_token_id >= scores.shape[-1]:
            raise ValueError(
                "none_token_id is outside the model vocabulary: "
                f"{self.none_token_id} >= {scores.shape[-1]}"
            )

        decision_rows = input_ids[:, -1].eq(self.box_token_id)
        if not decision_rows.any():
            return scores

        processed = scores.clone()
        processed[decision_rows, self.none_token_id] -= self.penalty
        return processed


__all__ = ["BoxNonePenaltyLogitsProcessor"]
