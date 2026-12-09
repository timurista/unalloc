"""The one data structure every cost source normalizes into.

The entire design of unalloc rests on this: an adapter's only job is to turn a
provider's payload into CostRows. Attribution, reconciliation and rendering all
operate on CostRows and know nothing about where they came from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_DOWN, Decimal
from typing import Any

# Label key used to bucket spend that carries no value for the requested
# attribution dimension. This is the number the tool exists to produce.
UNALLOCATED = "<unallocated>"

# Precision a divided amount is rounded to before its remainder is placed.
SHARE_QUANTUM = Decimal("0.000001")


@dataclass(frozen=True, slots=True)
class CostRow:
    """A single unit of spend, normalized across infra and LLM providers.

    Money is Decimal, never float. Cost attribution that disagrees with the
    invoice by a penny per row is how you lose an argument with finance.
    """

    source: str
    """Adapter that produced this row: opencost, litellm, openai, anthropic."""

    name: str
    """Human-readable identity of the cost object (pod, key, project, model)."""

    amount_usd: Decimal
    """Cost in USD for the window [start, end)."""

    start: datetime
    end: datetime

    labels: dict[str, str] = field(default_factory=dict)
    """Normalized, lowercased label keys -> values. The attribution dimension
    is looked up here."""

    quantity: Decimal | None = None
    """Optional usage amount (tokens, core-hours). Not used for attribution,
    but carried through so unit-economics math is possible later."""

    unit: str | None = None
    """Unit for `quantity`, e.g. "tokens", "core-hours", "gpu-hours"."""

    meta: dict[str, Any] = field(default_factory=dict)
    """Anything source-specific worth keeping for debugging. Never read by
    core logic."""

    def label(self, dimension: str) -> str | None:
        """Return the value for `dimension`, or None if this row is unallocated."""
        value = self.labels.get(dimension)
        if value is None:
            return None
        value = value.strip()
        return value or None


@dataclass(frozen=True, slots=True)
class Invoice:
    """What the provider says you owe, for reconciliation against the ledger."""

    source: str
    amount_usd: Decimal
    start: datetime
    end: datetime
    note: str = ""


def divide(amount: Decimal, weights: Mapping[Any, Decimal]) -> dict[Any, Decimal]:
    """Split `amount` by positive `weights` so the parts sum to exactly `amount`.

    Parts are rounded down to SHARE_QUANTUM and the remainder goes to the
    heaviest weight, so no cent is created or lost.
    """
    total = sum(weights.values(), Decimal(0))
    parts = {
        key: (amount * weight / total).quantize(SHARE_QUANTUM, rounding=ROUND_DOWN)
        for key, weight in weights.items()
    }
    # Deterministic: the remainder goes to the heaviest weight, ties by name.
    heaviest = max(weights, key=lambda k: (weights[k], k is not None, k or ""))
    parts[heaviest] += amount - sum(parts.values(), Decimal(0))
    # Keep the source's own precision where a share is exact at it, so a
    # $15,200.0 share does not print as 15200.000000.
    exponent = amount.as_tuple().exponent
    if isinstance(exponent, int):
        quantum = Decimal(1).scaleb(exponent)
        parts = {
            key: part.quantize(quantum) if part == part.quantize(quantum) else part
            for key, part in parts.items()
        }
    return parts
