"""Allocation policy: the org-specific rules that turn raw rows into owned rows.

Three things vary by organization and must not require editing code:

  aliases   which raw label keys mean the same owner dimension (`tenant` -> team)
  split     one shared cost object (a vLLM deployment serving several teams)
            divided by each team's measured usage from the gateway
  idle      idle capacity on a node pool assigned to the team that holds it

Every rule here is explicit and conservative. A split moves dollars between
owners but never creates or drops one: the shares of a row sum exactly to the
row. Anything a rule cannot place (usage with no owner, an idle pool with no
mapped owner) stays visible instead of being smeared across everyone.

A policy is plain data. It is recorded in a report's provenance so `unalloc
verify` can replay the same rules without the original config file.
"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from unalloc.core.models import CostRow, divide
from unalloc.core.normalize import DEFAULT_ALIASES, alias_key, canonical_key

ZERO = Decimal("0")
SPLIT_BY = ("tokens", "requests", "spend")


class PolicyError(ValueError):
    """A config file or flag that cannot be turned into a policy."""


@dataclass(frozen=True, slots=True)
class SplitRule:
    """Divide matching cost rows by usage measured on another source."""

    name: str
    match: dict[str, str]
    """Canonical label -> value. Every pair must match for a cost row to split."""

    by: str = "tokens"
    """`tokens`, `requests` (one per usage row) or `spend`."""

    usage: dict[str, str] = field(default_factory=dict)
    """Canonical label -> value filter on the usage rows, e.g. the model."""

    source: str = "opencost"
    usage_source: str = "litellm"


@dataclass(frozen=True, slots=True)
class IdleRule:
    """Assign idle rows to an owner by the node pool they sit on."""

    pool_label: str
    """Kubernetes node label that names the node pool, as written on the node
    (`karpenter.sh/nodepool`). Matched in both its Prometheus-sanitized form
    (`karpenter_sh_nodepool`, which is how OpenCost reports it) and its
    canonical form."""

    owners: dict[str, str] = field(default_factory=dict)
    """Pool value -> owner value written onto the attribution dimension."""


@dataclass(frozen=True, slots=True)
class Policy:
    aliases: dict[str, str] = field(default_factory=dict)
    splits: tuple[SplitRule, ...] = ()
    idle: IdleRule | None = None
    opencost_aggregate: str | None = None

    @property
    def alias_table(self) -> dict[str, str]:
        """The effective alias table: defaults, overridden by this policy."""
        return {**DEFAULT_ALIASES, **self.aliases}

    @property
    def reallocates(self) -> bool:
        return bool(self.splits or self.idle)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.aliases:
            out["aliases"] = dict(sorted(self.aliases.items()))
        if self.splits:
            out["split"] = [dataclasses.asdict(rule) for rule in self.splits]
        if self.idle:
            out["idle"] = dataclasses.asdict(self.idle)
        if self.opencost_aggregate:
            out["opencost"] = {"aggregate": self.opencost_aggregate}
        return out

    def with_aliases(self, extra: Mapping[str, str]) -> Policy:
        return dataclasses.replace(self, aliases={**self.aliases, **extra})


# --- building a policy -----------------------------------------------------------


def _str_map(value: Any, where: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PolicyError(f"{where} must be a table of key = value")
    return {str(k): str(v) for k, v in value.items()}


def _label_map(value: Any, where: str) -> dict[str, str]:
    return {canonical_key(k): v for k, v in _str_map(value, where).items()}


def _aliases(value: Any, where: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw, target in _str_map(value, where).items():
        key, canon = alias_key(raw), canonical_key(target)
        if not key or not canon:
            raise PolicyError(f"{where}: empty alias '{raw} = {target}'")
        out[key] = canon
    return out


def from_dict(data: Mapping[str, Any]) -> Policy:
    """Build a policy from parsed TOML or a recorded provenance block."""
    unknown = set(data) - {"aliases", "split", "idle", "opencost"}
    if unknown:
        raise PolicyError(f"unknown config section(s): {', '.join(sorted(unknown))}")

    splits: list[SplitRule] = []
    for index, raw in enumerate(data.get("split") or [], start=1):
        where = f"split #{index}"
        if not isinstance(raw, Mapping):
            raise PolicyError(f"{where} must be a table")
        match = _label_map(raw.get("match"), f"{where}.match")
        if not match:
            raise PolicyError(f"{where} needs a non-empty `match`, or it would split every row")
        by = str(raw.get("by", "tokens"))
        if by not in SPLIT_BY:
            raise PolicyError(f"{where}.by must be one of {', '.join(SPLIT_BY)}, got '{by}'")
        splits.append(
            SplitRule(
                name=str(raw.get("name") or f"split-{index}"),
                match=match,
                by=by,
                usage=_label_map(raw.get("usage"), f"{where}.usage"),
                source=str(raw.get("source", "opencost")),
                usage_source=str(raw.get("usage_source", "litellm")),
            )
        )

    idle = None
    if data.get("idle"):
        raw = data["idle"]
        if not isinstance(raw, Mapping) or not raw.get("pool_label"):
            raise PolicyError("[idle] needs `pool_label`, the node label naming the pool")
        idle = IdleRule(
            pool_label=str(raw["pool_label"]).strip(),
            owners=_str_map(raw.get("owners"), "idle.owners"),
        )

    opencost = data.get("opencost") or {}
    aggregate = opencost.get("aggregate") if isinstance(opencost, Mapping) else None

    return Policy(
        aliases=_aliases(data.get("aliases"), "aliases"),
        splits=tuple(splits),
        idle=idle,
        opencost_aggregate=str(aggregate) if aggregate else None,
    )


def load(path: Path | None) -> Policy:
    """Read a TOML policy file. No path means the empty policy."""
    if path is None:
        return Policy()
    try:
        data = tomllib.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise PolicyError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"{path}: {exc}") from exc
    return from_dict(data)


def parse_alias_flags(values: Sequence[str]) -> dict[str, str]:
    """`--alias tenant=team` flags, in the same form as the config `[aliases]`."""
    pairs: dict[str, str] = {}
    for entry in values:
        raw, sep, target = entry.partition("=")
        if not sep or not raw.strip() or not target.strip():
            raise PolicyError(f"expected --alias KEY=CANONICAL, got '{entry}'")
        pairs[raw.strip()] = target.strip()
    return _aliases(pairs, "--alias")


# --- OpenCost query ----------------------------------------------------------------

# Allocation properties OpenCost can aggregate on directly; anything else is a
# label and is requested as `label:<name>`.
_OPENCOST_PROPS = {
    "cluster",
    "node",
    "namespace",
    "controller_kind",
    "controller",
    "service",
    "pod",
    "container",
}

DEFAULT_OPENCOST_AGGREGATE = "namespace,controller,label:team"


def _prom_label(raw: str) -> str:
    """The Prometheus-sanitized label name OpenCost aggregates on."""
    return "".join(ch if ch.isalnum() else "_" for ch in raw.strip())


def opencost_aggregate(
    dimension: str, fallbacks: Sequence[str] = (), policy: Policy | None = None
) -> str:
    """The `aggregate` parameter for the OpenCost /allocation query.

    OpenCost only returns the labels it grouped on, so grouping on `label:team`
    while attributing on `cost_center` silently drops the very label the report
    needs. Group on the attribution dimension, its fallbacks, every raw label
    the policy aliases onto them, and the labels split rules match on.
    `opencost.aggregate` in the config overrides all of this verbatim.
    """
    policy = policy or Policy()
    if policy.opencost_aggregate:
        return policy.opencost_aggregate

    wanted = [canonical_key(key) for key in (dimension, *fallbacks)]
    parts: list[str] = ["namespace", "controller"]

    def add(part: str) -> None:
        if part not in parts:
            parts.append(part)

    for key in wanted:
        if key == "controller_kind":
            add("controllerKind")
        elif key in _OPENCOST_PROPS:
            add(key)
        else:
            add(f"label:{key}")
    for raw, canon in policy.aliases.items():
        if canon in wanted:
            add(f"label:{_prom_label(raw)}")
    for rule in policy.splits:
        for key in rule.match:
            if key not in _OPENCOST_PROPS:
                add(f"label:{key}")
    if policy.idle:
        # Idle rows carry only cluster and node. The pool is learned from the
        # pod rows on each node, so those must keep `node` and the pool label
        # through aggregation (OpenCost copies node labels onto pod labels).
        add("node")
        add(f"label:{_prom_label(policy.idle.pool_label)}")
    return ",".join(parts)


# --- applying a policy -----------------------------------------------------------


@dataclass(slots=True)
class SplitOutcome:
    rule: str
    by: str
    rows: int = 0
    amount_usd: Decimal = ZERO
    shares: dict[str, Decimal] = field(default_factory=dict)
    """Owner -> dollars moved to that owner. Unowned usage is keyed `None`
    in code and rendered as the unallocated bucket."""

    unowned_usd: Decimal = ZERO
    skipped: str = ""


@dataclass(slots=True)
class IdleOutcome:
    pool_label: str
    rows: int = 0
    assigned_usd: Decimal = ZERO
    by_owner: dict[str, Decimal] = field(default_factory=dict)
    unmapped_usd: Decimal = ZERO
    """Idle dollars on a pool the policy names no owner for."""

    unlabeled_usd: Decimal = ZERO
    """Idle dollars whose pool could not be determined: a cluster-wide idle
    row the adapter had no node assets to split, or a node without the label."""

    via_pods: int = 0
    """Idle rows that carried a node but no pool label, whose pool was learned
    from pod rows on the same node (OpenCost copies node labels onto pods)."""


@dataclass(slots=True)
class Applied:
    rows: list[CostRow]
    splits: list[SplitOutcome] = field(default_factory=list)
    idle: IdleOutcome | None = None

    def summary(self) -> dict[str, Any]:
        """What the policy moved, for the report body. Empty when it moved nothing."""
        out: dict[str, Any] = {}
        if self.splits:
            out["split"] = [
                {
                    "rule": s.rule,
                    "by": s.by,
                    "rows": s.rows,
                    "amount_usd": s.amount_usd,
                    "shares": dict(sorted(s.shares.items())),
                    "unowned_usd": s.unowned_usd,
                    **({"skipped": s.skipped} if s.skipped else {}),
                }
                for s in self.splits
            ]
        if self.idle:
            out["idle"] = {
                "pool_label": self.idle.pool_label,
                "rows": self.idle.rows,
                "assigned_usd": self.idle.assigned_usd,
                "by_owner": dict(sorted(self.idle.by_owner.items())),
                "unmapped_usd": self.idle.unmapped_usd,
                "unlabeled_usd": self.idle.unlabeled_usd,
                "via_pods": self.idle.via_pods,
            }
        return out


def _matches(row: CostRow, wanted: Mapping[str, str]) -> bool:
    return all(row.labels.get(key) == value for key, value in wanted.items())


def _overlaps(usage: CostRow, cost: CostRow) -> bool:
    # Half-open windows; a zero-length request counts where it starts.
    return usage.start < cost.end and (usage.end > cost.start or usage.start >= cost.start)


def _weight(row: CostRow, by: str) -> Decimal:
    if by == "requests":
        return Decimal(1)
    if by == "spend":
        return row.amount_usd
    return row.quantity if row.unit == "tokens" and row.quantity else ZERO


def _split(
    rows: list[CostRow], rule: SplitRule, dimension: str
) -> tuple[list[CostRow], SplitOutcome]:
    outcome = SplitOutcome(rule=rule.name, by=rule.by)
    usage = [r for r in rows if r.source == rule.usage_source and _matches(r, rule.usage)]
    out: list[CostRow] = []
    for row in rows:
        if row.source != rule.source or not _matches(row, rule.match):
            out.append(row)
            continue
        weights: dict[str | None, Decimal] = {}
        for item in usage:
            if not _overlaps(item, row):
                continue
            owner = item.label(dimension)
            weights[owner] = weights.get(owner, ZERO) + _weight(item, rule.by)
        weights = {k: v for k, v in weights.items() if v > 0}
        if not weights:
            outcome.skipped = (
                f"no {rule.usage_source} usage matched {rule.usage or 'any row'} "
                f"in the row's window; left unsplit"
            )
            out.append(row)
            continue
        outcome.rows += 1
        outcome.amount_usd += row.amount_usd
        parts = divide(row.amount_usd, weights)
        for owner, part in sorted(parts.items(), key=lambda kv: kv[0] or ""):
            labels = dict(row.labels)
            if owner is None:
                outcome.unowned_usd += part
            else:
                labels[dimension] = owner
                outcome.shares[owner] = outcome.shares.get(owner, ZERO) + part
            out.append(
                dataclasses.replace(
                    row,
                    name=f"{row.name} [{owner or 'unowned'} share]",
                    amount_usd=part,
                    labels=labels,
                    meta={**row.meta, "split_rule": rule.name, "split_by": rule.by},
                )
            )
    return out, outcome


def _is_idle(row: CostRow) -> bool:
    return row.source == "opencost" and "__idle__" in row.name


def _pool_keys(pool_label: str) -> tuple[str, ...]:
    """Label keys a pool label may appear under on a normalized row."""
    keys = (canonical_key(_prom_label(pool_label)), canonical_key(pool_label))
    return tuple(dict.fromkeys(key for key in keys if key))


def _pool_of(row: CostRow, keys: Sequence[str]) -> str | None:
    for key in keys:
        value = row.label(key)
        if value is not None:
            return value
    return None


def _node_pools(rows: Iterable[CostRow], keys: Sequence[str]) -> dict[tuple, str]:
    """(cluster, node) -> pool, learned from the non-idle OpenCost rows.

    OpenCost never puts node labels on an idle row, but it copies them onto
    every pod on the node, so the pod rows in the same response say which pool
    each node belongs to. A node whose rows disagree is left out.
    """
    pools: dict[tuple, str | None] = {}
    for row in rows:
        if row.source != "opencost" or _is_idle(row) or row.label("node") is None:
            continue
        pool = _pool_of(row, keys)
        if pool is None:
            continue
        node = (row.label("cluster"), row.label("node"))
        pools[node] = pool if pools.get(node, pool) == pool else None
    return {node: pool for node, pool in pools.items() if pool is not None}


def _assign_idle(
    rows: list[CostRow], rule: IdleRule, dimension: str
) -> tuple[list[CostRow], IdleOutcome]:
    outcome = IdleOutcome(pool_label=rule.pool_label)
    keys = _pool_keys(rule.pool_label)
    node_pools = _node_pools(rows, keys)
    out: list[CostRow] = []
    for row in rows:
        if not _is_idle(row):
            out.append(row)
            continue
        outcome.rows += 1
        pool = _pool_of(row, keys)
        if pool is None:
            pool = node_pools.get((row.label("cluster"), row.label("node")))
            outcome.via_pods += pool is not None
        owner = rule.owners.get(pool) if pool else None
        if pool is None:
            outcome.unlabeled_usd += row.amount_usd
        elif owner is None:
            outcome.unmapped_usd += row.amount_usd
        if owner is None or row.label(dimension) is not None:
            out.append(row)
            continue
        outcome.assigned_usd += row.amount_usd
        outcome.by_owner[owner] = outcome.by_owner.get(owner, ZERO) + row.amount_usd
        out.append(
            dataclasses.replace(
                row,
                labels={**row.labels, dimension: owner},
                meta={**row.meta, "idle_pool": pool},
            )
        )
    return out, outcome


def apply(rows: Iterable[CostRow], policy: Policy, dimension: str) -> Applied:
    """Apply split rules, then the idle rule. Totals per source are unchanged."""
    current = list(rows)
    applied = Applied(rows=current)
    for rule in policy.splits:
        current, outcome = _split(current, rule, dimension)
        applied.splits.append(outcome)
    if policy.idle:
        current, applied.idle = _assign_idle(current, policy.idle, dimension)
    applied.rows = current
    return applied
