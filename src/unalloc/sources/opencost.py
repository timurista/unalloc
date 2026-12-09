"""OpenCost adapter.

Reads the /allocation endpoint, which returns one or more time windows, each a
map of allocation name -> allocation object. Since 1.121.0 OpenCost also
exposes per-model inference costs for vLLM/llm-d deployments; those arrive
through the same allocation shape, so they land in the ledger for free and get
tagged with `unalloc_layer=inference` where detectable.

OpenCost only returns the labels it aggregated on, so the `aggregate` query
parameter is chosen by the caller from the attribution dimension (see
`unalloc.core.policy.opencost_aggregate`) rather than fixed here.

Idle by node. OpenCost computes idle per node with `idleByNode=true`, but the
/allocation handler merges every idle row back into one `__idle__` row with
only `cluster` set before responding (AllocationSet.AggregateBy step 11; the
`SplitIdle` option is not exposed over HTTP, verified on 1.121.5). So when
asked for node-level idle, this adapter also reads the Node assets, which carry
each node's cost and its (Prometheus-sanitized) labels, empty nodes included,
and splits that one row across nodes in proportion to node cost minus the cost
allocated to pods on the node. The split preserves OpenCost's idle total
exactly; only its distribution across nodes is estimated here.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from unalloc.core.models import CostRow, divide
from unalloc.core.normalize import normalize_labels
from unalloc.sources.base import Source, money, parse_ts

DEFAULT_AGGREGATE = "namespace,controller,label:team"
IDLE = "__idle__"
ZERO = Decimal("0")


class OpenCostSource(Source):
    name = "opencost"

    def __init__(
        self,
        *,
        aggregate: str | None = None,
        idle_by_node: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.aggregate = aggregate or DEFAULT_AGGREGATE
        self.idle_by_node = idle_by_node

    def fetch_payload(self, start: datetime, end: datetime) -> Any:
        params = {
            "window": _window(start, end),
            "aggregate": self.aggregate,
            "accumulate": "true",
            "includeIdle": "true",
        }
        if not self.idle_by_node:
            return self._get("/allocation", params=params)
        # Idle computed per node (it can differ from per-cluster idle when one
        # node is over-requested), and the Node assets needed to split it.
        params["idleByNode"] = "true"
        assets = self._get(
            "/assets",
            params={
                "window": params["window"],
                "accumulate": "true",
                "filterTypes": "Node",
            },
        )
        return {"allocation": self._get("/allocation", params=params), "assets": assets}

    def parse(self, payload: Any) -> list[CostRow]:
        # A plain /allocation response, or {"allocation": ..., "assets": ...}
        # when node-level idle was requested.
        assets = None
        if isinstance(payload, dict) and "allocation" in payload:
            assets = payload.get("assets")
            payload = payload["allocation"]
        nodes = _nodes(assets) if assets else {}
        rows: list[CostRow] = []
        for window in _windows(payload):
            window_rows = [
                self._row(name, alloc)
                for name, alloc in window.items()
                if isinstance(alloc, dict)
            ]
            rows.extend(self._split_idle(window_rows, nodes) if nodes else window_rows)
        return rows

    def _split_idle(
        self, rows: list[CostRow], nodes: dict[tuple[str, str], dict[str, Any]]
    ) -> list[CostRow]:
        """Replace each cluster-wide idle row with one row per node.

        A node's weight is its asset cost minus what pods on it were allocated,
        floored at zero. A cluster with no positive weight keeps its single row.
        """
        allocated: dict[tuple[str, str], Decimal] = {}
        for row in rows:
            node = row.label("node")
            if IDLE in row.name or node is None:
                continue
            key = (row.label("cluster") or "", node)
            allocated[key] = allocated.get(key, ZERO) + row.amount_usd

        out: list[CostRow] = []
        for row in rows:
            if IDLE not in row.name or row.label("node") is not None:
                out.append(row)
                continue
            cluster = row.label("cluster") or ""
            weights = {
                name: max(info["cost"] - allocated.get((c, name), ZERO), ZERO)
                for (c, name), info in nodes.items()
                if c == cluster
            }
            weights = {name: w for name, w in weights.items() if w > 0}
            if not weights or row.amount_usd == 0:
                out.append(row)
                continue
            for name, part in sorted(divide(row.amount_usd, weights).items()):
                info = nodes[(cluster, name)]
                labels = {**info["labels"], "cluster": cluster, "node": name}
                out.append(
                    CostRow(
                        source=self.name,
                        name=f"{cluster}/{name}/{IDLE}",
                        amount_usd=part,
                        start=row.start,
                        end=row.end,
                        labels=normalize_labels(labels, self.aliases),
                        meta={
                            "idle_split_from": row.name,
                            "node_cost": str(info["cost"]),
                            "node_allocated": str(allocated.get((cluster, name), ZERO)),
                        },
                    )
                )
        return out

    def _row(self, name: str, alloc: dict[str, Any]) -> CostRow:
        props = alloc.get("properties") or {}
        raw_labels: dict[str, Any] = {}
        raw_labels.update(props.get("labels") or {})
        # Labels are the owner contract; an annotation with the same key must
        # not silently override one.
        for key, value in (props.get("annotations") or {}).items():
            raw_labels.setdefault(key, value)
        # Structural identity is a legitimate fallback dimension, so promote it
        # into labels rather than hiding it in meta.
        for key in ("namespace", "controller", "controllerKind", "cluster", "node"):
            if props.get(key):
                raw_labels.setdefault(key, props[key])

        model = _inference_model(alloc, props)
        if model:
            raw_labels.setdefault("model", model)
            raw_labels.setdefault("unalloc_layer", "inference")

        total: Any = alloc.get("totalCost")
        if total is None:
            # Sum as Decimal: going via float here reintroduced exactly the
            # 0.30000000000000004 noise that money() exists to keep out.
            total = sum(
                (
                    money(alloc.get(field))
                    for field in (
                    "cpuCost",
                    "ramCost",
                    "gpuCost",
                    "pvCost",
                    "networkCost",
                    "loadBalancerCost",
                        "sharedCost",
                        "externalCost",
                    )
                ),
                Decimal("0"),
            )

        return CostRow(
            source=self.name,
            name=alloc.get("name") or name,
            amount_usd=money(total),
            start=parse_ts(alloc.get("start") or alloc.get("window", {}).get("start")),
            end=parse_ts(alloc.get("end") or alloc.get("window", {}).get("end")),
            labels=normalize_labels(raw_labels, self.aliases),
            quantity=money(alloc.get("gpuHours")) or None,
            unit="gpu-hours" if alloc.get("gpuHours") else None,
            meta={
                "cpuCost": alloc.get("cpuCost"),
                "ramCost": alloc.get("ramCost"),
                "gpuCost": alloc.get("gpuCost"),
                "sharedCost": alloc.get("sharedCost"),
                "efficiency": alloc.get("totalEfficiency"),
            },
        )


def _windows(payload: Any) -> list[dict[str, Any]]:
    """OpenCost has shipped several response envelopes. Accept all of them."""
    data = payload.get("data") if isinstance(payload, dict) else payload
    if data is None:
        return []
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [window for window in data if isinstance(window, dict)]
    return []


def _window(start: datetime, end: datetime) -> str:
    """RFC 3339 window. OpenCost rejects bare dates (`2026-12-08,2026-12-09`)
    with 400 "illegal window" on /allocation and /assets (seen on 1.121.5)."""
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return f"{start.astimezone(UTC).strftime(fmt)},{end.astimezone(UTC).strftime(fmt)}"


def _nodes(assets: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """(cluster, node name) -> {cost, labels} from an /assets response."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for window in _windows(assets):
        for asset in window.values():
            if not isinstance(asset, dict) or asset.get("type") != "Node":
                continue
            props = asset.get("properties") or {}
            name = props.get("name")
            if not name:
                continue
            key = (props.get("cluster") or "", name)
            entry = out.setdefault(key, {"cost": ZERO, "labels": {}})
            entry["cost"] += money(asset.get("totalCost"))
            entry["labels"].update(asset.get("labels") or {})
    return out


def _inference_model(alloc: dict[str, Any], props: dict[str, Any]) -> str | None:
    """Best-effort detection of the 1.121.0+ inference metadata.

    The field naming here is the least stable part of this adapter. If it moves
    upstream, only this function changes.
    """
    for container in (alloc, props):
        for key in ("model", "modelName", "llmModel", "inferenceModel"):
            value = container.get(key)
            if value:
                return str(value)
    return None
