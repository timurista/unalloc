"""OpenCost adapter.

Reads the /allocation endpoint, which returns one or more time windows, each a
map of allocation name -> allocation object. Since 1.121.0 OpenCost also
exposes per-model inference costs for vLLM/llm-d deployments; those arrive
through the same allocation shape, so they land in the ledger for free and get
tagged with `unalloc_layer=inference` where detectable.

OpenCost only returns the labels it aggregated on, so the `aggregate` query
parameter is chosen by the caller from the attribution dimension (see
`unalloc.core.policy.opencost_aggregate`) rather than fixed here.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from unalloc.core.models import CostRow
from unalloc.core.normalize import normalize_labels
from unalloc.sources.base import Source, money, parse_ts

DEFAULT_AGGREGATE = "namespace,controller,label:team"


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
            "window": f"{start.date().isoformat()},{end.date().isoformat()}",
            "aggregate": self.aggregate,
            "accumulate": "true",
            "includeIdle": "true",
        }
        if self.idle_by_node:
            # One idle row per node instead of per cluster, so idle capacity
            # can be traced to the node pool that holds it.
            params["idleByNode"] = "true"
        return self._get("/allocation", params=params)

    def parse(self, payload: Any) -> list[CostRow]:
        rows: list[CostRow] = []
        for window in _windows(payload):
            for name, alloc in window.items():
                if not isinstance(alloc, dict):
                    continue
                rows.append(self._row(name, alloc))
        return rows

    def _row(self, name: str, alloc: dict[str, Any]) -> CostRow:
        props = alloc.get("properties") or {}
        raw_labels: dict[str, Any] = {}
        raw_labels.update(props.get("labels") or {})
        # Labels are the owner contract; an annotation with the same key must
        # not silently override one.
        for key, value in (props.get("annotations") or {}).items():
            raw_labels.setdefault(key, value)
        # Node labels (where OpenCost exports them) name the node pool an idle
        # row sits on. They never override a workload label.
        for key, value in (props.get("nodeLabels") or {}).items():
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
