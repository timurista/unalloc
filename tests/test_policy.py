"""Allocation policy: aliases, shared-deployment splits, idle by node pool,
and the OpenCost aggregate that has to carry the labels attribution needs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from unalloc.cli import app
from unalloc.core import policy as policies
from unalloc.core.attribute import attribute
from unalloc.core.models import CostRow
from unalloc.core.normalize import normalize_labels
from unalloc.core.policy import Policy, PolicyError
from unalloc.sources.opencost import OpenCostSource

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "gpu_shared"
CONFIG = EXAMPLE / "unalloc.toml"
BASE = ["--fixtures", "--fixture-dir", str(EXAMPLE), "-s", "opencost", "-s", "litellm"]

runner = CliRunner()
T0 = datetime(2026, 8, 1, tzinfo=UTC)
T1 = datetime(2026, 9, 1, tzinfo=UTC)
MID = datetime(2026, 8, 15, tzinfo=UTC)


def _row(source, name, amount, labels, *, tokens=None, start=T0, end=T1):
    return CostRow(
        source=source,
        name=name,
        amount_usd=Decimal(amount),
        start=start,
        end=end,
        labels=labels,
        quantity=Decimal(tokens) if tokens is not None else None,
        unit="tokens" if tokens is not None else None,
    )


def _usage(team, tokens, *, model="hosted_vllm/llama", when=MID):
    labels = {"model": model, **({"team": team} if team else {})}
    return _row("litellm", "req", "0", labels, tokens=tokens, start=when, end=when)


SHARED = {"namespace": "inference", "controller": "vllm"}


def _split_policy(by="tokens", usage=None):
    return policies.from_dict(
        {"split": [{"name": "vllm", "match": SHARED, "by": by, "usage": usage or {}}]}
    )


# --- aliases ---------------------------------------------------------------------


def test_alias_maps_a_custom_owner_label_onto_team():
    assert normalize_labels({"tenant": "a"}) == {"tenant": "a"}
    aliases = policies.parse_alias_flags(["tenant=team"])
    assert normalize_labels({"label_tenant": "a"}, aliases) == {"team": "a"}


def test_explicit_team_label_still_wins_over_an_alias():
    aliases = policies.parse_alias_flags(["tenant=team"])
    assert normalize_labels({"tenant": "x", "team": "y"}, aliases) == {"team": "y"}


def test_path_alias_matches_the_whole_key_not_its_last_segment():
    # vCluster puts the virtual namespace in a path-style label. Canonicalizing
    # it to `namespace` would collide with the host namespace every row has.
    aliases = policies.parse_alias_flags(["vcluster.loft.sh/namespace=team"])
    labels = normalize_labels(
        {"vcluster.loft.sh/namespace": "payments", "namespace": "vcluster-a"}, aliases
    )
    assert labels == {"team": "payments", "namespace": "vcluster-a"}


def test_bad_alias_flag_is_a_usage_error():
    with pytest.raises(PolicyError):
        policies.parse_alias_flags(["tenant"])
    result = runner.invoke(app, ["report", "--fixtures", "--alias", "nope"])
    assert result.exit_code == 2


def test_alias_flag_reaches_the_adapters_and_the_provenance():
    plain = runner.invoke(app, ["report", *BASE, "--json"])
    aliased = runner.invoke(app, ["report", *BASE, "--json", "-a", "tenant=team"])
    plain_body, aliased_body = json.loads(plain.stdout), json.loads(aliased.stdout)
    def research(body):
        return {b["key"]: b["amount_usd"] for b in body["buckets"]}["research"]

    # LiteLLM already tags research ($0); the alias adds the `tenant` trainer.
    assert research(plain_body) == "0"
    assert research(aliased_body) == "3000.0"
    prov = aliased_body["provenance"]
    assert prov["policy"] == {"aliases": {"tenant": "team"}}
    assert prov["aliases_sha256"] != plain_body["provenance"]["aliases_sha256"]


def test_no_policy_keeps_the_pre_policy_report_shape():
    body = json.loads(runner.invoke(app, ["report", "--fixtures", "--json"]).stdout)
    assert "policies" not in body
    assert "policy" not in body["provenance"]
    assert body["unallocated_pct"] == "73.5"


# --- splitting a shared deployment -------------------------------------------------


def test_split_follows_token_share_and_conserves_the_row():
    rows = [
        _row("opencost", "inference/vllm", "1000.00", dict(SHARED)),
        _usage("search", 600),
        _usage("ads", 300),
        _usage(None, 100),
    ]
    applied = policies.apply(rows, _split_policy(), "team")
    report = attribute(applied.rows, "team")
    amounts = {b.key: b.amount_usd for b in report.buckets}
    assert amounts == {
        "search": Decimal("600.00"),
        "ads": Decimal("300.00"),
        "<unallocated>": Decimal("100.00"),
    }
    assert report.total_usd == Decimal("1000.00")
    (outcome,) = applied.splits
    assert outcome.unowned_usd == Decimal("100.00")


def test_split_by_requests_counts_usage_rows():
    rows = [
        _row("opencost", "inference/vllm", "90", dict(SHARED)),
        _usage("a", 1),
        _usage("a", 1_000_000),
        _usage("b", 5),
    ]
    applied = policies.apply(rows, _split_policy(by="requests"), "team")
    shares = applied.splits[0].shares
    assert shares == {"a": Decimal("60"), "b": Decimal("30")}


def test_uneven_split_still_sums_exactly():
    rows = [
        _row("opencost", "inference/vllm", "100.00", dict(SHARED)),
        _usage("a", 1),
        _usage("b", 1),
        _usage("c", 1),
    ]
    applied = policies.apply(rows, _split_policy(), "team")
    parts = [r.amount_usd for r in applied.rows if r.source == "opencost"]
    assert len(parts) == 3
    assert sum(parts) == Decimal("100.00")


def test_usage_filter_and_window_limit_what_counts():
    rows = [
        _row("opencost", "inference/vllm", "100", dict(SHARED)),
        _usage("a", 100, model="hosted_vllm/llama"),
        _usage("b", 100, model="azure/gpt-4o"),  # other model: ignored
        _usage("c", 100, when=datetime(2026, 9, 2, tzinfo=UTC)),  # outside window
    ]
    applied = policies.apply(rows, _split_policy(usage={"model": "hosted_vllm/llama"}), "team")
    assert applied.splits[0].shares == {"a": Decimal("100")}


def test_split_without_usage_leaves_the_row_and_says_why():
    rows = [_row("opencost", "inference/vllm", "100", dict(SHARED))]
    applied = policies.apply(rows, _split_policy(), "team")
    assert applied.rows == rows
    assert applied.splits[0].skipped


def test_split_rule_needs_a_match():
    with pytest.raises(PolicyError):
        policies.from_dict({"split": [{"by": "tokens"}]})
    with pytest.raises(PolicyError):
        policies.from_dict({"split": [{"match": SHARED, "by": "vibes"}]})
    with pytest.raises(PolicyError):
        policies.from_dict({"splits": []})


# --- idle by node pool -------------------------------------------------------------


IDLE = {"idle": {"pool_label": "karpenter.sh/nodepool", "owners": {"warm-a": "search"}}}


def _pod(node, pool, amount="1", cluster="c"):
    labels = {"cluster": cluster, "node": node, "karpenter_sh_nodepool": pool}
    return _row("opencost", f"ns/app/{node}", amount, labels)


def _idle(node, amount, cluster="c"):
    labels = {"cluster": cluster, "node": node}
    return _row("opencost", f"{cluster}/{node}/__idle__", amount, labels)


def test_idle_pool_is_learned_from_pod_rows_on_the_same_node():
    # OpenCost idle rows carry only cluster and node; node labels arrive,
    # Prometheus-sanitized, on the pods that ran there.
    rows = [_pod("n1", "warm-a"), _pod("n2", "general"), _idle("n1", "40"), _idle("n2", "10")]
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    amounts = {b.key: b.amount_usd for b in attribute(applied.rows, "team").buckets}
    assert amounts == {"search": Decimal("40"), "<unallocated>": Decimal("12")}
    assert applied.idle.via_pods == 2
    assert applied.idle.unmapped_usd == Decimal("10")


def test_idle_on_an_empty_node_or_cluster_wide_stays_unallocated():
    rows = [_pod("n1", "warm-a"), _idle("n3", "7"), _row("opencost", "__idle__", "5", {})]
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    assert applied.idle.assigned_usd == 0
    assert applied.idle.unlabeled_usd == Decimal("12")


def test_idle_pool_lookup_is_per_cluster():
    rows = [_pod("n1", "warm-a", cluster="east"), _idle("n1", "9", cluster="west")]
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    assert applied.idle.unlabeled_usd == Decimal("9")


def test_node_with_conflicting_pool_labels_is_not_guessed():
    rows = [_pod("n1", "warm-a"), _pod("n1", "other"), _idle("n1", "3")]
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    assert applied.idle.unlabeled_usd == Decimal("3")


def test_pool_label_also_matches_its_canonical_form():
    rows = [
        _row("opencost", "ns/app/n1", "1", {"cluster": "c", "node": "n1", "nodepool": "warm-a"}),
        _idle("n1", "4"),
    ]
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    assert applied.idle.by_owner == {"search": Decimal("4")}


def _assets(*nodes):
    return {
        "data": {
            f"a/{name}": {
                "type": "Node",
                "properties": {"cluster": "c", "name": name},
                "labels": {"karpenter_sh_nodepool": pool},
                "totalCost": cost,
            }
            for name, pool, cost in nodes
        }
    }


def _alloc(*rows):
    data = {
        name: {"name": name, "properties": props, "totalCost": cost}
        for name, props, cost in rows
    }
    return {"data": [data]}


def test_opencost_splits_the_cluster_idle_row_by_node_assets():
    # What OpenCost 1.121.5 actually returns: one __idle__ row with only
    # `cluster`, even with idleByNode=true. Node assets carry cost and labels.
    payload = {
        "allocation": _alloc(
            ("ns/app/n1", {"cluster": "c", "node": "n1"}, 6.0),
            ("ns/app/n2", {"cluster": "c", "node": "n2"}, 9.0),  # over its node cost
            ("__idle__", {"cluster": "c"}, 10.0),
        ),
        "assets": _assets(("n1", "warm-a", 14.0), ("n2", "general", 8.0), ("n3", "warm-a", 2.0)),
    }
    rows = OpenCostSource().parse(payload)
    idle = {r.labels["node"]: r for r in rows if "__idle__" in r.name}
    # n1: 14 - 6 = 8, n2: floored at 0 (dropped), n3: empty node, 2 - 0 = 2.
    amounts = {n: r.amount_usd for n, r in idle.items()}
    assert amounts == {"n1": Decimal("8.0"), "n3": Decimal("2.0")}
    assert idle["n3"].labels["karpenter_sh_nodepool"] == "warm-a"
    assert sum(r.amount_usd for r in rows) == Decimal("25.0")
    applied = policies.apply(rows, policies.from_dict(IDLE), "team")
    assert applied.idle.by_owner == {"search": Decimal("10.0")}


def test_opencost_keeps_the_idle_row_without_usable_assets():
    payload = {
        "allocation": _alloc(("__idle__", {"cluster": "c"}, 5.0)),
        "assets": _assets(("n1", "warm-a", 0)),
    }
    (row,) = OpenCostSource().parse(payload)
    assert row.name == "__idle__" and row.amount_usd == Decimal("5.0")


def test_opencost_window_is_rfc3339():
    # 1.121.5 answers 400 "illegal window" to bare dates on both endpoints.
    from unalloc.sources.opencost import _window

    start = datetime(2026, 12, 8, 19, 7, 13, tzinfo=UTC)
    assert _window(start, MID) == "2026-12-08T19:07:13Z,2026-08-15T00:00:00Z"


def test_opencost_idle_by_node_row_parses_to_cluster_and_node():
    payload = {
        "data": [
            {
                "c/n1/__idle__": {
                    "name": "c/n1/__idle__",
                    "properties": {"cluster": "c", "node": "n1"},
                    "totalCost": 1,
                }
            }
        ]
    }
    (row,) = OpenCostSource().parse(payload)
    assert row.labels == {"cluster": "c", "node": "n1"}


# --- OpenCost aggregate ------------------------------------------------------------


def test_default_aggregate_is_unchanged_for_team():
    assert policies.opencost_aggregate("team") == "namespace,controller,label:team"


def test_aggregate_follows_dimension_fallbacks_and_aliases():
    policy = policies.from_dict(
        {
            "aliases": {"vcluster.loft.sh/namespace": "cost_center", "squad": "team"},
            "split": [{"match": {"namespace": "inference", "model_pool": "llama"}}],
        }
    )
    aggregate = policies.opencost_aggregate("cost_center", ["namespace", "cluster"], policy)
    assert aggregate.split(",") == [
        "namespace",
        "controller",
        "label:cost_center",
        "cluster",
        "label:vcluster_loft_sh_namespace",
        "label:model_pool",
    ]
    override = Policy(opencost_aggregate="namespace,label:cc")
    assert policies.opencost_aggregate("team", (), override) == "namespace,label:cc"


def test_live_fetch_sends_the_dimension_aggregate(monkeypatch):
    seen: dict[str, dict[str, str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = dict(request.url.params)
        return httpx.Response(200, json={"data": []})

    real = httpx.Client

    def client(*args, **kwargs):
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("UNALLOC_OPENCOST_URL", "http://opencost.test")
    result = runner.invoke(
        app, ["report", "-s", "opencost", "-D", "cost_center", "-f", "team", "-c", str(CONFIG)]
    )
    assert result.exit_code == 1  # no rows, but the query went out
    allocation = seen["/allocation"]
    assert allocation["aggregate"] == (
        "namespace,controller,label:cost_center,label:team,label:tenant,"
        "node,label:karpenter_sh_nodepool"
    )
    assert allocation["idleByNode"] == "true"
    assert "T" in allocation["window"] and allocation["window"].endswith("Z")
    assert seen["/assets"]["filterTypes"] == "Node"
    assert seen["/assets"]["window"] == allocation["window"]


# --- the example, end to end ---------------------------------------------------------


def test_gpu_example_report_with_policy():
    result = runner.invoke(app, ["report", *BASE, "--config", str(CONFIG), "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    amounts = {b["key"]: b["amount_usd"] for b in body["buckets"]}
    assert amounts == {"search": "15200.0", "research": "10000.0", "<unallocated>": "2300.0"}
    assert body["unallocated_pct"] == "8.4"
    split = body["policies"]["split"][0]
    assert split["shares"] == {"research": "5400.0", "search": "10800.0"}
    assert split["unowned_usd"] == "1800.0"
    assert body["policies"]["idle"]["assigned_usd"] == "4000.0"


def test_gpu_example_labels_backlog_drops_split_and_assigned_rows():
    result = runner.invoke(app, ["labels", *BASE, "--config", str(CONFIG), "--limit", "50"])
    assert result.exit_code == 0
    # Left: the unowned usage share of the vLLM row, the unmapped CPU pool idle,
    # and the zero-cost LiteLLM request with no team.
    assert result.stdout.count("│ opencost") == 2
    assert result.stdout.count("│ litellm") == 1


def test_verify_replays_the_recorded_policy_without_the_config(tmp_path):
    out = tmp_path / "result.json"
    kept = tmp_path / "inputs"
    result = runner.invoke(
        app,
        ["report", *BASE, "--config", str(CONFIG), "--json", "--keep-inputs", str(kept)],
    )
    assert result.exit_code == 0
    out.write_text(result.stdout)
    verified = runner.invoke(app, ["verify", str(out), "--inputs", str(kept)])
    assert verified.exit_code == 0, verified.output
    assert "reproduced: 8.4%" in verified.stdout
