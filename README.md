# unalloc

**Find the AI spend nobody owns.** Joins OpenCost allocation data with LLM provider bills and reports what's unattributed.

[![ci](https://github.com/timurista/unalloc/actions/workflows/ci.yml/badge.svg)](https://github.com/timurista/unalloc/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/timurista/unalloc/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/timurista/unalloc/blob/main/pyproject.toml)
[![arXiv](https://img.shields.io/badge/arXiv-2609.24991-b31b1b.svg)](https://arxiv.org/abs/2609.24991)
[![Explorer](https://img.shields.io/badge/explorer-live-1f5b45.svg)](https://timurista.github.io/unalloc/explorer.html)
[![DOI](https://zenodo.org/badge/1368528624.svg)](https://doi.org/10.5281/zenodo.22761012)

**Project site: [timurista.github.io/unalloc](https://timurista.github.io/unalloc/)**, with the findings, case studies, [paper (arXiv:2609.24991)](https://arxiv.org/abs/2609.24991), [blog post](https://timurista.github.io/unalloc/blog/who-pays-for-the-kv-cache.html), [GPU addendum](https://timurista.github.io/unalloc/blog/gpu-validation.html) and [ledger explorer](https://timurista.github.io/unalloc/explorer.html).

OpenCost tells you what your Kubernetes workloads cost. Your provider dashboard tells you what your OpenAI and Anthropic calls cost. Getting both into one view is possible today — OpenCost has an OpenAI plugin — but the answer still depends on a join nobody checks: the same dollar can arrive through both your gateway and your provider bill, and the labels that say who owns it are set per workload, not per pod template. `unalloc` pulls all four sources into one normalized ledger, joins them on a label dimension you choose, and reports the number your finance team keeps asking for: how much of this month's AI spend can't be attributed to any team — and how much of the rest was only rescued by a fallback key.

> **Avoid double counting before interpreting totals.** By default, the CLI requests all four sources: OpenCost, LiteLLM, OpenAI and Anthropic. It appends their normalized `CostRow`s into one ledger; it does **not** automatically deduplicate the same economic spend across sources. Gateway charges can also appear in provider bills (or OpenCost plugin output). Choose non-overlapping sources for your setup. For traffic fully covered by LiteLLM, use `--source opencost --source litellm` only if OpenCost excludes those same provider charges. Direct-provider-only traffic needs a separate coverage plan. The bundled fixtures are built not to overlap: their LiteLLM rows route to Azure OpenAI, Vertex AI and Bedrock, which unalloc does not pull directly, and their OpenCost rows are self-hosted workloads only ([fixture notes](https://github.com/timurista/unalloc/blob/main/src/unalloc/fixtures/README.md)). Fixture totals are synthetic demonstrations, not validated unique spend.

## The output

```
$ unalloc report --fixtures --dimension team

╭──────────────────────────── unalloc ─────────────────────────────╮
│ 73.5% of $66,630.38 AI spend is unattributed                     │
│ $48,983.14 has no 'team' label                                   │
╰──────────────────────────────────────────────────────────────────╯

                        Spend by team
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┓
┃ team            ┃        Cost ┃ Share ┃ Sources                               ┃ Rows ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━┩
│ platform        │  $13,166.02 │ 19.8% │ litellm, opencost                     │    2 │
│ search          │   $4,481.22 │  6.7% │ litellm, opencost                     │    2 │
│ <unallocated>   │  $48,983.14 │ 73.5% │ anthropic, litellm, opencost, openai  │   11 │
└─────────────────┴─────────────┴───────┴───────────────────────────────────────┴──────┘
```

Then the actionable half: a labeling backlog sorted by dollars.

```
$ unalloc labels --fixtures --dimension team

      Labeling backlog — rows missing 'team', by cost
┏━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃  # ┃ Source   ┃ Cost object               ┃       Cost ┃ Labels it does have        ┃
┡━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│  1 │ opencost │ inference/vllm-llama-70b  │ $19,147.10 │ cluster, controller, ...   │
│  2 │ opencost │ __idle__                  │  $6,070.00 │ cluster                    │
│  3 │ litellm  │ bedrock/claude-opus-5     │  $5,412.75 │ environment, model         │
└────┴──────────┴───────────────────────────┴────────────┴────────────────────────────┘
```

`inference/vllm-llama-70b` is the whole pitch: $19K of GPU spend carrying a `costCenter` label but no `team`, sitting next to $5K of Claude spend routed through the gateway to Bedrock on an unlabeled legacy key. Two systems, one gap, no existing tool that shows them in the same table.

Add a fallback and unalloc says how much of the "allocated" spend only got there through it, so a fallback onto something that is not an owner can't hide inside the headline:

```
$ unalloc report --fixtures -D team --fallback namespace
│ 37.9% of $66,630.38 AI spend is unattributed                     │
│ $25,237.54 has no 'team' label                                   │
│ $23,745.60 attributed only via fallback (namespace)              │
```

Then check the ledger against what the providers billed. With `--fixtures`, the bundled sample invoices are used:

```
$ unalloc reconcile --fixtures
┏━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Source    ┃     Ledger ┃   Invoice ┃            Delta ┃ Status     ┃
┡━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ anthropic │  $8,737.03 │ $8,779.84 │  $-42.81 (-0.5%) │ matched    │
│ litellm   │ $11,444.27 │         — │                — │ no-invoice │
│ openai    │  $4,031.36 │ $4,412.80 │ $-381.44 (-8.6%) │ under      │
│ opencost  │ $42,417.72 │         — │                — │ no-invoice │
└───────────┴────────────┴───────────┴──────────────────┴────────────┘
The ledger does not tie out. Attribution built on this is not defensible yet.
```

Anthropic agrees within the 1% tolerance. OpenAI billed $381 more than its costs endpoint reported, so any attribution built on that ledger understates OpenAI spend until the gap is explained.

## Environment-lifetime accounting example

A new [repository-only case study](case_studies/environment_lifetime/README.md) separates
summed request duration from environment-lifetime memory in a synthetic, offline fixture.
It splits overlapping requests within each environment, preserves uncovered capacity as a
residual, and shows that missing request telemetry can change attribution while totals still
reconcile exactly. Equal sharing and constant memory are explicit modeling choices, not
measured AWS ownership. No AWS ingestion, pricing, savings, or production CLI integration
is claimed. Clone the repository to run it; case studies are not installed by `pip install unalloc`.

```bash
python3 -m case_studies.environment_lifetime
python3 -m unittest discover -s case_studies/environment_lifetime -t . -v
```

## Install

```bash
pip install unalloc                               # or: uv tool install unalloc
unalloc report --fixtures --fallback cost_center  # works immediately, no infrastructure needed
unalloc reconcile --fixtures                      # ledger vs. sample invoices
unalloc --version
```

From a clone:

```bash
make dev      # editable install with test + lint tooling
make demo     # all three commands against bundled fixtures
make check    # ruff + pytest, same as CI
```

Or as a container, which needs no Python on the host:

```bash
docker build -t unalloc .
docker run --rm unalloc report --fixtures -D team

# against real systems, reachable from the container
docker run --rm --network host --env-file .env unalloc report -D team
```

Copy `.env.example` to `.env` for the source configuration. unalloc stores
nothing: no database, no state directory, no cached credentials.

## Usage

```bash
# What percentage of spend has no owner?
unalloc report --dimension team --days 30

# Accept a second-best key before declaring a row unallocated
unalloc report -D team --fallback namespace --fallback cost_center

# Fail a CI job when more than 10% of spend is unowned
unalloc report -D team --budget 10

# Which label keys does my data actually have?
unalloc labels --available

# The backlog honours the same fallbacks as the report
unalloc labels -D team --fallback namespace

# Does the ledger tie out to the invoice?
unalloc reconcile --invoice openai=4031.36 --invoice anthropic=8737.03

# Your clusters call the owner "tenant"? Map it without editing code
unalloc report -D team --alias tenant=team

# Shared vLLM split by LiteLLM tokens, warm GPU pool idle to its owner
unalloc report -D team --config unalloc.toml

# Pipe it into something else
unalloc report --json | jq '.unallocated_pct, .fallback_usd'
```

Configure sources by environment variable:

| Variable | Purpose |
| --- | --- |
| `UNALLOC_OPENCOST_URL` | OpenCost API root, e.g. `http://opencost.opencost:9003` |
| `UNALLOC_LITELLM_URL` | LiteLLM proxy root |
| `UNALLOC_LITELLM_KEY` | LiteLLM master or admin key |
| `OPENAI_ADMIN_KEY` | OpenAI org admin key (costs endpoint) |
| `ANTHROPIC_ADMIN_KEY` | Anthropic org admin key (cost report endpoint, sent as `x-api-key`) |
| `UNALLOC_OPENAI_URL`, `UNALLOC_ANTHROPIC_URL` | Optional overrides for the public API roots, e.g. a proxy |
| `UNALLOC_CONFIG` | Optional policy file, same as `--config` |

Restrict the run with `--source` to avoid double counting: if LiteLLM covers all provider traffic and OpenCost excludes overlapping provider charges, use `--source opencost --source litellm` and skip the direct provider adapters. Confirm coverage and overlap for your setup. The [end-to-end case study](#case-studies-and-paper) demonstrates the resulting double count with synthetic billing and invoices; it does not measure customer savings.

The case-study invoices and monthly cost pools are synthetic or illustrative. The GPU result covers one H100, one model and one two-minute run per load; waiting-request telemetry was sampled about every 0.5 seconds. Allocation-rule disagreement does not establish a uniquely correct charge or production savings.

## Reproducing a result

A percentage that ends up in a finance deck will be questioned later, after the
source data has moved on. A path is not enough to answer that: a fixture or an
export can be rewritten under the same name, and a live billing API answers a
re-run with today's data. So `report --json` carries a `provenance` block, and
`--keep-inputs` retains the exact payloads it parsed:

```bash
unalloc report -D team --json --keep-inputs runs/2026-09/ > runs/2026-09.json
unalloc verify runs/2026-09.json --inputs runs/2026-09/
# reproduced: 73.5% unallocated of $66,630.38, result sha256:…
```

The provenance block records the unalloc version, the window (live runs only;
fixtures carry their own dates), a digest of the label alias table, and one
entry per requested source: its status, the SHA-256 of the payload bytes, and
the rows it produced. A source that failed or had no input is recorded as
`failed` or `missing` rather than dropped, and every command warns on stderr
when the ledger is partial, because the percentage then covers the loaded
sources only.

`verify` exits with a code that says which boundary moved:

| Exit | Meaning |
| --- | --- |
| 0 | Reproduced: same inputs, same result digest |
| 3 | Cannot reconstruct: a retained input is missing, or its bytes changed |
| 4 | Inputs match but the result differs: a rule or the tool changed in between |
| 5 | The recorded result does not conserve its own total (a dollar counted twice or dropped) |

A digest proves byte identity, not correctness. It cannot tell you a meter was
accurate or a rule was fair, and it can only rebuild a result when the bytes
it names were kept. Retained payloads contain your billing data; store them
like the invoices they came from.

## Shared GPUs, idle pools and custom owner labels

On a GPU cluster the biggest numbers are often the hardest to own. One vLLM
deployment serves several teams but shows up as one OpenCost row with one owner
or none. KEDA keeps a warm floor of GPU nodes for one team, and that capacity
lands in `__idle__` with only a cluster label. A `--config` TOML file states
how to assign those costs, without editing code:

```toml
[aliases]                     # raw label key -> canonical key
tenant = "team"
"vcluster.loft.sh/namespace" = "team"   # path-style keys match whole

[[split]]                     # one shared deployment, divided by usage
name = "shared-vllm-llama-70b"
match = { namespace = "inference", controller = "vllm-llama-70b" }
by = "tokens"                 # or "requests", "spend"
usage = { model = "hosted_vllm/llama-3.3-70b" }   # filter on LiteLLM rows

[idle]                        # idle capacity, owned by node pool
pool_label = "karpenter.sh/nodepool"
owners = { gpu-warm-search = "search", gpu-warm-research = "research" }

[opencost]                    # optional: override the query grouping verbatim
# aggregate = "namespace,controller,label:team,label:tenant"
```

- **Aliases** work like the built-in table (`team_id`, `owner`, `squad` →
  `team`). `--alias KEY=CANONICAL` adds one from the command line and overrides
  the file. An explicit `team` label still wins over an aliased one.
- **Split** divides each matching OpenCost row by the attribution dimension
  of the LiteLLM rows in the same window: tokens, request count, or LiteLLM
  spend. The shares add up to exactly the original row. Usage with no
  owner stays unallocated rather than being spread across the teams that are
  labelled, and a rule with no matching usage leaves the row as it was and
  says why.
- **Idle** gives each node's idle cost to the owner of its node pool.
  OpenCost's `/allocation` returns idle as one cluster-wide `__idle__` row,
  even with `idleByNode=true` (verified live on OpenCost 1.121.5). So with an
  `[idle]` rule, unalloc also reads `/assets` for nodes, which gives each node's
  cost and labels, empty nodes included. It then splits the `__idle__` row
  across nodes by node cost minus pod allocations. The idle total is exactly
  OpenCost's; only how it divides across nodes is estimated. The pool label is
  matched as written and in its Prometheus-sanitized form
  (`karpenter.sh/nodepool` → `karpenter_sh_nodepool`). Pools with no listed
  owner stay unallocated and are reported separately.
- **OpenCost grouping** follows `-D` and `--fallback`. OpenCost returns only the
  labels it aggregated on, so the query is now built from the dimension, its
  fallbacks, any raw keys aliased onto them and the labels split rules match
  on, plus `node` and the pool label when an idle rule is set. Before 0.4.0 it
  was always `namespace,controller,label:team`, and that is still the result
  for `-D team` with no policy. The query uses the
  Prometheus label name, so a Kubernetes label `costCenter` has to be named in
  `[opencost] aggregate` explicitly.

Every report that uses a policy says what it moved: a line per split and idle
rule in the table output, and a `policies` block in `--json`. The policy is also
recorded in provenance, so `unalloc verify` replays it without the original
file. A split is an allocation rule, not a measurement. Tokens are a
reasonable proxy for GPU time on one model, but they ignore prompt-versus-decode
cost and batching effects (see [the KV-cache case study](#case-studies-and-paper)).
If LiteLLM also puts a price on self-hosted traffic, the gateway spend and the
GPU row count the same capacity twice. Leave self-hosted models unpriced in
the gateway (spend 0, as in the example) and split by tokens or requests.

A worked example ships in [examples/gpu_shared/](examples/gpu_shared/):

```bash
unalloc report --fixtures --fixture-dir examples/gpu_shared -s opencost -s litellm \
  --config examples/gpu_shared/unalloc.toml
# 92.7% unallocated without the policy, 8.4% with it: the unowned share of the
# vLLM row ($1,800) and idle on the general pool ($500) remain.
```

## How it works

```
  OpenCost /allocation ─┐
  LiteLLM /spend/logs  ─┤
  OpenAI  org costs    ─┼──▶ normalize (label canonicalization + aliases)
  Anthropic cost report ┘              │
                                       ▼
                                    CostRow[]
                                       │
                      ┌────────────────┼────────────────┐
                      ▼                ▼                ▼
                  attribute        reconcile          labels
              (unallocated %)   (vs invoice)     (backlog by $)
```

Everything rests on one dataclass. An adapter's only job is turning a provider payload into `CostRow`s; it never aggregates, filters or decides anything about attribution. Adding a provider is one file and one fixture.

Two design choices worth calling out:

**Money is `Decimal`, never `float`.** Attribution that disagrees with the invoice by a cent per row is how you lose an argument with finance.

**Label canonicalization is the actual hard part.** OpenCost gives you `label_costCenter`. LiteLLM gives you `team_id` or a `team:platform` request tag. OpenAI gives you a project ID. None of those join on a naive dict lookup, so every adapter runs its labels through `normalize.py` first, which strips provider prefixes (repeatedly, so `label_app_kubernetes_io_name` and `app.kubernetes.io/name` agree), converts camelCase, and applies an alias table you can extend per-org. When two raw keys land on the same canonical key, a fixed precedence decides - explicit key, then alias, then rewritten key, then path-derived key - so the result never depends on the order a provider serialized its labels in.

## Case studies and paper

Six studies push real (or realistically simulated) inference workloads through unalloc's own adapters, including a run with vLLM on an NVIDIA H100. They exposed nine defects in the tool along the way, all fixed with regression tests, and they're written up as a paper: **[Who Pays for the KV Cache? (arXiv:2609.24991)](https://arxiv.org/abs/2609.24991)**, a preprint that has not been peer reviewed. The PDF built from this repository is at [paper/unalloc-case-studies.pdf](https://github.com/timurista/unalloc/blob/main/paper/unalloc-case-studies.pdf). For the readable version, see the [blog post](https://timurista.github.io/unalloc/blog/who-pays-for-the-kv-cache.html) and the [GPU addendum](https://timurista.github.io/unalloc/blog/gpu-validation.html) on the [project site](https://timurista.github.io/unalloc/).

| Study | What runs | Headline |
| --- | --- | --- |
| [`kv_cache`](https://github.com/timurista/unalloc/blob/main/case_studies/kv_cache) | Discrete-event vLLM-style engine: paged KV blocks, prefix caching, continuous batching, preemption | Step-time metering shows ~0% idle once any request is in flight; KV-memory metering leaves a large share of the bill unowned |
| [`torch_kv`](https://github.com/timurista/unalloc/blob/main/case_studies/torch_kv) | A from-scratch PyTorch decoder with a real KV cache serving a 4-tenant trace | Token and measured-compute allocation rules differ by 33 points for a RAG tenant ($5.7K of an illustrative monthly pool) |
| [`distributed`](https://github.com/timurista/unalloc/blob/main/case_studies/distributed) | Tensor and pipeline parallel on `torch.distributed` (gloo), verified against a single-process reference | Owner label on LeaderWorkerSet leaders only: 66% unallocated; falling back to `name` "fixes" it by sending 61% to a Helm chart name |
| [`hybrid_e2e`](https://github.com/timurista/unalloc/blob/main/case_studies/hybrid_e2e) | The real CLI as a subprocess against live mock OpenCost / LiteLLM / OpenAI / Anthropic APIs (Postgres-backed LiteLLM in the dev container) | Enabling every source double counts $11.8K; reading only page one of the billing APIs reports 25% of spend |
| [`use_cases`](https://github.com/timurista/unalloc/blob/main/case_studies/use_cases) | Labeling Pareto, per-feature unit economics, self-host break-even, CI budget gate | Three label fixes take a 67%-unallocated org under 10% |
| [`gpu_validation`](https://github.com/timurista/unalloc/blob/main/case_studies/gpu_validation) | Real vLLM 0.29 serving Qwen2.5-7B on a DigitalOcean H100, driven with the simulator's tenants ([runbook](https://github.com/timurista/unalloc/blob/main/case_studies/gpu_validation/RUNBOOK.md), [evidence](https://github.com/timurista/unalloc/tree/main/case_studies/results/gpu_validation/evidence)) | Token and equal time-share allocation rules differ by 12–14 points for search; GPU "utilization" reads 97% at 2 req/s and 99% at 16 req/s |
| [`idle_live`](https://github.com/timurista/unalloc/blob/main/case_studies/idle_live) | The `[idle]` rule against live OpenCost 1.121.5 on a DigitalOcean cluster with an H100 node pool ([walkthrough](https://github.com/timurista/unalloc/blob/main/case_studies/idle_live/WALKTHROUGH.md), [evidence](https://github.com/timurista/unalloc/tree/main/case_studies/results/idle_live/evidence)) | `/allocation` returns one cluster-wide `__idle__` row even with `idleByNode=true`; splitting it by node assets moved the warm GPU pool's idle to its owner (55.0% → 3.2% unallocated) with the idle total unchanged |

```bash
make research            # build ./.venv-research: CPU torch, notebook tooling, typst
                         # (the targets below find it on their own; or pass PY=...)
make case-studies        # all five, full size (a few minutes)
make paper               # figures + PDF
make notebook            # execute case_studies/unalloc_case_studies.ipynb
make ui                  # ledger explorer on http://127.0.0.1:8765
```

![Share of a shared vLLM pod's bill under five metering rules](https://raw.githubusercontent.com/timurista/unalloc/main/paper/figures/kv_shares.png)

The **[ledger explorer](https://timurista.github.io/unalloc/explorer.html)** (or `python -m case_studies.ui` locally) shows every dataset row by row: pick the label that means "owner", add fallbacks, and watch each row resolve to a team, a fallback value, or the backlog. `python -m case_studies.ui --export explorer.html` writes a self-contained copy you can share.

## Development environment

An isolated dev stack lives in [`.devcontainer/`](https://github.com/timurista/unalloc/blob/main/.devcontainer): a Python 3.11 workspace with the case-study dependencies (CPU-only PyTorch) and a small Postgres that backs the mock LiteLLM spend-log store. Open the folder in VS Code's Dev Containers, or from a terminal:

```bash
make devcontainer          # docker compose up
make devcontainer-check    # lint, tests and every case study at smoke size, inside the container
```

## Scope, and what this is not

OpenCost 1.121.0 added inference cost tracking for vLLM and llm-d deployments: cost per million tokens, KV-cache-corrected pricing, shared infrastructure attribution. That is excellent and `unalloc` does not reimplement it. Those rows arrive through the same `/allocation` shape and land in this ledger tagged `unalloc_layer=inference`.

OpenCost can also bring external provider spend alongside Kubernetes cost through its plugin interface, including an OpenAI plugin announced in November 2024. So "Kubernetes cost and provider cost in one place" is not a gap `unalloc` invented, and it is not the claim here.

What `unalloc` does is narrower: read all four sources yourself — OpenCost, a LiteLLM gateway, and the OpenAI and Anthropic billing APIs directly — and answer one question about the join. Which dollars carry no owner, which were rescued only by a fallback key that may be pointing at a Helm chart rather than a team, and which arrived twice because the gateway and the provider both reported them. That is the seam it lives in, and nowhere else. It is:

- **not** a dashboard — it prints a number and exits (the explorer is a case-study companion, not part of the CLI)
- **not** an optimizer — it makes no recommendations about rightsizing or commitments
- **not** a collector — it queries systems you already run, and stores nothing

## Roadmap

- [ ] Prometheus exporter so `unalloc_unallocated_ratio` can be alerted on
- [ ] OpenCost external-cost plugin, so LLM API spend appears natively in OpenCost
- [ ] Per-feature unit economics using the `quantity`/`unit` fields already carried on `CostRow`
- [ ] Azure OpenAI and Bedrock adapters
- [x] `--budget` mode: exit non-zero when unallocated share crosses a threshold, for CI
- [x] Result provenance and `unalloc verify`: rebuild an earlier report from retained inputs, or say why it can't be
- [ ] `--exclude label=value` on a source, so gateway traffic can be dropped from provider billing instead of whole sources
- [ ] Warn when distinct raw label keys collide on one canonical key
- [x] Org-specific label aliases from `--alias` or a config file
- [x] Split a shared inference deployment by LiteLLM tokens, requests or spend
- [x] Assign idle capacity by node pool owner
- [x] OpenCost aggregation follows the attribution dimension

## Contributing

Adding a source is deliberately small: implement `parse()` on a `Source` subclass, add a fixture to `src/unalloc/fixtures/`, add a case to `tests/test_sources.py`. The fixtures are the contract, so a PR with a real (scrubbed) payload from a provider is valuable even without the adapter.

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

## Citing

If you use the findings, please cite the paper, a preprint on arXiv ([arXiv:2609.24991](https://arxiv.org/abs/2609.24991), cs.DC):

```bibtex
@misc{urista_kvcache_2026,
  author        = {Urista, Timothy},
  title         = {Who Pays for the {KV} Cache? Attributing Shared {AI} Inference Spend Across {Kubernetes} and {LLM} Provider Bills},
  year          = {2026},
  eprint        = {2609.24991},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  doi           = {10.48550/arXiv.2609.24991},
  url           = {https://arxiv.org/abs/2609.24991}
}
```

If you use the software itself, cite the archived release. GitHub's "Cite this repository" button produces the same entry from [`CITATION.cff`](https://github.com/timurista/unalloc/blob/main/CITATION.cff).

- **All versions:** [doi:10.5281/zenodo.22761012](https://doi.org/10.5281/zenodo.22761012), which always resolves to the latest release — currently 0.3.0. The paper describes 0.2.3; 0.3.0 adds result provenance and `unalloc verify` and changes no attribution result
- **Version 0.2.1:** [doi:10.5281/zenodo.22761013](https://doi.org/10.5281/zenodo.22761013)

```bibtex
@software{urista_unalloc_2026,
  author  = {Urista, Timothy},
  title   = {unalloc: find the AI spend nobody owns},
  version = {0.3.0},
  year    = {2026},
  doi     = {10.5281/zenodo.22761012},
  url     = {https://github.com/timurista/unalloc}
}
```

## License

Apache 2.0, matching OpenCost.
