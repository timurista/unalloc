# Changelog

## 0.4.1 — 2026-12-09

Fixes found by a user report and a live test against OpenCost 1.121.5 on DigitalOcean ([walkthrough](case_studies/idle_live/WALKTHROUGH.md)).

### Fixed
- Live OpenCost runs failed with `400 illegal window`: unalloc sent bare dates (`2026-12-08,2026-12-09`), which `/allocation` and `/assets` reject. The window is now RFC 3339 timestamps covering `[now - days, now]`. This affected every live `report`, `labels` and `reconcile` that included OpenCost since the first release; fixture runs and the mock-server case studies were unaffected.
- The `[idle]` rule matched nothing on a live install. It read `properties.nodeLabels`, which OpenCost does not have, and OpenCost's `/allocation` returns idle as one cluster-wide `__idle__` row even with `idleByNode=true`. With an idle rule, the adapter now also reads `/assets?filterTypes=Node` and splits that row across nodes by node cost minus pod allocations. The idle total is exactly OpenCost's; each node row records `node_cost` and `node_allocated`.
- Pool labels are matched in their Prometheus-sanitized form too (`karpenter.sh/nodepool` → `karpenter_sh_nodepool`), which is how OpenCost reports node labels.
- With an idle rule, the OpenCost aggregate also includes `node` and the pool label, so pod rows keep them through aggregation.

### Changed
- When an idle rule is set, the OpenCost payload kept by `--keep-inputs` is `{"allocation": ..., "assets": ...}`. Plain `/allocation` payloads still parse as before.
- `examples/gpu_shared/` uses the response shape OpenCost actually returns. Its results are unchanged.
- A 0.4.0 report that used an `[idle]` rule no longer reproduces under `verify` (exit 4, version changed), because the idle summary gained a `via_pods` field. Reports without an idle rule are unaffected.

### Added
- `case_studies/idle_live/`: a step-by-step walkthrough (Markdown and PDF) of the live test, with raw API responses and command output in `case_studies/results/idle_live/evidence/`.

## 0.4.0 — 2026-12-07

Changes from user feedback about running unalloc on GPU clusters.

### Added
- `--alias KEY=CANONICAL` (repeatable) on `report`, `labels` and `reconcile`, so an org that records ownership in `tenant` or a vCluster label can map it to `team` without editing code. Path-style keys such as `vcluster.loft.sh/namespace` match the whole key, not their last segment.
- `--config PATH` (or `UNALLOC_CONFIG`): a TOML policy file with `[aliases]`, `[[split]]`, `[idle]` and `[opencost]` sections.
- `[[split]]` divides a shared cost object, such as one vLLM deployment serving several teams, by each team's LiteLLM tokens, request count or spend in the same window. The shares add up to exactly the original row. Usage with no owner stays unallocated.
- `[idle]` gives idle rows to the owner of their node pool (for example `karpenter.sh/nodepool`). Live runs request `idleByNode=true`, and the OpenCost adapter reads `nodeLabels`. Unmapped and unlabeled idle rows stay unallocated and are reported separately.
- Reports that apply a split or idle rule say what they moved: one line per rule in the table output and a `policies` block in `--json`. The policy is recorded in provenance, so `unalloc verify` replays it without the config file.
- `examples/gpu_shared/`: a synthetic shared-vLLM and warm-pool example (92.7% unallocated without the policy, 8.4% with it).

### Changed
- The OpenCost `aggregate` query follows `--dimension` and `--fallback`, plus any raw keys aliased onto them and the labels split rules match on. It used to be `namespace,controller,label:team` for every dimension, which dropped labels such as `cost_center` from live results. `-D team` with no policy sends the same query as before. `[opencost] aggregate` overrides it verbatim.
- The provenance `aliases_sha256` digests the effective alias table, including user aliases. With no aliases it is unchanged, so 0.3.x results still verify.

Reports run without a policy have the same body and digest as in 0.3.3. Fixture results are unchanged: 73.5% of $66,630.38.

## 0.3.3 — 2026-11-13

### Added
- Repository-only synthetic environment-lifetime memory allocation case study: per-environment overlap handling, exact equal-share allocation, explicit uncovered residual, and missing-telemetry comparison.
- 43 focused tests and reproducible output checks in CI. The synthetic fixture reconciles 270 GB-seconds as 120 assigned plus 150 residual; omitting a request still reconciles, illustrating why conservation does not prove correct attribution.

No production CLI or source-adapter behavior changes. This is not AWS ingestion, an observed AWS bill, CPU billing, or a savings claim. The case study lives in the GitHub source tree and source archive, not the PyPI wheel/sdist. The package patch includes updated README metadata and version identity.

## 0.3.2 — 2026-10-05

### Added
- `unalloc --version` (and `-V`), alongside the existing `unalloc version` command.
- `reconcile --fixtures` reconciles against bundled sample invoices when no `--invoice` is given: Anthropic ties out within tolerance and OpenAI shows an $381.44 (8.6%) gap, so the invoice check can be demoed without inventing a number. An explicit `--invoice` replaces the bundled ones.

### Changed
- The bundled LiteLLM fixture now routes to Azure OpenAI, Vertex AI and Bedrock instead of the OpenAI and Anthropic APIs, so the default four-source demo no longer counts gateway spend that the direct provider fixtures could also bill. Dollar amounts are unchanged: the fixture headline is still 73.5% of $66,630.38. `src/unalloc/fixtures/README.md` documents what each fixture covers.
- The quick start shows `--fallback cost_center` and `reconcile --fixtures`; `make demo` uses the bundled invoices.

Fixture attribution results are unchanged. The LiteLLM fixture bytes changed, so its provenance digest differs from 0.3.1.

## 0.3.1 — 2026-10-05

### Documentation
- Prominent source-overlap warning: the CLI defaults to all four sources and appends normalized rows without automatic economic deduplication. Source selection must account for both coverage and overlap.
- Research summaries describe disagreement between allocation rules rather than established overcharging or mispricing. GPU queue claims are limited to no waiting observed at about 0.5-second telemetry sampling.
- Synthetic billing and illustrative allocation pools, and the one-GPU/model/run-per-load limits, are explicit.

Accounting behavior and source defaults are unchanged. This patch includes the corrected README in package metadata and distributions; provenance reports version 0.3.1.

## 0.3.0 — 2026-10-04

### Added
- `report --json` carries a `provenance` block: unalloc version, window (live runs), alias-table digest, one entry per requested source with its status, payload SHA-256, byte count and row count, and a digest of the result body.
- `report --keep-inputs DIR` writes the exact payloads the run parsed, named like the bundled fixtures, so the run can be replayed without the network.
- `unalloc verify RESULT --inputs DIR` rebuilds a report from retained inputs. Exit 0 when it reproduces; 3 when an input is missing or its bytes changed at the same path; 4 when the inputs match but the result does not, naming a version or alias-table change; 5 when the recorded result does not conserve its own total.
- Every command warns on stderr when the ledger is partial, naming each source that failed or had no input.
- `Source.fetch_payload()` returns the raw provider payload; `fetch()` is now `parse(fetch_payload())` on the base class.

### Fixed
- A failed live source was printed to stderr and then dropped, so `report --json` gave no sign that its percentage covered only some sources. It is now recorded as `failed` in the provenance block.
- With `--fixtures` and a missing fixture file, the "skipping" notice went to stdout and made `report --json` output invalid JSON. It goes to stderr.

Attribution results are unchanged: every fixture report from 0.2.3 reproduces exactly.

## 0.2.3 — 2026-09-21

### Fixed
- Figure 9's within-run spread is drawn as its own vertical bar rather than an error bar hung off the whole-run point. The old form had to clip whenever the whole-run share fell outside the window quartiles, which it does at three of the eight plotted points — the whole-run share is weighted by each window's traffic, so it need not lie inside the quartiles of its own windows.
- §9 no longer presents the window statistics as a bootstrap confidence interval or as a bound on uncertainty. Consecutive windows of one run are not independent observations, so the paragraph now reports median, interquartile range and sign as descriptive statistics of that run, and the cross-reference matches what the figure actually draws. `bootstrap_ci` is renamed `resample_range`, and the metrics key `divergence_mean_ci95` becomes `divergence_mean_resample_range`.
- arXiv kit refreshed against the built PDF: 14 pages, AI-use disclosure on page 13, and the concept DOI in the Comments field. The standalone abstract gained the synthetic-scenario qualification and the session-initial arrival-rate clarification that the paper's abstract already carried.

### Added
- `tests/test_paper_numbers.py` also checks the submission kit: the page, figure and table counts against the committed PDF, the concept DOI in both the kit and the paper, and the standalone abstract's length and scope wording.

## 0.2.2 — 2026-09-21

### Fixed
- Paper Table 3: the time-share entries at the 8 and 16 requests/s loads printed the raw shares while the caption promised overhead redistributed; they are 4.7% and 5.3%. The 12–14 point headline result is unaffected — the figure and the divergence metric already redistributed.
- Paper: the configured load is now stated as the arrival rate of session-initial requests, distinguished throughout from completed throughput (3.7–26.9 requests/s), which includes the follow-up turns of multi-turn sessions.
- Paper: "none waited in the queue" is now scoped to what was measured — no queued request in any half-second telemetry sample.
- Paper: the CPU-versus-GPU gap is reported as a difference between two experiments rather than an effect with a measured cause; the fixed-overhead explanation is labelled a hypothesis, since model, software, hardware and workload all differ.
- Paper: the abstract marks the 66% and 61% distribution results as a constructed scenario built on synthetic allocations.
- Paper and README: OpenCost's OpenAI plugin and inference accounting are acknowledged, and the novelty claim narrowed to the implementation and the reproducible characterization of the failure modes. FOCUS added as related work.
- Paper: Shapley is described as a reference for a specified cost function rather than a ground truth for rental bills; the Pope, DistServe, ABACUS and Cost-Governed RAG comparisons are bounded to what those works support; CPU collective fractions are no longer called an upper bound for NVLink GPUs.
- Bibliography: official proceedings links, retrieval dates for mutable documentation, Shapley page range, and the ABACUS preprint dated to its 22 December 2024 submission.

### Added
- `bench.py --repeats n`: independent runs per load level, each with a fresh seed, with the load levels interleaved so session drift does not land on one of them. `analyze.py` groups repeats by rate and reports the median and range across them.
- Within-run stability: both meters recomputed in ten-second windows of each run, with quartiles and a bootstrap confidence interval for the mean, warm-up window excluded. The published single runs now carry error bars in the GPU figure and a confidence interval in §9; none of the intervals approaches zero.
- `tests/test_paper_numbers.py`: the GPU results table, its prose ranges and its scope claims are checked against `metrics.json`, so a stale table fails the build. This is the test that would have caught the redistribution error above.
- `paper/REFERENCE-AUDIT.md`: the 23-reference source audit behind the corrections.

## 0.2.1 — 2026-09-14

### Changed
- Paper prepared for arXiv: abstract leads with the attribution failures at the seams between ledgers and the H100 result; metering results are framed as disagreement between rules rather than over-charging, since none is a ground truth; new Related Work section (JouleShare, LLMVisor, PrefixShield, Cost-Governed RAG and others); defect catalogue moved to Appendix A; use of AI tools disclosed.
- `paper/build.py` fails on Typst that compiles but renders wrong (`~`, `;` after a citation, unescaped dollar amounts).

### Added
- `case_studies/gpu_validation`: benchmark client, fake server, remote setup script, analysis and evidence renderer for validating the metering results with real vLLM on a GPU, plus a DigitalOcean runbook. First run: H100, vLLM 0.29.0, Qwen2.5-7B-Instruct, 6,241 requests, 0 errors.
- Blog addendum with the verified GPU specs, results and bring-up/teardown evidence.
- Paper §9, "Validation on a datacenter GPU", with the H100 results table and figure; abstract, methodology table and limitations updated to match.

## 0.2.0 — 2026-09-13

Validated against five inference case studies; see `paper/unalloc-case-studies.pdf`.

### Fixed
- OpenAI and Anthropic adapters lost their default API URLs whenever the CLI passed an unset environment variable, so every live fetch failed.
- The Anthropic Admin API is now called with `x-api-key` and `anthropic-version` instead of a Bearer token.
- Provider cost APIs are paged with `has_more` / `next_page`; previously only the first page was read.
- OpenCost component costs are summed as `Decimal` when `totalCost` is absent, never through `float`.
- Stacked label prefixes are all stripped (`label_app_kubernetes_io_name` → `name`).
- Canonical-key collisions resolve by a fixed precedence instead of arrival order (explicit key, alias, rewritten key, path-derived key).
- OpenCost annotations no longer override labels with the same key.
- `unalloc labels` honours `--fallback`, and exits 1 when no rows load instead of printing "Nothing unallocated".

### Added
- `report --budget PCT` exits 2 when the unallocated share exceeds `PCT`, for CI gates.
- Reports show the spend attributed only through a fallback key (`fallback_usd` in `--json`).
- Case studies (`case_studies/`), a Typst paper (`paper/`), a ledger explorer, a companion notebook and a dev container with Postgres.

## 0.1.0

Initial release: OpenCost, LiteLLM, OpenAI and Anthropic adapters; `report`, `labels` and `reconcile`.
