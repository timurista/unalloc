# Testing idle cost by node pool on a live GPU cluster

A step-by-step walkthrough of how unalloc's idle-by-node-pool rule was checked
against a real OpenCost install on a rented DigitalOcean H100, what broke, and
what changed as a result. Every command and its output is saved in
[`../results/idle_live/evidence/`](../results/idle_live/evidence/).

**Date:** 2026-12-09. **Cluster lifetime:** 10:36 to 10:54 PST, about 20 minutes.
**Approximate cost:** $1.50 (one H100 node plus two small CPU nodes).

## The short version

- A user (`pmady`) reported that the 0.4.0 idle rule can't match anything on a
  live OpenCost, because it reads a `nodeLabels` field that OpenCost doesn't
  have. They were right.
- The live test showed the problem goes deeper. OpenCost's `/allocation` API
  always returns idle cost as **one** cluster-wide `__idle__` row, even with
  `idleByNode=true`. There is no per-node idle row to match at all.
- The test also found an older bug: unalloc sent OpenCost a window format
  (`2026-12-08,2026-12-09`) that OpenCost 1.121.5 rejects with
  `400 illegal window`. unalloc's live OpenCost path had never run against a
  real OpenCost, only against mock servers.
- The fix reads each node's cost and labels from OpenCost's `/assets` endpoint
  and splits the single idle row across nodes. On the live cluster, the warm
  GPU pool's idle went to its owner and the unallocated share dropped from
  55.0% to 3.2%, with the idle total preserved to the last decimal.

## Background: what idle cost is and why pools matter

OpenCost prices every node and then charges each pod for the CPU, memory and
GPU it requested or used. Whatever the node cost that no pod was charged for
is **idle**: capacity you paid for and nobody used.

On GPU clusters idle is often the largest single number. A common pattern is
a team that keeps a warm floor of GPU nodes (for example through KEDA with a
minimum replica count) so its inference service never waits for a cold start.
Those nodes sit mostly empty, so most of their cost lands in idle. By default,
idle has no owner. The team that asked for the warm capacity should own it.

Kubernetes already records which team the capacity belongs to: node pools.
On DigitalOcean every node carries `doks.digitalocean.com/node-pool`. On
Karpenter it's `karpenter.sh/nodepool`, and on GKE
`cloud.google.com/gke-nodepool`. The idle rule maps a pool to an owner:

```toml
[idle]
pool_label = "doks.digitalocean.com/node-pool"
owners = { gpu-warm-search = "search" }
```

The rule is only useful if unalloc can tell which node each dollar of idle
came from. That is the question this test answers.

## Step 1: Check the claims in the source before spending money

**What we did.** Before renting anything, I read the OpenCost source on GitHub
with `gh api` to check each claim in the comment.

**Why.** Reading source is free and takes minutes. A cluster costs money by
the minute. If the claims were wrong, there would be nothing to test.

**What we found.** Each claim checked out:

1. `AllocationProperties` (in `core/pkg/opencost/allocationprops.go`)
   serializes `cluster`, `node`, `container`, `controller`, `controllerKind`,
   `namespace`, `pod`, `services`, `providerID`, `labels`, `annotations`,
   `namespaceLabels` and `namespaceAnnotations`. There is no `nodeLabels`. The
   0.4.0 adapter read a field that never exists.
2. `applyLabels` (in `pkg/costmodel/allocation_helpers.go`) copies each node's
   labels into the labels of the pods running on that node. Node labels do
   reach the API, but on pod rows, not on idle rows.
3. A comment in `resToNodeLabels` says labels come from Prometheus "in
   prometheus sanitized state", so `karpenter.sh/nodepool` arrives as
   `karpenter_sh_nodepool`.

I also found a fourth problem the comment didn't mention. unalloc normalizes
label keys, and a path-style key like `karpenter.sh/nodepool` becomes its last
segment, `nodepool`. The sanitized key `karpenter_sh_nodepool` doesn't match
`nodepool`, so even with the right data the rule would have missed.

**Lesson.** When someone reports that your integration can't work, check the
upstream source first. Here it confirmed the bug for free and surfaced a
second one.

## Step 2: The first fix, and why it wasn't enough

The commenter suggested building a node-to-pool map from the pod rows (option
1), because pods carry both `node` and the node's labels. I implemented that:

- Match the pool label in both its written form and its sanitized form.
- Learn `(cluster, node) → pool` from pod rows, then look up each idle row's
  node.
- Add `node` and the sanitized pool label to the OpenCost `aggregate` query
  when an idle rule is set. OpenCost only keeps a property through aggregation
  if every row in the group shares it, so without `node` in the grouping, a
  deployment spread across nodes loses its node.

The unit tests passed. But they passed against fixtures I wrote, in the shape
I *believed* OpenCost returns. That belief was the thing under test, so the
next step was a real cluster.

## Step 3: Plan the live test

**What the test needs:**

- A Kubernetes cluster with at least two node pools, so idle can belong to
  different owners.
- Prometheus and OpenCost, installed the standard way.
- A workload that holds a GPU node for one team, and some unrelated workload.
- unalloc pointed at the live OpenCost API.

**Why DigitalOcean Kubernetes (DOKS).** It labels every node with its pool
automatically, the control plane is free, and you pay per second for nodes.
An earlier unalloc GPU run already used DigitalOcean (see
[`../gpu_validation/RUNBOOK.md`](../gpu_validation/RUNBOOK.md)).

**Why a GPU at all.** The idle mechanics are the same on CPU nodes, so a GPU
isn't strictly required. It makes the test realistic: the scenario being
fixed is a warm GPU floor, and GPU nodes dominate idle cost.

**Cost controls, decided before creating anything:**

1. Pick the cheapest GPU size DOKS accepts.
2. Arm a watchdog the moment the cluster exists. It deletes the cluster after
   75 minutes whatever else happens.
3. Install Prometheus with no persistent volume. A Kubernetes volume becomes
   a DigitalOcean block storage volume that can outlive the cluster and keep
   billing.
4. Delete the cluster with `--dangerous`, which also removes any volumes and
   load balancers it created.
5. After deleting, list clusters, droplets, volumes and load balancers to
   confirm nothing is left.

On DigitalOcean a powered-off GPU droplet still bills. Deleting is the only
way to stop charges.

## Step 4: Get GPU capacity

Evidence: [`01_capacity.txt`](../results/idle_live/evidence/01_capacity.txt).

First, list the GPU sizes DOKS node pools accept, and their prices:

```bash
doctl kubernetes options sizes | grep -i gpu
doctl compute size list    # gpu-4000adax1-20gb $0.76/h, gpu-l40sx1-48gb $1.57/h
```

Then create the cluster with the cheapest one:

```bash
doctl kubernetes cluster create unalloc-idle-test --region tor1 --version 1.36.6-do.1 \
  --tag unalloc-idle-test \
  --node-pool "name=cpu-general;size=s-4vcpu-8gb;count=2" \
  --node-pool "name=gpu-warm-search;size=gpu-4000adax1-20gb;count=1"
```

DigitalOcean answered `422 region has insufficient capacity`. I retried the
RTX 4000 Ada and L40S sizes in nyc2, atl1, ams3, sfo3 and nyc3, and all were
refused. A size appearing in the size list doesn't mean any region has one
free right now.

An H100 pool (about $3.39 to $4.41 per hour) was accepted in nyc2 on the first
try. The node pool names matter: they become the
`doks.digitalocean.com/node-pool` label, so `gpu-warm-search` is the pool the
idle rule maps to the `search` team.

The watchdog went in immediately:

```bash
nohup sh -c 'sleep 4500; doctl kubernetes cluster delete <cluster-id> --dangerous --force' &
```

**Lesson.** GPU capacity is the scarce resource, not money. Have a fallback
size ready and a cleanup path armed before the expensive thing exists.

## Step 5: Install Prometheus and OpenCost

Evidence: [`02_install.txt`](../results/idle_live/evidence/02_install.txt).

```bash
helm install prometheus --repo https://prometheus-community.github.io/helm-charts prometheus \
  --namespace prometheus-system --create-namespace \
  --set prometheus-pushgateway.enabled=false --set alertmanager.enabled=false \
  --set server.persistentVolume.enabled=false \
  -f https://raw.githubusercontent.com/opencost/opencost/develop/kubernetes/prometheus/extraScrapeConfigs.yaml

helm install opencost --repo https://opencost.github.io/opencost-helm-chart opencost \
  --namespace opencost --create-namespace
```

Why each choice:

- **`extraScrapeConfigs.yaml`** is the scrape config OpenCost's docs ship. It
  tells Prometheus to scrape OpenCost's own metrics, which include the node
  and pod label metrics OpenCost needs.
- **Pushgateway and Alertmanager off.** The test doesn't use them, and fewer
  pods means less noise in the cost data.
- **`persistentVolume.enabled=false`.** No block storage volume, so nothing
  survives the cluster to keep billing. Metrics live in memory, which is fine
  for a 20-minute test.
- **Default OpenCost chart.** The point is to test what a typical install
  returns, so nothing about OpenCost was customized.

The result was OpenCost 1.121.5 and Prometheus 3.16.0, all pods running.

## Step 6: Deploy workloads that tell a story

Evidence: [`03_workloads.txt`](../results/idle_live/evidence/03_workloads.txt),
[`workloads.yaml`](../results/idle_live/evidence/workloads.yaml).

Two deployments recreate the scenario:

- **`search/rerank`**, labeled `team: search`, pinned to the
  `gpu-warm-search` pool with a `nodeSelector`. It requests
  `nvidia.com/gpu: 1` and runs `nvidia-smi -L; sleep infinity`. This is the
  "warm floor": it holds the GPU and does no work, like a team reserving
  capacity. Its log showed `GPU 0: NVIDIA H100 80GB HBM3`, which confirms the
  GPU and its drivers were real and usable.
- **`batch/etl`**, two replicas with **no** team label, pinned to
  `cpu-general`. It represents the unowned spend every real cluster has.

The toleration for `nvidia.com/gpu` lets the pod schedule on a GPU node that
might be tainted against ordinary workloads.

## Step 7: Read the raw API before running unalloc

Evidence: [`04_raw_shapes.txt`](../results/idle_live/evidence/04_raw_shapes.txt),
[`raw_A_v040.json`](../results/idle_live/evidence/raw_A_v040.json),
[`raw_B_fixed.json`](../results/idle_live/evidence/raw_B_fixed.json).

**Why.** If you run the tool and it gives a wrong number, you don't know
whether the tool or your assumption about the data is wrong. Look at the
data first, then run the tool. I port-forwarded OpenCost and queried
`/allocation` directly with `curl`.

**Query A** is what unalloc 0.4.0 sends:
`aggregate=namespace,controller,label:team&idleByNode=true`. The results:

- The idle row is named `__idle__` and its properties are only
  `['cluster']`. There's no node and no labels.
- Most pod rows lost `node` and their labels through aggregation, because
  pods in a group didn't share them.

**Query B** adds `node` and `label:doks_digitalocean_com_node_pool` to the
aggregate, which is what the step-2 fix sends. The results:

- Pod rows now carry `node`, and many carry the pool label, sanitized as
  `doks_digitalocean_com_node_pool`. This matches the commenter's description.
- Every node, including the GPU node, had at least one pod row with its pool.
  DaemonSets like `prometheus-node-exporter` and the NVIDIA device plugin run
  on every node, so in practice few nodes are truly empty.
- The idle row was **still** one `__idle__` with only `cluster`.

## Step 8: The surprise — `idleByNode` doesn't split the response

Evidence: [`05_idle_variants.txt`](../results/idle_live/evidence/05_idle_variants.txt).

The comment said that with `idleByNode=true`, idle rows are named
`<cluster>/<node>/__idle__`. That's true inside OpenCost, but not in the HTTP
response. I tried five query variants, including `aggregate=node` and an
undocumented `splitIdle=true`. Every one returned a single `__idle__` row with
`node: None`.

To find out why, I traced the code path:

1. The `/allocation` handler (`pkg/costmodel/aggregation.go`) reads
   `idleByNode` and passes it to `QueryAllocation`.
2. `computeIdleAllocations` does compute one idle row per node.
3. `AllocationSet.AggregateBy` (`core/pkg/opencost/allocation.go`), step 11:
   "Combine all idle allocations into a single `__idle__` allocation", unless
   `options.SplitIdle` is set.
4. The HTTP handler never sets `SplitIdle`. Searching the repository finds it
   only in the library code, never in the API layer.

So `idleByNode` changes *how* idle is computed. Each node's idle is computed
on its own, so an over-requested node can't hide another node's idle. But the
per-node rows are merged back into one before the response is sent.

**Lesson.** Reading source tells you what a function does. Only an end-to-end
call tells you what the API returns. Both the commenter and I had read the
code correctly, and we were both wrong about the response, because the step
that merged the rows was in a different file. The commenter's option 1 can't
work on this OpenCost version: there's no per-node idle row to look up.

## Step 9: Pivot to node assets

Evidence: [`06_assets.txt`](../results/idle_live/evidence/06_assets.txt),
[`raw_assets_nodes.json`](../results/idle_live/evidence/raw_assets_nodes.json).

The commenter's option 2 was to get node labels from a second source. OpenCost
already has one, `/assets?filterTypes=Node`. Each node asset carries:

- the node's total cost for the window, with CPU, GPU and RAM broken out;
- the node's labels, sanitized, including `doks_digitalocean_com_node_pool`.

It includes nodes with no pods, which pod rows can't.

With node costs and per-node pod allocations, you can estimate each node's
share of idle:

```
node idle estimate = node asset cost − sum of pod allocations on that node   (floored at 0)
```

unalloc then splits OpenCost's single `__idle__` row across nodes in
proportion to those estimates. The idle **total** stays exactly what OpenCost
reported. unalloc estimates only how it divides across nodes, and records the
inputs on each row (`node_cost`, `node_allocated`) so you can audit it.

Why split OpenCost's total instead of using the estimates directly? OpenCost's
idle includes adjustments (it reconciles allocations against asset costs in
ways unalloc doesn't reimplement). Keeping OpenCost's total means unalloc
never disagrees with OpenCost about how much idle exists, only about who owns
it.

## Step 10: The test catches an older bug

Evidence: [`07a_first_attempt.txt`](../results/idle_live/evidence/07a_first_attempt.txt),
[`08_window_formats.txt`](../results/idle_live/evidence/08_window_formats.txt).

The first live run of the fixed unalloc failed:

```
opencost: Client error '400 Bad Request' for url
  'http://localhost:9003/assets?window=2026-12-08%2C2026-12-09&...'
```

I tested window formats against both endpoints:

| Window | `/assets` | `/allocation` |
| --- | --- | --- |
| `2026-12-08,2026-12-09` (what unalloc sent) | 400 `illegal window` | 400 `illegal window` |
| `2026-12-08T00:00:00Z,2026-12-10T00:00:00Z` | 200 | 200 |
| `1d` | 200 | 200 |
| `2026-12-08T19:07:13Z,2026-12-09T19:07:13Z` (unaligned) | 200 | 200 |

`/allocation` rejected the bare-date window too. unalloc has sent that format
since its first release, so `unalloc report` against a live OpenCost 1.121.5
fails outright. The unit tests and case studies never caught it because they
use mock OpenCost servers that accept any window.

The fix sends RFC 3339 timestamps: `2026-12-08T19:07:13Z,2026-12-09T19:07:13Z`.
That also makes the window `[now − days, now]` instead of whole calendar
days, which matches what `--days` says.

**Lesson.** A mock tests your code against your assumptions about an API. One
real call tests the assumptions. It is worth running one even when the change
under test seems small.

## Step 11: Run unalloc live and check the result

Evidence: [`07_unalloc_live.txt`](../results/idle_live/evidence/07_unalloc_live.txt),
[`09_conservation.txt`](../results/idle_live/evidence/09_conservation.txt),
[`live_report.json`](../results/idle_live/evidence/live_report.json).

```bash
export UNALLOC_OPENCOST_URL=http://localhost:9003
unalloc report -s opencost -D team -d 1 --config live.toml --json --keep-inputs kept
```

| | Without the idle rule | With the idle rule |
| --- | --- | --- |
| `search` | $0.11417 | $0.24382 |
| unallocated | $0.13933 (55.0%) | $0.007980 (3.2%) |

The idle row became three node rows:

| Node | Pool | Node cost | Allocated to pods | unalloc's share of idle |
| --- | --- | --- | --- | --- |
| `gpu-warm-search-3tr6g2` | `gpu-warm-search` | $0.246034 | $0.11560 | $0.13041 → `search` |
| `cpu-general-3tr6gl` | `cpu-general` | $0.002896 | $0.00052 | $0.002375 (no owner) |
| `cpu-general-3tr6gt` | `cpu-general` | $0.002896 | $0.00051 | $0.002385 (no owner) |
| **Total** | | | | **$0.135170** |

Three checks on this result:

1. **Conservation.** OpenCost's `__idle__` row was $0.13517. The three node
   rows sum to $0.135170. No money was created or lost.
2. **Independent agreement.** The per-node estimates (node cost minus
   allocations) sum to $0.135196, within $0.00003 of OpenCost's own idle
   figure. The estimate method agrees with OpenCost's math.
3. **Reproducibility.** `unalloc verify live_report.json --inputs kept`
   rebuilt the same result digest from the retained payload, without the
   cluster.

The `cpu-general` pool has no listed owner, so its idle stays unallocated and
the report says so on its own line. That is deliberate: the rule assigns only
what the config names.

**About the dollar amounts.** They are small because the data covered a few
minutes, and because OpenCost priced these nodes from its default pricing
configuration, not DigitalOcean's bill. The H100 node shows $0.25 for roughly
20 minutes; DigitalOcean's list price works out to over $1. Treat these
numbers as relative weights. Pricing accuracy is OpenCost's job and outside
this test.

## Step 12: Tear down and prove nothing is billing

Evidence: [`10_teardown.txt`](../results/idle_live/evidence/10_teardown.txt).

```bash
pkill -f "port-forward svc/opencost"
doctl kubernetes cluster delete <cluster-id> --dangerous --force
kill <watchdog-pid>
```

Then confirm, rather than assume:

```bash
doctl kubernetes cluster list
doctl compute droplet list | grep -E "cpu-general|gpu-warm-search"
doctl compute volume list
doctl compute load-balancer list
```

The test cluster and its three nodes were gone. Four volumes and one load
balancer remained. Before calling that a leak, I checked what they were
attached to: droplets `610352181` and `610352184`, tagged
`k8s:0686faea-…`. That is a different, pre-existing cluster on the account.
The test nodes were droplets `628171716` to `628171718`. Nothing from the test
was left running.

**Lesson.** "Delete succeeded" isn't the same as "nothing is billing." List
every resource type that can outlive a cluster, and trace each leftover to
its owner before deleting anything you didn't create.

## What changed in unalloc (0.4.1)

- **Idle by node pool works against real OpenCost.** With an `[idle]` rule,
  unalloc also reads `/assets` for nodes and splits the cluster-wide
  `__idle__` row per node, preserving OpenCost's total.
- **Pool labels match in sanitized form.** `karpenter.sh/nodepool` also
  matches `karpenter_sh_nodepool`.
- **The OpenCost window is RFC 3339.** Live `report`, `labels` and
  `reconcile` now work against OpenCost 1.121.5.
- **The `nodeLabels` read is gone.** The field doesn't exist.
- **The pod-row map from step 2 stays as a fallback.** If a payload already
  has per-node idle rows that carry a node but no labels, the pool still
  resolves through pods on that node.

## What we learned

1. Check claims against the source before paying for infrastructure. It
   confirmed the report and found a second bug.
2. Source reading isn't enough. The decisive fact, that idle rows are merged
   before the response, was in a different file from the code we read.
3. Mocks can hide whole classes of bugs. A one-line window format bug blocked
   every live OpenCost run and survived every test.
4. Look at raw API output before running your tool on it.
5. Keep the upstream total and estimate only the split. You can then always
   reconcile with the source of truth.
6. GPU capacity, not price, limits ad-hoc testing. Plan a fallback size.
7. Arm the cleanup before creating the expensive resource, and verify the
   cleanup by listing what's left.

## Limitations

- The test used one cluster, one OpenCost version (1.121.5) and about 20
  minutes of data. Another version could return per-node idle rows directly.
  unalloc handles that through the pod-row fallback, but that path was not
  observed live.
- The per-node split is an estimate. A node whose pods were allocated more
  than the node cost is floored at zero, so its "negative idle" isn't
  credited back to other nodes.
- Node assets depend on Prometheus having node metrics for the window. A node
  that was created and destroyed between scrapes may not appear.

## Reproduce it

Prerequisites: an authenticated `doctl`, `kubectl`, `helm`, and unalloc
installed from this repository. Expect about $1.50 for 20 minutes.

```bash
# 1. Cluster (try other regions or sizes if you get a 422 capacity error)
doctl kubernetes cluster create unalloc-idle-test --region nyc2 --version 1.36.6-do.1 \
  --tag unalloc-idle-test \
  --node-pool "name=cpu-general;size=s-4vcpu-8gb;count=2" \
  --node-pool "name=gpu-warm-search;size=gpu-h100x1-80gb;count=1" --wait
ID=$(doctl kubernetes cluster get unalloc-idle-test --format ID --no-header)
nohup sh -c "sleep 4500; doctl kubernetes cluster delete $ID --dangerous --force" &

# 2. Prometheus and OpenCost (commands in step 5), then the workloads
kubectl apply -f case_studies/results/idle_live/evidence/workloads.yaml

# 3. Wait a few minutes for data, then run unalloc
kubectl -n opencost port-forward svc/opencost 9003:9003 &
export UNALLOC_OPENCOST_URL=http://localhost:9003
unalloc report -s opencost -D team -d 1 \
  --config case_studies/results/idle_live/evidence/live.toml

# 4. Tear down and verify (step 12)
doctl kubernetes cluster delete "$ID" --dangerous --force
doctl kubernetes cluster list; doctl compute volume list; doctl compute load-balancer list
```

## Evidence index

| File | What it shows |
| --- | --- |
| `01_capacity.txt` | GPU sizes, prices, the 422 capacity refusals, the watchdog (transcribed) |
| `02_install.txt` | Node pools and the Helm installs |
| `03_workloads.txt` | Workload rollout and `nvidia-smi` output |
| `04_raw_shapes.txt` | Row shapes for the 0.4.0 query (A) and the node-aware query (B) |
| `05_idle_variants.txt` | Five query variants, all returning one `__idle__` row |
| `06_assets.txt` | Node assets with costs and pool labels |
| `07a_first_attempt.txt` | The 400 `illegal window` failure (transcribed) |
| `07_unalloc_live.txt` | unalloc with and without the rule, and `verify` |
| `08_window_formats.txt` | Window formats accepted by each endpoint |
| `09_conservation.txt` | Per-node idle rows summing to OpenCost's idle total |
| `10_teardown.txt` | Deletion and the post-teardown resource listing |
| `raw_*.json`, `kept_opencost_payload.json` | Raw API responses and the payload `verify` replays |
| `live.toml`, `workloads.yaml`, `live_report.json` | Config, manifests and the live report |
