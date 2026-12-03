<!-- Author: Winston Cai. -->

# Local serving and replay commands

Run from the repository root. v0.5.22 uses `baseline` and `remnant`. The
v0.5.18 examples use their original `native` and `direct` arguments.

The default pair is v0.5.18. Export `REMNANT_INTEGRATION=v0.5.22` to select
`third_party/{sglang,flashmla}-v0.5.22/`,
`Dockerfile.v0.5.22`, image `remnant:v0.5.22` and container `remnant-v0522`.
Both fork HEADs and nested CUTLASS must exactly match the selected parent pins.
Container-internal install paths stay unchanged; do not reuse binaries across
profiles. Override GPU IDs and ports explicitly if running both integrations.
The v0.5.22 [core model-free qualification](https://github.com/winstonxcai/flash-optimizations/blob/83530552f0e10bc08c03e1e69a928e3ccdc14d99/benchmarks/microbench/v0522-qualification-20261023/README.md)
does not establish full-model boot, live HiCache or serving performance, and this
reorganized parent image has not been built.

**GPUQ is only for queueing jobs on shared GPU servers (including the VDI host).**
It reserves exclusive GPUs; it is not required for local CPU checks, dedicated
machines or Modal. On shared machines, run GPU commands inside your GPUQ job or
active lease. Bare serving/capture examples below assume you already hold an
allocation. Build the image and prepare inputs before queueing GPU work.

## LongSWE concurrency sweep

This sweep supports DeepSeek V4 (`MODEL_FAMILY=dsv4`) only. GLM and V4.1
serving smokes use the maintained Modal runner.

The sweep measures successful requests/s under the same TTFT p90 budget.
`sweep-lswb.sh` owns one baseline or Remnant server, calls the existing
replay client for each point, and stops only its own server on every exit path.
No image builds, GPUQ submissions, source changes or automatic Git transfers occur.
Implementation is split between the small shell environment adapter and
`business_replay/sweep.py`, which owns configuration identity and artifact indexing;
existing replay code remains the numerical accounting owner.

Prepare the selected integration and existing container before queueing. Use the
same full image ID for both modes. `RESULTS_HOST` must remain under the host repository for the existing metrics mount.
GPUQ must set `CUDA_VISIBLE_DEVICES` with exactly
`TP` distinct devices; the sweep never chooses GPU IDs. The initial no-HiCache
protocol uses MF0.88, TP4, a 1,200-second dispatch window, original session-owned
scheduling, and the common C20/C22/C24/C26/C28/C30 ladder. The first v0.5.22 use
requires its integration launchers and GPU qualification; older launchers reject
that selector rather than silently using v0.5.18. Keep image/source files frozen
while either node has an active sweep.

Inside one authorized GPUQ job, for example:

```bash
REMNANT_INTEGRATION=v0.5.22 MEM_FRAC=0.88 TP=4 \
CONTAINER=remnant-v0522 PORT=30381 MASTER_PORT=29781 \
REPLAY_DATASET=/absolute/path/to/records \
REPLAY_MANIFEST=/absolute/path/to/manifest.json \
bash scripts/local/sweep-lswb.sh remnant \
  --concurrencies 20,22,24,26,28,30 --duration-s 1200 --repeats 1 \
  --tag no-hicache-slo --expected-image-id sha256:<full-image-id>
```

Use `baseline` in a separate invocation with distinct ports. Leave
`HICACHE_RATIO` unset for this first sweep. `--help` needs no Docker or replay data.
`--dry-run` performs read-only argument/source/container/data/port preflight and
prints the resolved plan without GPU allocation or output directories. Dry-run
permits missing GPUQ device assignments. It does not establish model startup,
actual graph capture, numerical correctness or serving performance.

Required arguments are mode, ordered distinct positive `--concurrencies`, a
simple `--tag`, and a full `--expected-image-id`. Defaults: `--duration-s 1200`,
`--repeats 1`, `--ttft-slo-ms 10000`, `--minimum-success-rate 0.99`, and
`--point-timeout-s` equal to duration +900 seconds. Server seed defaults to
20260919; existing environment variables select the serving configuration and
replay scheduler. The point timeout includes flushing, replay drain and collection;
model startup has a separate 1,800-second bound. Use a GPUQ job timeout covering
startup plus every point's bound and cleanup.

Repeats are consecutive per concurrency, e.g. C20 R1/R2/R3 then C22 R1/R2/R3.
Each replay starts a fresh client at the frozen manifest's initial order after a
successful idle/cache flush. Weights, compiled kernels and graphs remain loaded;
there is no added inference warm-up. These are repetitions within one boot, not
independent model startups. A failed TTFT or response-success gate is retained
and does not stop later points. Failed flushing, unhealthy server, changed
sources/settings, missing/inconsistent artifacts or timeout stop the sweep and
trigger owned-server cleanup. Exit zero means operational completion of every
point, not that every point passed its measured gates.

A unique `results/lswb-replay/<tag>-<mode>-<time>-<suffix>/` contains the resolved
`manifest.json`, reproduction command, shared `boot/` evidence and metrics,
`cN/repeat-NN/` replay artifacts, `replay.log`, and incremental `summary.json` /
`summary.csv`. Summaries preserve the existing runner's rates and duration basis;
original replay includes drain in its rate denominator, while request-slot FIFO
uses its existing fixed-window and queue-inclusive SLO accounting. Never combine
these protocols as one comparison. Completeness, response success (inclusive)
and TTFT p90 (strictly below threshold) are separate fields. All failed points
remain visible, and no best configuration is selected automatically. The legacy
request-timing collector is count-based; this script does not relabel it as an
exact per-request join or enable the older frontend diagnostic patch.

For direct replay use, `LSWB_RUN_ROOT` optionally supplies a fresh absolute output
path under `RESULTS_HOST/lswb-replay`; `REPLAY_MINIMUM_SUCCESS_RATE` forwards a
finite threshold in [0,1]. Unset both to preserve standalone defaults.

### HiCache reset qualification

A fixed `HICACHE_RATIO` reuses the existing CPU-L2 policy for an entire sweep.
A ratio alone does **not** establish equal host-memory bytes between modes.
The CPU implementation cannot establish that GPU copies finish before host/device
cache reset. Until independently qualified on H100, HiCache sweeps fail before
loading the model. Supply `HICACHE_RESET_RECEIPT=/absolute/path/to/receipt.json`
only after separately authorized reset qualification for that exact mode, ratio,
image and fork pair. The JSON receipt binds those identities to checks
`gpu_cache_empty`, `host_cache_empty`, and `transfers_drained`, all true, plus an
absolute `evidence_path` and its `evidence_sha256`. Required identity fields are
`image_id`, `integration`, `mode`, numeric `hicache_ratio`, and `fork_commits`
(the non-parent source-preflight keys and their exact commits). The receipt and
its hash are retained in the sweep manifest. This is an explicit evidence gate,
not a flag that certifies reset safety or proof that host budgets are matched.
Do not fabricate a receipt to bypass the GPU qualification gate.

CPU checks (no Docker server, weights or GPUs):

```bash
python3 -W error::ResourceWarning -m unittest \
  scripts.modal.tests.LswbSweepTests scripts.modal.tests.LocalScriptTests \
  scripts.modal.tests.ServingClientTests -v
bash -n scripts/local/sweep-lswb.sh scripts/local/bench-lswb.sh
```

A separately authorized two-point GPU smoke per mode remains required once the
v0.5.22 image is ready. Check cold-cache isolation, graph coverage, distinct
artifacts and server cleanup. Rollback: use `serve.sh` and `bench-lswb.sh` directly;
no runtime or kernel behavior changes in this sweep feature.

## CPU-L2 HiCache screening

Set `HICACHE_RATIO=2` before `serve.sh native` to enable CPU-L2 HiCache with
twice the device-pool page capacity, `write_through`, `kernel` transfers and
`layer_first` layout. Unset `HICACHE_RATIO` for the control. This adds no disk
storage. DeepSeek V4 supports ratio-based host sizing, not `--hicache-size`.
Check available host RAM and actual allocated pool bytes before measurement;
the ratio alone does not specify total host memory across all companion pools.

The first screen compares Native off/on at LongSWE original replay C40
(P=C40), MF0.88, TP4 H100 and 1,200 seconds, n=1 each. Use the same allocation,
fresh servers, seed, image and source for both legs. Record successful requests/s,
output tokens/s, TTFT p90, E2E, device/host cache hits, uncached prefill and
failures. Investigate host hits replacing recomputation before repeating or
sweeping concurrency; a C40 SLO miss is not evidence of a passing capacity.
Stop expansion if L2 sees no useful reuse or transfer costs outweigh savings.

## Isolated latent-KV capture

Capture reuses the **same `remnant:v0.5.18` image as serving**, but starts a
separate, short-lived container; it never runs inside or replaces the production
`remnant` container. No capture-specific image, tag or label is required, but
the normal serving image's integration/fork labels must match the selected pins.
The shell entry point owns all Docker operations: local image/component checks,
mounts, GPU selection/availability, container launch, timeouts and exact-container
cleanup. It does not source production environment defaults. It requires Docker,
`nvidia-smi` and GNU `timeout`.

### Prepare inputs on CPU

Ask Winston for the frozen, audited OpenHands cohort: `requests.jsonl`,
`manifest.json` and `audit.json` in one directory. These contain request/tool
payloads and stay outside Git; a clone does not include them. Use the original
files together, not a newly sampled cohort or manually edited receipts. The
local checkpoint must include all 48 shards, tokenizer/configuration files and
the original Hugging Face download metadata for revision
`7872f01b1d1fe23eabc4c98b48bffcef5a386062`.

Set absolute **host** paths below. The capture parent may exist, but its `scratch`
child must be new. This GPU-free command uses the serving image's existing
`calibrate.preflight` to validate inputs and generate `capture-config.json`,
`replay.jsonl` and the serving-tokenization audit; it does not load model weights.
The two-file source record is required by the existing shared-capture audit,
not by training/evaluation compatibility checks.

```bash
python3 scripts/sources.py .
CAPTURE_IMAGE=$(docker image inspect --format '{{.Id}}' "${IMAGE:-remnant:${REMNANT_INTEGRATION:-v0.5.18}}")
CAPTURE_MODEL=/data/models/DeepSeek-V4-Flash-0731
CAPTURE_COHORT=/data/pruning/cohort
CAPTURE_BASE=/data/capture
mkdir -p "$CAPTURE_BASE"
docker run --rm -i --pull never --network none \
  --mount "type=bind,src=$CAPTURE_COHORT,dst=/cohort,readonly" \
  --mount "type=bind,src=$CAPTURE_MODEL,dst=/model,readonly" \
  --mount "type=bind,src=$CAPTURE_BASE,dst=/capture-data" \
  --entrypoint python3 "$CAPTURE_IMAGE" - <<'PY'
import hashlib
import json
from pathlib import Path
from sglang.benchmark.remnant.calibrate import preflight

root = Path("/capture-data/scratch")
preflight(Path("/cohort"), Path("/model"), root, storage_schema=2, audit_shared=True)
source = Path("/sgl-workspace/sglang-remnant/python/sglang")
names = ("srt/remnant/capture.py", "benchmark/remnant/calibrate.py")
hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}
(root / "source-manifest.json").write_text(json.dumps({"source_sha256": hashes}, indent=2) + "\n")
PY
```

### Capture on four allocated GPUs

Keep the same resolved image ID and prepared paths. On a shared GPU server,
execute this inside the GPUQ allocation, using its assigned GPU IDs:

```bash
CAPTURE_GPUS=0,1,2,3 bash scripts/local/capture-latent.sh run \
  "$CAPTURE_IMAGE" "$CAPTURE_MODEL" \
  "$CAPTURE_BASE/scratch" "$CAPTURE_BASE/published" 3600 30312
```

Preparation above selects schema 2, audited capture and concurrency two. For a
later shared-only rollout (`audit_shared=false`), obtain a matching
`shared-audit-proof.json` from a completed audited pilot; do not disable auditing
or copy an unrelated proof to bypass this requirement. Scratch
and publication destinations must be distinct and writable. Scratch must retain
50 GiB free; existing client staging/publication limits and resume checks remain.
Do not use a read-only mount such as the server's `/mnt/public_data` as output.

The shared Dockerfile copies the fork's capture observer, runtime hooks and
calibration client (`calibrate.py`) alongside the compiled extensions. Use an
up-to-date local image from the normal [image workflow](#update-the-image);
rebuild before capture if those sources changed, not inside a running GPU job.
The shell verifies these components in a GPU-free container, then calls the client's
data preflight against the actual mounts. Missing prerequisites fail;
capture never builds, pulls, patches or updates an image. Container launches use
`--pull never`; no kernel build or production image/configuration change occurs.
Capture uses the selected integration's baseline cache, TP4, concurrency two,
and seed 42, with prefix reuse, overlap
scheduling and CUDA graphs disabled for this capture process only. Sharing the
image does not mean sharing production server settings or GPU allocations.

`3600` is the **total container budget**, including model startup, readiness,
replay and writer drain—not an additional hour after loading. The client gets
only the remaining time. Timeout/interruption stops the owned server process
group and exact capture container, with bounded cleanup; it never stops another
server. Logs and completed publication/progress artifacts remain available after
failure. Selected GPUs must already be allocated to you and unoccupied; the
launcher does not acquire GPUQ resources or terminate competing processes.

`bash scripts/local/capture-latent.sh --help` is safe locally and launches
nothing. The same shell script runs inside the container: it rechecks mounted
data, starts the baseline server, polls readiness, and gives `calibrate.py capture-client`
only the remaining budget. It owns and cleans up the server and client process
groups. Configuration, audit proof, writable storage, free-space and port checks
live in `calibrate.py capture-preflight`; tensor collection and publication are
unchanged. No separate Python orchestration module is required.

Using the shared image requires no capture-specific kernel build.
Shared-only rollout proofs are source-bound and must match its calibration
client and collector. A stale proof fails rather than being bypassed.

After successful capture, check the real publications with the existing integration
test in a **GPU-free** container using the same image. For this test the image must also
include the training test dependencies (Torch, NumPy and Matplotlib). This verifies
every configured issue/layer, quotas, all TP heads and baseline output/LSE. Audited
captures additionally verify exact cross-rank sharing. A missing or corrupt
publication fails. Audited capture requires at least two issues for the existing
shared-audit proof, which this check writes into the publication directory.
No model is loaded by this check:

```bash
docker run --rm --pull never --network none \
  --mount "type=bind,src=$PWD,dst=/capture-repo,readonly" \
  --mount "type=bind,src=$CAPTURE_BASE/published,dst=/published" \
  -e PYTHONPATH=/opt/sglang-runtime-fixes:/sgl-workspace/sglang-remnant/python:/capture-repo \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e REMNANT_CAPTURE_VALIDATION_ROOT=/published \
  -e REMNANT_CAPTURE_VALIDATION_RUNNER=/sgl-workspace/sglang-remnant/python/sglang/benchmark/remnant/calibrate.py \
  --entrypoint python3 "$CAPTURE_IMAGE" \
  -m unittest training.tests.test_integration.PublishedCaptureTests -v
```

## Update the image

Update outside running GPUQ jobs. Preserve dirty fork work before synchronizing:

```bash
git pull --ff-only origin remnant
git submodule update --init --recursive --checkout
export REMNANT_INTEGRATION=v0.5.18  # or v0.5.22
bash scripts/local/container.sh rebuild
```

`scripts/local/env.sh` selects `Dockerfile.v0.5.18` or `Dockerfile.v0.5.22`
using `REMNANT_INTEGRATION` (default v0.5.18). It also defines the matching
`IMAGE` tag, which may be overridden. Rebuild after recipe or fork source changes;
successful rebuilds replace the selected container and stop its servers.
Host script changes need only a pull. To start an existing image:

```bash
bash scripts/local/container.sh up
```

Local container, serving and benchmark entry points reject dirty or pin-mismatched
forks (including nested submodules) before external work. Stop commands still
work. For a manual Docker build, run `python3 scripts/sources.py .` first. These
checks validate host source, not an already-built image; rebuild after source
changes. The direct in-image benchmark client relies on its launcher's preflight.

The `typing_extensions` overlay installs offline from the small Git-tracked
wheel in `third_party/wheels/`, with its upstream SHA-256 enforced. This build
step needs no PyPI or mirror access; a normal Git pull supplies the wheel.
The base image must still be available locally or through its registry.

## Start, check and stop a v0.5.18 server

Choose available GPUs and distinct ports. These examples use GPUs 4–7;
for GPUs 0–3 use `GPUS=0,1,2,3`, `PORT=30212`, `MASTER_PORT=29638`.
Acquire a GPUQ allocation before serving; the queued example below handles it.

```bash
export GPUS=4,5,6,7 PORT=30213 MASTER_PORT=29639
export MODE=direct                    # native | direct

bash scripts/local/serve.sh "$MODE"
curl -fsS --max-time 10 "http://127.0.0.1:$PORT/health"
tail -n 80 "logs/serve_${MODE}.log"

# Stop later:
bash scripts/local/serve.sh "$MODE" stop
```

Startup waits for model loading and graph creation. Starting another mode on
this port replaces the server owned by these scripts. Server logs are overwritten
on the next launch of that mode; save them with the replay results first.

## Store/decode ablation

`MODE=direct` selects Packed decode; optional `STORE_IMPLEMENTATION=triton|kernel`
selects the DeepSeek V4 producer independently. Unset it to retain the default.
The override is ignored for Native. With updated host Python source selected:

```bash
STORE_IMPLEMENTATION=kernel bash scripts/local/serve.sh direct
# Original store with Direct Packed decode:
STORE_IMPLEMENTATION=triton bash scripts/local/serve.sh direct
```

Use distinct replay tags for mixed modes. `server-info.json` records the explicit
store override; scheduler startup logs record the resolved store and decode modes.

## Random-text serving benchmark

Like `bench-lswb.sh`, `bench-serving.sh` is a client for an **already-running**
server. Start and stop the server separately. The client never changes its
cache mode, launches a server, or stops one after failure.

```bash
bash scripts/local/serve.sh native
bash scripts/local/bench-serving.sh native-128k "$PORT" 131072 2048 28
bash scripts/local/serve.sh native stop

bash scripts/local/serve.sh direct
bash scripts/local/bench-serving.sh packed-128k "$PORT" 131072 2048 28
bash scripts/local/serve.sh direct stop
```

Arguments are `<tag> [port] [input_tokens] [output_tokens] [concurrency|auto]`.
Defaults are the configured port, 32768 input tokens, 2048 output tokens and C8.
The tag labels artifacts; the actual mode and survivor counts come from saved
`server-info.json`. Use the same C for a fair comparison. Replace C with `auto`
to derive it from that server's allocator pool divided by input + output
length; this is a capacity measurement, not an SLO limit. The old `fair`/`max`
orchestration forms are removed.

One warm-up wave of C requests precedes 3C measured requests, using exact
random lengths, `SEED` (default 42), and a cache flush before each wave.
Both waves must complete with the requested output lengths and no errors.
The 3C requests are one measurement, not three independent runs. Decode graph
coverage, context length and request limits are checked before client execution.

The `random` workload samples ShareGPT text, so SGLang may download its backing
dataset even though prompt lengths are synthetic. On restricted-network hosts,
prepare the real ShareGPT JSON before reserving GPUs and pass its local path:

```bash
export BENCH_DATASET_PATH="$PWD/results/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
bash scripts/local/bench-serving.sh native-smoke "$PORT" 32768 256 2
```

In Docker mode this is an absolute **host** path under `HOST_REPO`; the client
maps it into the existing container mount. The script checks the JSON and records
its SHA-256 in `config.json`, and both waves receive `--dataset-path`. Pass
`BENCH_DATASET_PATH` explicitly through GPUQ `--env` when submitting jobs. Keep
the file outside Git and identical across modes. Without this option, SGLang's
default Hugging Face download/cache behavior is preserved.

The VDI default (`BENCH_EXECUTION=docker`) runs the official SGLang client in
the existing container. Inside a prepared environment, including Modal, use:

```bash
BENCH_EXECUTION=direct bash scripts/local/bench-serving.sh native-128k 30211 131072 2048 28
```

`BENCH_TIMEOUT_S` bounds each client wave (default 3600 s). The caller owns the
server/allocation deadline and cleanup. Use a dedicated idle server; parallel
clients against the same port would invalidate the comparison.
Results use unique directories under `$RESULTS_HOST/serving/<tag>/`, including
the resolved configuration, script/client source hashes and both wave records.
Docker image identity is recorded **at collection time**, not asserted as boot
identity; preserve the server boot's image/source record separately.

Modal's `benchmark_serving` wrapper owns its server boot, readiness, total job
budget and process-group cleanup, then calls this same client. The separate
capacity and image scripts remain retired.

## LSWB replay without profiling

### Repository-owned replay client

`bench-lswb.sh` now defaults to the two local production files:
`business_replay/runner.py` (dataset/manifest loading, fixed active-session
scheduler, audit and reports) and `business_replay/adapters/openai_sse.py`
(OpenAI SSE requests, streaming timing, usage and cache details). Both paths
are under `scripts/local/`. No external code checkout or package initializers
are required. Tests, fixtures and corpus are not copied. The host needs
Python 3.10+ and `requests`, but no model/tokenizer packages. Local integration author:
Winston Cai; this is not a copied-code authorship claim.

Keep the large raw file at `data/longswebench.jsonl` on the GPU server; it need
not be downloaded locally. Prepare it once on CPU, then reuse the resulting
records and manifest for all modes. This creates an additional on-disk copy of
the records without modifying the raw file or running a server:

```bash
python3 scripts/local/convert_lswb.py --format replay \
  --input data/longswebench.jsonl --output-dir data/lswb-replay
# After starting the desired server separately:
bash scripts/local/bench-lswb.sh "${MODE}-unprofiled-c24" "$PORT" 24 1200
```

`eval-env.sh` resolves absolute local runner/adapter defaults independently of
`REPLAY_DIR`; explicit nonempty `REPLAY_RUNNER` and `REPLAY_ADAPTER` overrides
still work. Data defaults are repo-root `data/lswb-replay/records/` and
`data/lswb-replay/manifest.json`; a clone does not supply them. Preparation
preserves original record bytes, IDs, sessions, timestamps, messages and tools;
the existing runner validates records and sorts them by its existing rules.
It refuses overwrites and publishes only after validation. New filenames and
record serialization can change workload hashes relative to older manifests;
reuse one prepared collection across new comparisons rather than claiming
historical hash identity. Optional `REPLAY_DIR` retains legacy data defaults
at `datasets/h20-dsv4pro/longcodebench_openai` and
`cache/official-longswebench/longswebench-openai-v1.json` beneath that root;
it need not contain code or be the original directory. Explicit data overrides
take precedence. Relative overrides retain their meaning relative to
`REPLAY_DIR` when set, otherwise the caller's working directory. A relative
`REPLAY_DIR` is anchored to the caller's working directory. The launcher no
longer changes directory, and missing/unreadable paths fail with the variable
and path to fix. The runner still validates manifest content.
Raw `data/longswebench.jsonl` must pass through `--format replay` first;
the bench-serving conversion below is a different format. The reader is unchanged.

This remains a client of an **already-running server**: no weight loading or
server lifecycle changes. C24 means **up to 24 active sessions**, each sending
requests strictly serially and retaining its slot until exhausted. The time
window stops new dispatch and drains in-flight work, so wall time can exceed
1,200 seconds. Preflight, cache flush, flags and artifact collection are unchanged.

**Original import provenance:** initially copied byte-for-byte from
`/home/jovyan/wenyuhong/benchmarks/harnesses/business_replay/` (historical source
only, not a runtime dependency). Checkout HEAD was
`d2b0db9bb8d11c248e6be8054c25ce2f573fc94d`; both production files had uncommitted
modifications, so the hashes identify the actual working-tree snapshot, not a
pristine export of that revision. Original docstrings/notices are retained.
No explicit source license/author was found; no license or authorship is invented.
The unchanged `source_identity()` records this repository and local file hashes
when run.

```text
76ca1e4c25452e1fd163c957a4b262169fd1bba0d8bc3d9ccd3f45b232068bc4  runner.py
363d6adffde63bfe54c483d629cca780d43689ec101a778f25fc110060f00b13  adapters/openai_sse.py
```

**Historical import validation:** static file/path review, byte/hash comparisons,
`bash -n` on the two modified shell files and `git diff --check` only. No copied
Python execution/imports, `--help`, compilation, unittest, smoke, network,
server or GPU checks were performed. Executable configuration checks were also
skipped. Runtime correctness and artifact production remain unverified. Per the
initial minimal-file scope, no tests or fixtures were included. The hashes above
identify that original import; subsequent queue-timing changes have new source
hashes recorded automatically in run manifests.

### Optional request-slot FIFO replay

**Question:** with the same participating conversation population, does Packed
reduce repeated prefill and increase successful requests/s under a queue-inclusive
first-output SLO? Native may tune outstanding concurrency without reducing that
population. This is a new, closed-loop workload protocol, not a production arrival
trace or a live-agent quality test. No throughput advantage is assumed.

Use the existing runner and adapter with `--scheduler request-slot-fifo` and
`--session-population P`. `--max-concurrency C` now limits outstanding requests;
require `P >= C > 0` and at least P selected sessions. Sessions enter in recorded
first-turn order. Each completion returns its session's next recorded turn to
the FIFO tail; exhausted sessions are replaced from the remaining cohort. One
request per session may be outstanding. Actual dispatch order depends on response
completion order, so equality of the global dispatch sequence is not promised.

The initial version requires `--arrival-mode immediate`, a positive fixed window,
and no warmup. Immediate readiness after each response means zero tool think time.
Timestamp pacing and independent offered-rate/backlog experiments are deferred.
Pending sessions outside the participating population have not yet arrived and
are not included in its SLO. Messages, tools, output caps, EOS and SSE parsing
retain their existing definitions; generated answers do not alter later prompts.

**Measurement:** the new protocol is `business-request-slot-replay-v1`. HTTP
`ttft_ms` and `latency_ms` retain their historical meanings. New `ready_ttft_ms`
and `ready_latency_ms` include FIFO waiting, worker dispatch, file reading,
payload preparation and HTTP time, starting at admission or preceding response
observation. The SLO uses ready-to-first-output **< 10,000 ms**, including invalid
responses as violations. Ready requests unresolved at cutoff are right-censored:
the summary reports conservative pass/fail bounds, or `inconclusive`; it does not
silently drop them. `lswb-row.sh` uses this SLO status for the new protocol.

Requests/s and token throughput count successful responses completed inside the
fixed window divided by that window. `counts.successful_in_window` is the
throughput numerator; `counts.successful`, `failed`, `attempted` and `success_rate`
cover every dispatched request, including drain. Cache aggregates and token totals
cover successful window completions. Per-request records also preserve drain
responses. No new requests or sessions are admitted after cutoff. A CPU process
pool initializes all workers and imports adapters before the measurement clock;
workers are terminated and joined before runner exit. `--drain-timeout` defaults
to 120 seconds and bounds collection of dispatched requests. Timeouts are failures,
not excluded samples. Server lifecycle remains owned by the existing launcher.

With an **already-running server inside your GPUQ allocation**, for a first
P24/C20 screen at the server's configured memory fraction:

```bash
REPLAY_SCHEDULER=request-slot-fifo REPLAY_SESSION_POPULATION=24 \
  bash scripts/local/bench-lswb.sh kernel-mf082-p24-c20 "$PORT" 20 1200
```

Optional launcher overrides: `REPLAY_DRAIN_TIMEOUT=120` and
`REPLAY_TTFT_SLO_MS=10000`. Policy settings are validated on CPU before server
health/cache operations. Changing the SLO must be explicit in comparisons.
Population is validated against the selected dataset by the runner. Keep the
population, cohort, memory budget and readiness policy equal across modes. Start
with Native and Packed Kernel at P24/C20, then consider P20/P32 controls and
independent C tuning. Repeat promising cells to n=3; stop expansion if retention
does not improve or queue-inclusive latency exceeds the SLO. Preserve negative
results alongside existing fixed-session replay evidence.

**CPU checks:**

```bash
python3 -m unittest discover -s scripts/local/business_replay -p 'test_*.py' -v
python3 -m unittest scripts.modal.tests.LocalScriptTests scripts.modal.tests.ServingClientTests
bash -n scripts/local/bench-lswb.sh scripts/local/lswb-row.sh
```

Tests use deterministic FIFO cases and controlled fake CPU senders, including the
real CLI/spawn/termination path. They cover ordering, population/concurrency,
failure cleanup, fixed-window/drain accounting, queue timing, SLO censoring and
the existing default policy. They do not establish H100 performance, real SSE
integration, production traffic realism, or cache benefits. GPU qualification is
a separate gate. The changed implementation lives in `runner.py`, optional policy
module `request_slots.py`, and the adapter's opt-in timing metadata; tests live
beside the owning client rather than adding another benchmark harness.

**Risk/rollback:** FIFO rotation changes locality and can increase latency for
both modes. The new SLO includes client waiting and is distinct from historical
HTTP-only SLO results. Keep result tags/protocols separate. To disable the candidate,
unset `REPLAY_SCHEDULER`, `REPLAY_SESSION_POPULATION`, `REPLAY_DRAIN_TIMEOUT` and
`REPLAY_TTFT_SLO_MS`; the default remains `business-user-replay-v2`. No SGLang,
FlashMLA, allocator, model or image changes are involved.

### One-time conversion for SGLang bench-serving

Question: how does Native versus Packed throughput change when the same recorded
LongSWE-derived requests use request-level concurrency instead of the replay's
fixed active sessions? Convert the frozen cohort once, then reuse identical
messages, tools, ordering and recorded output caps for all three modes at C24.
Respect EOS and use temperature zero. This is a serving comparison, not a task
quality evaluation or the 1,200-second replay.

`convert_lswb.py` only owns the one-time CPU conversion. It hashes the
original raw JSONL and writes `requests.jsonl` plus a provenance `manifest.json`
under ignored `data/`. It preserves full structured messages and tools, rejects
malformed rows and duplicate IDs, and refuses to overwrite an existing
collection. Historical responses, usage and request/session identity
are excluded from API payloads. Identity, hashes and recorded lengths remain in
the provenance file. The original archive is unchanged.

```bash
python3 scripts/local/convert_lswb.py \
  --input "$PWD/data/longswebench.jsonl" \
  --output-dir "$PWD/data/lswb-bench-serving"
```

Rows use SGLang's `openai` loader: `messages`, optional `tools`, `max_tokens`,
`temperature`, `ignore_eos`, streaming usage and cache-reporting options. An
additional `prompt_len` metadata field supplies recorded `usage.prompt_tokens`
estimates to the fork's loader because V4's tokenizer has no Hugging Face chat
template. Missing/zero prompt counts use an explicit zero estimate, with their
count recorded in the manifest. Output caps use `usage.completion_tokens`; an
absent/zero value defaults to 256, matching the replay adapter. Every fallback is
recorded. Request IDs and session IDs come from `id` and `token_name`.
This metadata is stripped by the loader before sending the original chat to the
server. Prompt-token throughput and client cache-hit fractions are consequently
estimates; prefer requests/s and reported completion-token throughput.

The loader compatibility fix and tool-call-only TTFT/streaming-usage fixes live
in the SGLang benchmark client. They are independent of the converter and do not
change model serving. Before using the setup on another host, publish the fork
commit, update its parent pin and synchronize the checkout. An older image's
benchmark client does not support the recorded length metadata; select the
updated mounted fork explicitly. The existing `bench-serving.sh` remains the
random-text client and is not used for this experiment.

Before reserving GPUs, exercise the actual loader in the serving image on CPU:

```bash
export SGLANG_ROOT_CT="/mnt/host_root$PWD/third_party/sglang-v0.5.18"
export SGLANG_PY="$SGLANG_ROOT_CT/python"
. scripts/local/env.sh
docker exec -i -e CUDA_VISIBLE_DEVICES= \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e "PYTHONPATH=/opt/sglang-runtime-fixes:$SGLANG_PY:$REPO_CT" \
  "$CONTAINER" python3 - "$REPO_CT/data/lswb-bench-serving" "$MODEL_CT" <<'PY_LOADER'
import hashlib, json, sys
from pathlib import Path
from sglang.benchmark.datasets.openai_dataset import sample_openai_requests
from sglang.benchmark.utils import get_tokenizer
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
path = root / "requests.jsonl"
assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["dataset_sha256"]
rows = sample_openai_requests(str(path), manifest["requests"], get_tokenizer(sys.argv[2]))
assert len(rows) == manifest["requests"]
for row, record in zip(rows, manifest["records"]):
    assert row.output_len == record["max_tokens"]
    assert row.prompt_len == (record["recorded_prompt_tokens"] or 0)
    assert "prompt_len" not in row.extra_request_body
print(f"CPU loader PASS: {len(rows)} requests; no weights loaded")
PY_LOADER
```

Invoke SGLang's CLI directly against an already-running, dedicated server:

```bash
mkdir -p "$PWD/results/serving"
RUN_ROOT=$(mktemp -d "$PWD/results/serving/lswb-c24-XXXXXX")
LSWB_REQUESTS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["requests"])' \
  "$PWD/data/lswb-bench-serving/manifest.json")
curl -fsS --max-time 30 "http://127.0.0.1:$PORT/server_info" > "$RUN_ROOT/server-info.json"
docker exec -i -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e "PYTHONPATH=/opt/sglang-runtime-fixes:$SGLANG_PY:$REPO_CT" \
  "$CONTAINER" timeout --signal=TERM --kill-after=5s 10800s \
  python3 -m sglang.benchmark.serving \
  --backend sglang-oai-chat --host 127.0.0.1 --port "$PORT" \
  --model "$MODEL_CT" --served-model-name "$MODEL_NAME" --tokenizer "$MODEL_CT" \
  --dataset-name openai --dataset-path "$REPO_CT/data/lswb-bench-serving/requests.jsonl" \
  --num-prompts "$LSWB_REQUESTS" --max-concurrency 24 --request-rate inf \
  --warmup-requests 0 --flush-cache --disable-ignore-eos --cache-report \
  --output-file "$(to_ct "$RUN_ROOT/measured.jsonl")" --output-details --seed 42 \
  > "$RUN_ROOT/client.log" 2>&1
```

First smoke all three modes with
`--num-prompts 16 --max-concurrency 2` in separately labeled result folders.
Check mode/counts, decode graph coverage, request limits and context lengths
against the running server. Stop on loader, source or configuration failures;
do not drop requests, flatten history or change output policy to pass. Require
at least 99% successful requests in a full comparison; retain all failures and
inspect reported usage, output caps and TTFT before interpreting performance.
The CLI's exit code alone does not validate a result. CPU checks cannot establish
GPU correctness or agent quality.

For GPUQ, reserve four GPUs per mode, use its assigned IDs, and use distinct
ports and boot/result directories. Two TP4 modes may run concurrently on eight
GPUs. The job caller owns server startup and cleanup on every exit; neither the
converter nor the CLI stops a server. Reuse the one converted collection for
all subsequent comparisons. Do not rerun conversion between modes.

Against the running server, run for 1,200 seconds at concurrency 24 or 28:

```bash
bash scripts/local/bench-lswb.sh "${MODE}-unprofiled-c24" "$PORT" 24 1200
bash scripts/local/bench-lswb.sh "${MODE}-unprofiled-c28" "$PORT" 28 1200
```

Each replay checks decode graph coverage, waits for idle and flushes the prefix
cache. Results go to `results/lswb-replay/<tag>/<timestamp>/`. Replay completion
leaves the server running.

## Request-level TTFT diagnostic: Triton and Kernel C24

Use the updated Python fork on the host mount; the launcher probes the
`first_output_ts` field before replacing a server. These Python-only changes
do not require rebuilding native extensions. Transfer the reviewed local
changes to the VDI before using this command. Keep pulls outside the GPUQ job.

One job reserves GPUs 4–7 for two sequential, unprofiled 1,200-second runs.
Both use seed 20260919, the same replay manifest, and the existing cache flush.
GPUQ waits for the specified GPUs; choose another block/port if needed.
For shared service-account execution, the examples scope Git trust to the parent,
both forks and nested CUTLASS for the source preflight. No global Git setting or
wildcard trust is added.

```bash
cd /home/jovyan/winstonxcai/flash-optimizations
mkdir -p logs
gpuq run --user winstonxcai --project flash-optimizations \
  --gpus 4 --gpu-ids 4,5,6,7 --cwd "$PWD" \
  --env GPUS=4,5,6,7 --env PORT=30213 --env MASTER_PORT=29639 \
  --env SERVER_SEED=20260919 \
  --env REPLAY_DATASET="$PWD/data/lswb-replay/records" \
  --env REPLAY_MANIFEST="$PWD/data/lswb-replay/manifest.json" \
  --output "$PWD/logs/ttft-diagnostic-$(date +%Y%m%d_%H%M%S)" \
  --workload-key remnant-ttft-c24 --expected-duration 50m \
  --timeout 5400 --detach -- bash -lc '
set -euo pipefail
export GIT_CONFIG_COUNT=4
export GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
export GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="$PWD/third_party/sglang-v0.5.18"
export GIT_CONFIG_KEY_2=safe.directory GIT_CONFIG_VALUE_2="$PWD/third_party/flashmla-v0.5.18"
export GIT_CONFIG_KEY_3=safe.directory GIT_CONFIG_VALUE_3="$PWD/third_party/flashmla-v0.5.18/csrc/cutlass"
export SGLANG_ROOT_CT="/mnt/host_root$PWD/third_party/sglang-v0.5.18"
export SGLANG_PY="$SGLANG_ROOT_CT/python"
export LOG_HOST="$PWD/logs/ttft-c24-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_HOST"
docker exec -e "PYTHONPATH=$SGLANG_PY" "${CONTAINER:-remnant}" \
  python3 "$SGLANG_ROOT_CT/test/registered/unit/observability/test_req_time_stats.py"
mode=
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [ -n "$mode" ]; then
    bash scripts/local/serve.sh "$mode" stop || rc=1
  fi
  exit "$rc"
}
trap cleanup EXIT
trap "exit 130" INT
trap "exit 143" TERM
for mode in native direct; do
  export REQUEST_METRICS_DIR="$LOG_HOST/request-metrics-$mode"
  bash scripts/local/serve.sh "$mode"
  bash scripts/local/bench-lswb.sh "$mode-timing-c24" "$PORT" 24 1200
  bash scripts/local/serve.sh "$mode" stop
  mode=
done
'
```

Each replay saves `request-timings.jsonl`, raw `request-metrics/*.log`,
`request-timing-validation.json`, `collection-config.json`, `replay-window.json`,
and the replay slice of `server.log`. Partial exports survive interruption.
Collection waits up to 30 seconds for asynchronous writes and fails on bad
timestamps, duplicate IDs, exporter errors, or insufficient record counts.
Count coverage is a lower bound; it does not verify the client/server ID join.
Keep the client's raw request records to match OpenAI response IDs when available.

For first-output attribution, set `FRONTEND_DIAGNOSTICS=1` together with a fresh
`REQUEST_METRICS_DIR` before `serve.sh`. The opt-in Python hooks export scheduler
send-start, detokenizer receive/forward-start, and API receive/handler boundaries;
the adapter records the existing SSE request ID for exact joins. No scheduler or
kernel policy changes. The scoped CPU preflight and two-mode GPUQ diagnostic are
documented in the [experiment record](../../benchmarks/lswb-replay/frontend-event-loop-20261022/README.md#next-diagnostic-locate-first-output-residence-time).

For the scoped DSV4 text-chat input-preparation candidate, set
`DSV4_ASYNC_PREPARATION=1` before `serve.sh`; leave it unset or set it to `0`
for the unchanged synchronous control. The launcher validates the value and
executes a CPU check against the actual selected SGLang Python source before
stopping an existing server. It exports `SGLANG_DSV4_ASYNC_PREPARATION` into the
container. Select the updated mounted Python fork with `SGLANG_PY`; this Python
change does not require rebuilding kernels or the existing compatible image.

```bash
DSV4_ASYNC_PREPARATION=1 bash scripts/local/serve.sh direct
```

The candidate defaults to one owned CPU preparation worker. Set
`DSV4_PREPARATION_WORKERS=1|2|4` at startup to bound both executor size and
admitted conversions; counts above one remain diagnostic candidates.
`FRONTEND_DIAGNOSTICS=1` additionally exports preparation queued/start/finish/
resume timestamps through the existing request exporter. Preparation waiting remains included in
TTFT; cancellation cannot dispatch a completed result later or release the
worker slot early. Server shutdown drains the worker. Pretokenized requests and
other model paths keep their current execution. Use the same switch for Native
and Packed comparisons. Full-model qualification and shared-tokenizer behavior
with other API endpoints remain experimental; this does not alter cache formats,
kernels, request payloads or replay scheduling. A startup log confirms when the
worker is enabled. See the same experiment record for the qualification gate.

With metrics enabled, the existing exporter supplies `queue_time`,
`forward_entry_time`, `prefill_finished_time`, `request_received_ts`,
`request_finished_ts`, and token/cache counts. `first_output_ts` records the
tokenizer's first output batch, before client SSE delivery. In analysis:

- Initial scheduler wait: `queue_time` (seconds).
- Prefill elapsed: `prefill_finished_time - forward_entry_time`, including
  waits between chunks; this is not pure GPU execution time.
- Post-prefill delay: `first_output_ts - prefill_finished_time`.
- Server first-output latency: `first_output_ts - request_received_ts`.

Client p90 TTFT remains the ≤10-second SLO. Compare components for the same
slow requests; component p90s cannot be added. Same server seed does not fix
closed-loop arrival times or output/request sets. No automatic retries are used.

## Nsight Systems runs

Use the exports above. Capture is inactive during loading and graph creation.
Each replay captures seconds 300–360 and 900–960 of its 1,200-second window.
Run this block in Bash:

```bash
set -e
export NSYS_GRAPH_TRACE=graph          # lower-overhead whole-graph controls
for MODE in native direct; do
  bash scripts/local/serve.sh "$MODE" profile
  CONCURRENCIES=24
  [ "$MODE" = native ] || CONCURRENCIES="24 28"
  for C in $CONCURRENCIES; do
    TAG="${MODE}-graph-nsys-c${C}"
    bash scripts/local/bench-lswb.sh "$TAG" "$PORT" "$C" 1200 300:360,900:960
    RUN=$(find "results/lswb-replay/$TAG" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
    cp "logs/serve_${MODE}.log" "$RUN/server.log"
  done
done
```

Reports are separate `.nsys-rep` files under `logs/nsys-<mode>-*/`;
`nsys-windows.jsonl` records capture acknowledgements in each replay directory.
The final Direct server stays running. Use `serve.sh direct stop` when finished.

## Short graph-node captures at C24

`serve.sh <mode> profile` now defaults to `NSYS_GRAPH_TRACE=node` and enables
scheduler/operation NVTX before SGLang imports. Startup probes PyTorch's built-in
`torch.cuda.nvtx` and the updated hooks before replacing a server. No external
package, package mirror or Docker change is needed. Node mode exposes graph kernels;
`NSYS_GRAPH_TRACE=graph` retains lower-overhead controls.

`scheduler.batch` records step/rank, mode, actual request counts, prefill tokens
and CPU context statistics. Nested `decode.graph_replay` records the resolved
raw and padded batch sizes. Use range nesting and CUDA API correlation to join
them; CPU range duration is not GPU-step duration. Missing metadata is marked
null/unavailable, with no GPU scalar reads or added synchronization. Normal
non-profile serving remains unchanged.

Synchronize parent scripts and fork edits to the GPU host first. Either rebuild
the image, or use the explicit checked-out Python-source override below, which
reuses installed dependencies and compiled extensions. The import preflight
prints the active hook path. This override is appropriate for these Python-only
hooks, not for unbuilt native extension changes.

GPUQ reserves the same four physical GPUs for three sequential legs. Choose
GPU IDs and an unused port; GPUQ waits for exclusive availability. Do not submit
against an existing overlapping lease. `--output` is a directory.

```bash
cd /home/jovyan/winstonxcai/flash-optimizations
mkdir -p logs
read -rp 'Four physical GPU IDs for GPUQ to reserve (comma-separated): ' GPUS
gpuq run --user winstonxcai --project flash-optimizations \
  --gpus 4 --gpu-ids "$GPUS" --cwd "$PWD" \
  --env GPUS="$GPUS" --env PORT=30213 --env MASTER_PORT=29639 \
  --env REPLAY_DATASET="$PWD/data/lswb-replay/records" \
  --env REPLAY_MANIFEST="$PWD/data/lswb-replay/manifest.json" \
  --output "$PWD/logs/nsys-node-c24-$(date +%Y%m%d_%H%M%S)" \
  --workload-key remnant-node-c24 \
  --expected-duration 45m --timeout 5400 --detach -- bash -lc '
set -euo pipefail
export GIT_CONFIG_COUNT=4
export GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
export GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="$PWD/third_party/sglang-v0.5.18"
export GIT_CONFIG_KEY_2=safe.directory GIT_CONFIG_VALUE_2="$PWD/third_party/flashmla-v0.5.18"
export GIT_CONFIG_KEY_3=safe.directory GIT_CONFIG_VALUE_3="$PWD/third_party/flashmla-v0.5.18/csrc/cutlass"
export NSYS_GRAPH_TRACE=node
export SGLANG_ROOT_CT="/mnt/host_root$PWD/third_party/sglang-v0.5.18"
export SGLANG_PY="$SGLANG_ROOT_CT/python"
run_id=$(date +%Y%m%d_%H%M%S)
mode=
cleanup() {
  rc=$?
  trap - EXIT
  if [ -n "$mode" ]; then
    bash scripts/local/serve.sh "$mode" stop || rc=1
  fi
  exit "$rc"
}
trap cleanup EXIT
trap "exit 143" TERM
trap "exit 130" INT
sha256sum scripts/local/{serve,run-server,bench-lswb}.sh \
  third_party/sglang-v0.5.18/python/sglang/srt/utils/nvtx_utils.py \
  third_party/sglang-v0.5.18/python/sglang/srt/managers/scheduler.py \
  third_party/sglang-v0.5.18/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py \
  > "logs/nsys-node-c24-source-$run_id.txt"
for mode in native direct; do
  bash scripts/local/serve.sh "$mode" profile
  tag="node-$mode-c24-$run_id"
  bash scripts/local/bench-lswb.sh "$tag" "$PORT" 24 420 300:315
  runs=(results/lswb-replay/"$tag"/*)
  test "${#runs[@]}" = 1
  cp "logs/serve_$mode.log" "${runs[0]}/server.log"
  bash scripts/local/serve.sh "$mode" stop
  mode=
done
'
```

Each leg flushes the prefix cache, replays for 420 seconds and requests a
15-second capture after 300 seconds. These are diagnostics, not full 1200-second
SLO comparisons. Resolved seeds/settings remain in the server artifacts; do not
claim random seeds match without checking them. Normal error/termination cleanup
stops the owned server; hard kills require operator verification.

Before interpreting timing, verify four-rank coverage, graph-node/kernel
events, both batch annotations, and diagnosed collection warnings. Node tracing
adds overhead; use unprofiled controls for serving acceptance.

## Queue an unprofiled control with GPUQ

Ensure the image is ready first. Change `MODE` and `CONCURRENCY` to select the
control. The job stops its server on exit and saves its server log. `--output`
is a directory. Git trust is scoped to the parent, both forks and nested CUTLASS.

```bash
mkdir -p logs
gpuq run --user winstonxcai --project flash-optimizations \
  --gpus 4 --gpu-ids 4,5,6,7 --cwd "$PWD" \
  --env GPUS=4,5,6,7 --env PORT=30213 --env MASTER_PORT=29639 \
  --env REPLAY_DATASET="$PWD/data/lswb-replay/records" \
  --env REPLAY_MANIFEST="$PWD/data/lswb-replay/manifest.json" \
  --env MODE=native --env CONCURRENCY=24 \
  --output "$PWD/logs/native-unprofiled-c24" \
  --workload-key remnant-native-unprofiled-c24 \
  --expected-duration 25m --timeout 7200 --detach -- bash -lc '
set -euo pipefail
export GIT_CONFIG_COUNT=4
export GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
export GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="$PWD/third_party/sglang-v0.5.18"
export GIT_CONFIG_KEY_2=safe.directory GIT_CONFIG_VALUE_2="$PWD/third_party/flashmla-v0.5.18"
export GIT_CONFIG_KEY_3=safe.directory GIT_CONFIG_VALUE_3="$PWD/third_party/flashmla-v0.5.18/csrc/cutlass"
cleanup() { bash scripts/local/serve.sh "$MODE" stop; }
trap cleanup EXIT
bash scripts/local/serve.sh "$MODE"
TAG="${MODE}-unprofiled-c${CONCURRENCY}"
bash scripts/local/bench-lswb.sh "$TAG" "$PORT" "$CONCURRENCY" 1200
RUN=$(find "results/lswb-replay/$TAG" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
cp "logs/serve_${MODE}.log" "$RUN/server.log"
'

gpuq status
gpuq jobs --all --user winstonxcai
gpuq logs JOB_ID
```

Finished jobs appear in `jobs --all`; allocations use `allocated_gpu_ids`.
If logs appear empty, inspect `stderr.log` in the job's reported `log_dir`.

## Inspect and push compact results

These commands are for the **GPU server (VDI)** checkout, which retains its
legacy `results/` folder and direct-staging workflow for now. They are not
instructions for the local curated checkout, where raw `results/` is ignored
and retained evidence belongs in `benchmarks/`. No server folder migration is required.

Set `RUN` to the exact completed run directory. The summary contains **mean**
TPOT in milliseconds and completion-token throughput in tokens/second.

```bash
RUN=results/lswb-replay/kernel-unprofiled-c24/REPLACE_WITH_TIMESTAMP
cat "$RUN/client/summary.json"
bash scripts/local/lswb-row.sh "$RUN"

# Save before restarting this mode; GPUQ and the profiling loop already do this.
cp logs/serve_kernel.log "$RUN/server.log"

git add -- "$RUN/client/summary.json" "$RUN/client/manifest.json" \
  "$RUN/client/done.json" "$RUN/client/REPORT.md" \
  "$RUN/client.log" "$RUN/cache-flush.log" "$RUN/server-info.json" \
  "$RUN/gpu-samples.csv" "$RUN/server.log"
# For a profiled run, also stage its capture-window record:
# git add -- "$RUN/nsys-windows.jsonl"
git diff --cached --stat
# Commit only these result paths; preserve unrelated staged work.
git commit --only -m "Record LSWB replay results" -- "$RUN"
git push origin remnant
```

Keep raw prompts and large profiles outside ordinary Git. Transfer traces
separately using the established artifact storage or Git LFS workflow.

## v0.5.18 internal survivor-count profiles

Packed defaults to 256 survivors and 328 logical bytes per V4 C4 row. Internal
Triton store/reconstruction tests also support 64, 128, 192, 320, 384 and 448
survivors; 512 is rejected. These are internal profiles, not serving modes.
The retained startup fields are `--dsv4-c4-cache-keep-count` and
`--dsv4-c4-cache-layer-keep-counts`. Overrides must identify C4 layers in the
loaded model; their order is independent of pipeline-stage/C4-pool indexing.
The launcher checks mounted-source support and resolves the profile before
stopping an existing server. Values are passed as separate quoted arguments.

Every count retains the largest raw magnitudes across all 512 coordinates.
It does not retain entire groups of 64. Bitmap/scales remain eight entries
per row, with separate physical planes and `count + 72` logical bytes.
The allocator sums the actual C4-layer sizes; smaller layers are not padded
back to 256 values. Native, SWA and C128 layouts remain unchanged.

Any effective non-256 count requires the internal Triton storage and
reconstruction paths, with HiCache disabled. Serving `direct` rejects such
profiles because its optimized reader supports 256 survivors. The optimized
CUDA store and HiCache retain their existing 256-only ABI. Learned scoring is
not integrated here.

CPU references/configuration and allocation accounting have local coverage.
Non-256 Triton execution, graph replay and memory safety require model-free
H100/SM90 qualification before production use. No serving throughput or task
quality gain follows from allocation size alone.

After separate resource authorization, qualify the existing model-free workflow:

```bash
modal run scripts/modal/kernels.py::validate_kernels --run-id <unique-id> --sanitizer
```

This runs the extended existing tests and sanitizer selections, including mixed
layer graph replay and every supported store/reconstruction count. It is a
validation gate; the unchanged timing matrix remains a 256-survivor comparison.


## v0.5.22 shared cache settings

Select `REMNANT_INTEGRATION=v0.5.22` and `MODEL_FAMILY=dsv4`, `dsv41`, or
`glm53`. Use `bash scripts/local/serve.sh baseline` for upstream cache settings
or `bash scripts/local/serve.sh remnant` for packed storage. The launcher
supplies `--language-model-only` for GLM.

`KV_CACHE_KEEP_COUNT=192` passes `--kv-cache-keep-count 192`. Set
`KV_CACHE_LAYER_KEEP_COUNTS='{"2":128,"6":448}'` for a checkpoint where layers
2 and 6 own compressed cache. These options require Remnant and accept 64..448
in steps of 64. Omission keeps 256 of 512 coordinates. V4.1 reader layers
inherit their owner's count. HiCache requires baseline.

## LongSWEbench on Modal

For an authorized replay against a pinned model, run
`python -m scripts.modal.serve longswe_replay --model dsv41 --cache-format baseline`.
The command prepares the staged corpus on the `lswb-replay` volume and records
both concurrency points under one server boot. Use `--help` for the replay
duration and matching a previous run’s concurrency.

For the original four-H200 V4.1 qualification protocol, select `REMNANT_INTEGRATION=v0.5.22 REMNANT_MODEL_FAMILY=dsv41` for the
V4.1 checkpoint. After staging the replay corpus on the `lswb-replay` volume,
use `scripts/modal/serving_qualification.py::prepare_lswb` to prepare it and
`scripts/modal/serving_qualification.py::benchmark_lswb --mode baseline` or `--mode remnant` to
run an arm. The replay uses TP4/EP4 and checks the server's resolved
`kv_cache_format`. Historical replay records retain their original labels.

## Native long-context training capture

This experiment asks whether we can collect replayable latent states for 500
shared OpenHands prompts at least 85% as fast as matched capture-off inference,
starting with V4 Flash on four H100s. GLM uses the same input histories and its
own replies. The first decisions are whether selected-only GPU transfer is
numerically valid and whether the resulting measured throughput and archive
size support a 100,000-prompt run. Keep the capture and native baseline on the
same checkpoint, sampler, scheduler and starting cache state. A failed replay
or throughput gate stops scaling until the corresponding diagnostic is resolved.

The full corpus and the generated selection index are external artifacts. The
index keeps only source identities, row numbers, turn boundaries and proxy
lengths. This preparation step needs `pyarrow` and `tiktoken`:

```bash
python -m training.data.capture_cohort index /path/to/trajectories.parquet /path/to/top100k.jsonl
python -m training.data.capture_cohort select /path/to/top100k.jsonl /path/to/cohort.json
```

### Native GPU pilot

Use a prepared upstream SGLang v0.5.22 CUDA environment on the allocated host.
The launcher imports Python from the capture fork and uses the stock extensions
installed in that environment. It verifies the checked-out source pins and the
model config and checkpoint receipts before serving. The source changes live in
the SGLang capture fork. For the independent V4 CPU oracle, use the existing
ported benchmark reference at SGLang `e8d248a2037ce566e6f9e2dbd1cd45f5885de784`,
`python/sglang/benchmark/remnant/calibrate.py`. Use its package checkout so the
existing numerical reference can resolve its sibling modules.

Set absolute paths on the host. `CAPTURE_ROOT` is a durable volume with room
for the archive and temporary rank snapshots. Keep the model checkpoint and
Parquet file available to both server and client. `CUDA_VISIBLE_DEVICES` selects
the four devices already allocated to this host.

```bash
bash scripts/local/capture-latent.sh native-pilot audit dsv4 \
  "$CHECKPOINT" "$PARQUET" "$COHORT" "$CAPTURE_ROOT" "$V4_REFERENCE"
bash scripts/local/capture-latent.sh native-pilot performance dsv4 \
  "$CHECKPOINT" "$PARQUET" "$COHORT" "$CAPTURE_ROOT" "$V4_REFERENCE"
CAPTURE_AUDIT_SUMMARY="$AUDIT_BOOT/audit.json" \
CAPTURE_PERFORMANCE_ROOT="$PERFORMANCE_BOOT" \
bash scripts/local/capture-latent.sh native-pilot full dsv4 \
  "$CHECKPOINT" "$PARQUET" "$COHORT" "$CAPTURE_ROOT" "$V4_REFERENCE"
```

The audit records all four ranks’ shared data and compares them before replay
at 192 and 256 features. The performance phase loads once and runs 32 prompts
each with zero, one, and up to four saved decode positions. The matched control
uses the same scheduler and eager mode. For a separate ordinary Native
comparison, start `capture-latent.sh native-server --ordinary` and use the
`run_capture` module with the 32-prompt performance stage and zero positions.
Use full collection after the audit and throughput gate pass. A completed
prompt is one atomic archive transaction and can be resumed using the same
archive root and a fresh boot. The observer requires independent request
ownership. The current launch disables radix reuse for captured requests.

The archive keeps sliding-window records and the selected raw rows, frequencies
and native attention outputs. Identical row bytes in the same trajectory
resolve to the same stored record. The reader validates checksums and restores
duplicate rows and query order. Use the `capture_replay` adapter to load one
V4 layer from the archive for training. GLM uses BF16 pre-normalization rows,
FP8-rounded absorbed queries in the attention reference, and the actual index
selections. Its launcher also requires sufficient HBM after allowance for the
shadow and serving state.

Record the ordinary and matched throughput, per-run startup, decode position
coverage, durable and transient bytes, and failures. Before assigning a
100K rollout estimate, validate native prefix reuse against independent replay
and measure the incremental transfer and inference costs. Until then the
comparison command reports the observed independent-replay rate.

### Modal capture on the v0.5.22 capture branch

Use the verified `remnant-capture/v0.5.22` worktree and the Python interpreter
that has the Modal CLI installed. Start in the `caiw` workspace with V4 Flash on
4×H100. GLM uses 4×H200 and needs its own pinned checkpoint cache. Confirm
workspace compute spend and active apps before launching any billable stage.

```bash
export MODAL_PROFILE=caiw
modal billing summary
modal app list
# A pinned local Nebius Parquet and frozen cohort with population metadata.
python -m scripts.modal.capture prepare --model dsv4 \
  --parquet "$PARQUET" --cohort "$COHORT"
python -m scripts.modal.capture audit --model dsv4 --run-id "$AUDIT_ID"
python -m scripts.modal.capture performance --model dsv4 \
  --run-id "$PERFORMANCE_ID" --audit-id "$AUDIT_ID" --timeout-minutes "$PERF_MINUTES"
python -m scripts.modal.capture full --model dsv4 --run-id "$PAIR_ID" \
  --audit-id "$AUDIT_ID" --performance-id "$PERFORMANCE_ID" --timeout-minutes "$FULL_MINUTES"
```

The default cohort SHA-256 is the frozen 500-prompt cohort with the top-100K
population metadata. Pass the hash printed by `prepare` as `--cohort-sha256`
on subsequent commands if using the equivalent original cohort file. Use
`--download-parquet` in place of `--parquet "$PARQUET"` to fetch and verify the
same pinned public dataset on the CPU worker. Checkpoints
and inputs are mounted read-only. `prepare` verifies all model files and the
image before a GPU task can run. The capture image is built from stock SGLang
v0.5.22 CUDA 13.0 with the pinned capture Python fork and a separate V4 replay
reference. Image staging exports only committed Git objects. The builder uses
no custom CUDA compilation.

The V4 audit has one 30-minute allocation with zero runner retries. Budget
about $10.17 for the full GPU worker window at list rates, plus image build,
CPU validation and storage. Audit qualification runs in a CPU worker after the GPU
phase completes. The 32-prompt run starts ordinary Native and the matched
diagnostic in sequence. The one-position variant must reach at least 85% of
both controls before full capture. Independent and trajectory runs use their
respective projections. The full run projects GPU-days only from an
uninterrupted 500-prompt measurement.
Resumed runs report the last attempt's rate and number of fresh prompts.


### Budget-capped four-H200 Native pilot

The pilot uses 40 frozen trajectories and up to 500 natural replies. It keeps
the Native radix cache enabled and records one position across all 21 C4 layers.
The page shadow follows the full allocator's releases. This path requires the
non-compacting 256-token V4 allocator and a dedicated capture server. Missing
raw rows, failed replay, or request retraction invalidate the capture attempt.

Build the pilot cohort on CPU with the frozen top-100K index and offline V4
token audit. An all-rank audit runs on the first five selected prompts in the
same boot. After the audit, only the owning rank retains raw rows for its
layers. Each completed prompt is committed as a verified archive record,
including a separate zero-decode status for natural replies without a sample.

```bash
python -m training.data.capture_cohort native-pilot "$INDEX" "$COHORT" \
  --token-audit "$V4_TOKEN_AUDIT"

MODAL_PROFILE="$PILOT_PROFILE" python -m scripts.modal.capture native-pilot \
  --profile "$PILOT_PROFILE" --compute-baseline-usd "$PRE_PILOT_COMPUTE" \
  --parquet "$PARQUET" --cohort "$COHORT" --run-id "$RUN_ID" \
  --cached-image-id "$AUTHORIZED_IMAGE_ID"
```

Set the same workspace in the environment and CLI argument for the whole run.
The image must already be accessible to that workspace. The launcher
mounts the pinned observer sources on it and checks the CPU image, inputs, and
checkpoint before requesting GPUs. It reads live rates and caps one worker at
75 minutes including startup and drain, shortened if necessary for a $30
additional compute budget. For a manually authorized retry, reuse the original
workspace compute baseline and pass any unposted spend floor in
`--spent-floor-usd`. When moving to another workspace, use its original
compute baseline and pass the earlier workspaces' metered pilot total in
`--prior-workspaces-usd`. The GPU app is detached so a client connection loss leaves the worker's own
deadline in force. Each allocation uses zero application retries. The final three
minutes are reserved for closing admission and draining outstanding requests.
The result volume stores archive receipts and the per-prompt ledger. For a
hard interruption, start from the committed receipts and count outstanding
ledger entries without receipts as interrupted.

#### V4 concurrency screen

The screen tests where usable one-position capture throughput peaks before
raising the collection concurrency. It reuses one eager TP4 boot per device
at MF0.82 and flushes the cache between points. Each point replays the same
64 distinct training trajectories, selected across the length range. Audit,
performance, and full default to H100/C2. The two-prompt audit uses a C2
all-rank boot even when qualifying an identity with a higher capture ceiling.
The regular screen separately verifies the requested active load.

```bash
python -m scripts.modal.capture screen --model dsv4 --gpu h100 \
  --run-id "$H100_SCREEN_ID" --timeout-minutes "$SCREEN_MINUTES"
python -m scripts.modal.capture screen --model dsv4 --gpu h200 \
  --run-id "$H200_SCREEN_ID" --timeout-minutes "$SCREEN_MINUTES"
```

Default ladders are C4/C8 and C8/C16/C24/C32, respectively. Use `--ladder`
to set an increasing comma-separated list. A point must complete and publish
all captures, reach its requested active load on every rank, and retain at
least 2 GiB of sampled free device memory per rank without retraction.
Stop the ladder at the first failed point and keep its measurements. The
per-rank records contain model-forward tokens and CUDA elapsed time by phase,
allocator peaks, sampled free memory, and peak raw-buffer bytes. Request
throughput includes durable publication and excludes boot time.

#### V4 trajectory reuse and hardware comparison

Run `prefix-check` on four H100s at C2 before comparing the hardware. It uses
one frozen training trajectory and two forced continuation tokens per turn
to observe a common decode position. Fixed requests order C4 selections by
logical row before attention, preserving membership and duplicates. An
independent cold first-turn repeat checks numerical repeatability before
the warm and eviction trials. The natural-reply trial uses the regular
attention order, reservoir, and archive path. The
probe uses the idle flush boundary to explicitly evict Native pages first and
assert that their raw pages are released before resetting the cache.

```bash
python -m scripts.modal.capture prefix-check --run-id "$PREFIX_ID" \
  --timeout-minutes 30
python -m scripts.modal.capture interaction --gpu "$GPU" --concurrency "$SCREEN_CEILING" \
  --common-concurrency "$COMMON_C" --screen-id "$SCREEN_ID" --prefix-check-id "$PREFIX_ID" \
  --run-id "$INTERACTION_ID" --timeout-minutes "$INTERACTION_MINUTES"
```

For the V4 prefill-boundary diagnostic, use the same trajectory with a cold
second-turn replay and a warm seed containing exactly 81,920 tokens. This
keeps only the shared prefix through the cold chunk boundary. The comparison
requires identical second-turn input IDs and fixed continuation tokens, an
81,920-token device hit, and one 7,025-token final prefill batch in each arm.
It writes per-layer query, cache-row and Native output differences to
`boundary-comparison.json`.

```bash
python -m scripts.modal.capture prefix-check --run-id "$BOUNDARY_ID" \
  --match-prefill-boundary 81920 --timeout-minutes 16
```

Run interaction once per hardware type using its own screen and the same
prefix check. Use C8 if both screens pass there. For a C4 comparison, first
measure H200 C4 with `screen --ladder 4`. The 128-prompt interaction workload
uses 32 four-turn training trajectories. Paired warm and cold trials at the
common load share an image, server ceiling and raw tensor layout. A cold
turn receives a unique cache namespace. A warm trajectory shares a namespace
between its turns. A faster screened load gets a separate boot with a matching
server ceiling. If it fails with intact measurements, the worker tests
smaller previously screened loads within its deadline.

Use the selected concurrency from each interaction record for the
two-prompt audit and the ordinary/matched performance gate. Then compare
the two interaction `qualified.json` files with the corresponding passing
performance records and effective allocation rates. Choose one hardware
configuration for the 500 prompts.

```bash
python -m scripts.modal.capture audit --gpu "$GPU" --concurrency "$FINALIST_C" \
  --prefix-reuse trajectory --interaction-id "$INTERACTION_ID" --run-id "$AUDIT_ID"
python -m scripts.modal.capture performance --gpu "$GPU" --concurrency "$FINALIST_C" \
  --prefix-reuse trajectory --interaction-id "$INTERACTION_ID" --run-id "$PERFORMANCE_ID" \
  --audit-id "$AUDIT_ID" --timeout-minutes "$PERF_MINUTES"

# The four paths are locally downloaded qualified.json files.
python -m scripts.modal.capture compare-hardware \
  --h100 "$H100_INTERACTION" --h200 "$H200_INTERACTION" \
  --h100-performance "$H100_PERFORMANCE" --h200-performance "$H200_PERFORMANCE" \
  --h100-usd-per-hour "$H100_RATE" --h200-usd-per-hour "$H200_RATE"

python -m scripts.modal.capture full --gpu "$GPU" --concurrency "$FINALIST_C" \
  --prefix-reuse trajectory --interaction-id "$INTERACTION_ID" --run-id "$PAIR_ID" \
  --audit-id "$AUDIT_ID" --performance-id "$PERFORMANCE_ID" --timeout-minutes "$FULL_MINUTES"
```

The comparison weights 7,919 first turns and 92,081 later turns using observed
end-to-end turn time and measured client occupancy. It reports projections,
with one model startup, at the supplied compute rates. Longer histories,
restarts, fewer prefix hits, or different decode lengths can change the
100K cost. Each stage uses a bounded allocation with zero retries.

The output root is `remnant-capture-results/<model>/<stage>/<run-id>`. Use the
same full-stage run ID for both model families. Restore an interrupted full
stage with the same command and `--resume`. The worker restores the latest
checksummed DB snapshot for every trajectory and skips completed receipts.
The selected manifest lists the archive path for each selected prompt.
To load an archived row with `training.data.capture_archive.Archive`, pass the
downloaded file as `snapshot=` and the receipt's trajectory as the second
argument. The V4 layer iterator also accepts the selected manifest directly.
Pass the downloaded run directory as its root, preserving the archive paths. For a paired replacement, list the same frozen
`--replace-trajectory 'MAIN=RESERVE'` assignments in each model's resumed
command. A replacement must match the split and number of turns, and prior
assignments must be carried forward. A model's completion record includes
whether the matching cohort is complete on its peer.

A forced container stop can leave its run key in the
`remnant-capture-run-locks` Modal Dict. Look up the key
`<model>/<stage>/<run-id>` with `modal dict get`. Check that its recorded
function call has terminated and its allocation deadline has elapsed before
removing that individual key using `modal.Dict.from_name(...).pop(key)` and
resuming. Leave other keys intact. Each attempt records the exact model,
source bundle, image and prior qualification runs.
