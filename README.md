<!-- Author: Winston Cai. -->

# Remnant

Training-free sparsification and packed storage of compressed attention states
for **DeepSeek-V4-Flash-0731**, using **SGLang v0.5.18 on TP4 / 4× H100 80 GB**.
Default Packed retains 256 of 512 coordinates: **584 → 328 bytes per C4 record
(43.84% smaller)** and **1.2113× measured KV capacity**. C4 compresses four original
token positions into one record; record compression is not total GPU-memory savings.
Throughput benefits depend on workload, and task-quality equivalence is not established.

**Parallel integration:** v0.5.18 remains the default. Set
`REMNANT_INTEGRATION=v0.5.22` to select the independent v0.5.22 source pair,
`Dockerfile.v0.5.22`, image `remnant:v0.5.22` and container `remnant-v0522` in
the same local/Modal commands below. Its [core model-free qualification](https://github.com/winstonxcai/flash-optimizations/blob/83530552f0e10bc08c03e1e69a928e3ccdc14d99/benchmarks/microbench/v0522-qualification-20261023/README.md)
passed; HiCache GPU, full-model and serving validation remain pending. Historical
v0.5.18 performance results do not describe v0.5.22.

## Understand the modes

On v0.5.22, DeepSeek V4, DeepSeek V4.1 and GLM 5.3 Flash share
`--kv-cache-format baseline|remnant`. Omission selects stock upstream dispatch.
Remnant keeps 256 of 512 coordinates by default. Set `--kv-cache-keep-count`
to 64 through 448 in steps of 64. Pass a JSON object to
`--kv-cache-layer-keep-counts` to override individual zero-based cache owners.
V4.1 shared readers inherit their owner's count.

| Model | Remnant kernel | Bytes per row at 256 |
|---|---|---:|
| DeepSeek V4 | FlashMLA, FP8 C4 | 328 |
| DeepSeek V4.1 | FlashMLA, FP4 global cache | 224 |
| GLM 5.3 Flash | TileLang, FP8 MLA | 320 |

GLM vision-capable checkpoints require `--language-model-only` for Remnant.
Remnant rejects HiCache. The v0.5.18 launchers use `native` and `direct`.

## Read first

1. [Project report](docs/report.md): motivation, measured gains and limitations.
2. [Fork guide](third_party/README.md): source ownership, integration map and validation limits; [changelog](third_party/CHANGELOG.md) for commit-based milestones.
3. Follow your research track:
   - **Kernel optimization:** [maintained microbenchmark protocol](third_party/sglang-v0.5.18/benchmark/remnant/README.md) and [curated measurements](benchmarks/README.md).
   - **Attention-aware latent KV compression:** [method and findings](docs/attention-aware-latent-kv-compression.md) and [training/evaluation commands](training/README.md). Learned scoring is an offline research extension, not the serving default.

Use the maintained runners below; historical measurements retain their own source identities and limitations.

## Run your first check

Requires Python 3.11+ and Git LFS installed. From the repository root, initialize
the pinned forks and run the local CPU launcher checks. No weights, GPU or remote
image build is needed.

```bash
git lfs install --local
git submodule update --init --recursive --checkout
python3 scripts/sources.py .
python -m pip install modal
python -m unittest scripts.modal.tests scripts.modal.test_serve scripts.modal.test_serving_runtime
```

The checkout command is for a clean clone and may detach fork HEADs. Preserve any
existing fork work first. Preflights require clean forks at the exact parent pins,
including nested dependencies; they report mismatches rather than repairing them.

Training's local CPU checks may use the closest available CPU Torch version to
the shared image; see [training environments](training/README.md#environment).
GPU-server and Modal work uses the image's installed Torch.

## Run on GPUs

### Local: four H100s

Requires a Linux host with Docker/NVIDIA GPU support, Python, curl, GNU `timeout`
and a local 0731 checkpoint. On shared nodes, reserve four GPUs through GPUQ first;
select unused GPU IDs and ports. The container does not automatically start a server.

```bash
export REMNANT_INTEGRATION=v0.5.22
export MODEL_PATH=/absolute/path/to/DeepSeek-V4-Flash-0731
export GPUS=0,1,2,3 PORT=30212 MASTER_PORT=29638
export MODE=baseline                   # baseline | remnant
bash scripts/local/container.sh up      # builds the image if missing
bash scripts/local/serve.sh "$MODE"
curl -fsS --max-time 10 "http://127.0.0.1:$PORT/health"
# Optional serving smoke: 32k input, 256 output, concurrency 2.
bash scripts/local/bench-serving.sh "${MODE}-smoke" "$PORT" 32768 256 2
bash scripts/local/serve.sh "$MODE" stop  # also stop after a failed benchmark
```

The benchmark client uses the running server; it never starts or stops one.
Build settings live in `scripts/local/env.sh`: the integration selects
`Dockerfile.v0.5.18` or `Dockerfile.v0.5.22` and a matching image tag. Override
`IMAGE` only to choose another local tag, not another integration's binaries.
Random-text serving uses C warm-up requests and 3C measured requests, flushing the
prefix cache before each phase. C limits simultaneous requests, not total work;
3C requests are one run, not three independent runs. It may download ShareGPT
text; restricted-network hosts should prepare `BENCH_DATASET_PATH` first.
See [local workflows](scripts/local/README.md#random-text-serving-benchmark) for
dataset setup and [recorded-request workflows](scripts/local/README.md#lswb-replay-without-profiling)
for the distinction between request-concurrency benchmarks and fixed-active-user
LongSWE replay. GPUQ is only needed on shared GPU servers.

Latent-KV capture also uses this image, in an isolated short-lived container with
capture-specific baseline settings. The capture uses its own serving process.
See [capture setup](scripts/local/README.md#isolated-latent-kv-capture).

### Modal

Select the intended Modal profile and check its budget first: CPU builds and GPU runs are billable.
The v0.5.22 model-free benchmark prepares artifacts on CPU and uses one H100 for timing.

```bash
modal setup
REMNANT_INTEGRATION=v0.5.22 modal run scripts/modal/kernels.py::benchmark_kernels --run-id "onboarding-$(date +%Y%m%d-%H%M%S)"
```

See [kernels.py](scripts/modal/kernels.py) for `validate_kernels`, `profile_kernels`
and artifact downloads. These model-free checks do not establish serving TPOT.

For full-model work, run the parent CLI from the repository root. Help runs
locally, including when Modal is unconfigured.

```bash
python -m scripts.modal.serve --help
python -m scripts.modal.serve serve_model --help
```

Each command accepts `--model dsv4|dsv41|glm53`. The CLI defaults to `dsv4`
and v0.5.22. Use `--integration` or `REMNANT_INTEGRATION` to select a fork
pair. v0.5.18 supports DeepSeek V4. Serving and evaluation default to the
selected integration’s baseline. On v0.5.22 use `--cache-format remnant` to
select packed storage.

| Model | Checkpoint | Server allocation |
|---|---|---|
| `dsv4` | DeepSeek V4 Flash 0731 | 4 × H100, TP4 |
| `dsv41` | DeepSeek V4.1 Flash 1017 | 4 × H200, TP4/EP4 |
| `glm53` | GLM 5.3 Flash | 8 × H100, TP8/EP8, text only |

The following commands launch billable work and require a separately authorized
budget. Download a pinned checkpoint once, then reuse its model volume.

```bash
python -m scripts.modal.serve download_model --model dsv41
python -m scripts.modal.serve serve_model --model dsv41 --timeout-minutes 45 \
  --sglang-args='--context-length 131072 --max-running-requests 32'
python -m scripts.modal.serve longbenchv2 --model glm53 --cache-format baseline
python -m scripts.modal.serve longswe_replay --model dsv4 --cache-format remnant
```

`serve_model` prints an OpenAI-compatible HTTPS base URL, served model name and
temporary bearer key when SGLang is ready. The timeout includes startup. Tuning
flags append to the [shared SGLang defaults](scripts/local/run-server.sh).
The launcher owns the checkpoint, endpoint and parallel topology. DeepSeek V4.1
and GLM Remnant require a matching CPU-prepared `REMNANT_COMPILED_IMAGE`.

Both evaluations start a private server and write logs and artifacts to
`remnant-stage2a-results`. LongBench v2 uses the official `longbench2` task
and needs access to its Hugging Face dataset. LongSWE uses the prepared
`lswb-replay` volume or converts `longswebench.jsonl.gz` at its root. It derives
two concurrency levels from cache capacity. Pass `--c-low` and `--c-high` to
reuse the same levels for a paired comparison.

The random-text benchmark, pinned checkpoint inspection and functional smoke
checks remain in [serving qualification](scripts/modal/serving_qualification.py).
For example, `modal run scripts/modal/serving_qualification.py::inspect_model_cache`
checks the selected volume on a CPU worker.

## Make your first change

Read [AGENTS.md](AGENTS.md) before editing. Work in the owning repository:

- `third_party/sglang-v0.5.18/`: runtime, packing, allocation and dispatch.
- `third_party/flashmla-v0.5.18/`: Direct Packed attention kernels.
- `third_party/sglang-v0.5.22/` and `third_party/flashmla-v0.5.22/`:
  parallel integration; the suffix identifies the SGLang integration pair,
  not a FlashMLA release. Do not mix pairs or their compiled binaries.
- Parent repository: scripts, experiment records and reports.

After fork source or Dockerfile changes, run `bash scripts/local/container.sh rebuild`;
this recreates the container and stops its servers. Host script changes need no rebuild.
Run focused correctness tests before timing; CPU launcher checks do not validate CUDA.
Commit/push changed forks first, then commit/push the parent submodule pins.

For learned pruning, use [training/README.md](training/README.md) for fitting,
six-method comparisons and retention sweeps. Cache/checkpoints are not in a clone;
obtain them from Winston. The cache belongs in ignored `data/training-cache-001/`.
Current results reuse ten development issues for evaluation and checkpoint
selection; they are not a fresh held-out test or a deployed learned policy.

## Find results

Start with the [benchmark index](benchmarks/README.md):

- [LongSWE C24, three runs per mode](benchmarks/lswb-replay/c24-native-packed256-n3-20261018/README.md): repeated Native/Triton/Kernel serving comparison.
- [128k input / 8k output](benchmarks/serving/random-128k-8k-c24-capacity-n1-20261018/README.md): matched C24 and allocator-ceiling loads; one run per cell.
- [Shared-prefix C16](benchmarks/serving/shared-prefix-c16-n1-20261019/README.md): G16/G32/G40 working sets; observed cache-retention gains in a single-run synthetic screen, not replicated production gains.
- [H100 decode/store microbench](benchmarks/microbench/dsv4-flash-decode-store/README.md): operation timing and Nsight Compute reports, not serving latency.
- [Prefill-read studies](benchmarks/microbench/dsv4-flash-prefill-read/README.md) and [fused-reader experiment](benchmarks/microbench/dsv4-flash-prefill-read-fused-rope/README.md): reconstruction cost and profiling; not end-to-end serving gains.

JSON is canonical; each collection records provenance and limits. Git LFS stores
large reports; download curated artifacts with `git lfs pull --include="benchmarks/**" --exclude=""`.
Use `transfer/` to move selected results from the GPU server (VDI) to local:
copy into it on the server, push/pull through GitHub (LFS for large files), then
curate locally into `benchmarks/`. Full raw outputs stay in ignored `results/` or `raw/`.
