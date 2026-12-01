# Numerical and runtime contracts; validation and measurement

- v0.5.22 uses `--kv-cache-format baseline|remnant` on all three models.
  Baseline preserves upstream SM90 dispatch, including the V4.1 584-byte
  FP8/BF16 cache. The v0.5.18 pair keeps its Native/Packed interface.
- Remnant accepts `--kv-cache-keep-count` and `--kv-cache-layer-keep-counts`.
  Counts default to 256 and range from 64 to 448 in steps of 64. V4.1 shared
  reader layers inherit their owner's count. FlashMLA owns DeepSeek selection,
  store and packed attention. GLM uses TileLang and FP8 E4M3 and requires
  text-only operation for vision-capable checkpoints. Remnant rejects HiCache.
- Logical bytes per row are `count + 72` for V4, `count / 2 + 96` for V4.1
  and `count + 64` for GLM. Check page padding and owner sharing separately.
- Match each model's producer dtype and arithmetic. DeepSeek V4's raw compressor
  output and norm weights are FP32; GLM preserves its BF16 producer contract.
  Selection uses raw magnitudes, followed by
  masking, RMSNorm, the prescribed BF16 rounding, and FP8 packing. Historical
  BF16-input store screens are not evidence of exact FP32 production parity.
- Keep raw logical positions distinct from physical cache locations. Preserve
  partial lengths, invalid/padded entries, duplicate selections, RoPE, and the
  sink. Verify page geometry from source/configuration rather than old fixtures.
- Kernel development currently targets H100/SM90. Do not build or run SM100
  tests unless the user explicitly expands the scope. Keep stock baseline code
  and unrelated SGLang sparse-attention kernels intact.

Reuse existing fixtures, references, and runners instead of creating replacement
validity or benchmark harnesses. Select checks proportional to the requested
change; preserve independent references and established tolerances.

The entry points below describe the default v0.5.18 pair. The v0.5.22 pair uses
the corresponding versioned checkout and its adapted upstream interfaces; see
`third_party/README.md`. Its unchanged fork sources have passed core model-free
numerical, allocation and sanitizer qualification. HiCache GPU, full-model and
serving validation remain pending. Reorganized parent packaging has not been rebuilt.

| Purpose | Existing entry point |
|---|---|
| FlashMLA Direct output/LSE, edge cases, and graph replay | `third_party/flashmla-v0.5.18/tests/test_flash_mla_remnant_decoding.py`; shared `tests/lib.py` and `tests/ref.py` |
| SGLang integration | `third_party/sglang-v0.5.18/test/registered/attention/unittests/dsv4/test_remnant_*.py` |
| Low-level pack/unpack | `third_party/sglang-v0.5.18/python/sglang/test/kernels/deepseek_v4/test_remnant_*_kernel.py` |
| Startup cache-format validation | `third_party/sglang-v0.5.18/test/registered/unit/test_dsv4_c4_cache_format.py` |
| Native/Adapter/Direct decode timing | `third_party/sglang-v0.5.18/benchmark/remnant/microbench.py` and its README |
| Cached builds, validation, timing and kernel profiles | `scripts/modal/kernels.py` |

- In the v0.5.18 benchmarks, Direct reads Packed records inside FlashMLA. Adapter reconstructs Native
  cache records before stock FlashMLA. Report their complete measured paths
  accurately, including combine/reconstruction where required by the protocol.
- Use the approved experiment's explicit matrix and acceptance rules;
  supplemental shapes do not replace required coverage. Do not turn a
  pruning-quality study into a kernel-speed gate.
- Check numerical validity before interpreting timing. Apply relevant graph,
  stream, and sanitizer coverage for CUDA changes. Missing instrumentation or
  an unexplained sanitizer failure does not count as passing validation.
- Respect the experiment's baseline policy. Reuse saved Native/Adapter results
  when requested; refresh controls only when the approved protocol or a
  separately identified harness correction requires it. Historical ratios are
  not paired measurements. Describe p95 of graph timing samples as such.
- Keep profiling separate from acceptance timing. Reuse prior profiles and
  collect new ones to answer a specific unresolved question. Check SASS,
  registers/spills, and actual instrumentation before attributing a speedup.
- For Nsight Systems (`nsys`), read
  `/Applications/NVIDIA Nsight Systems.app/Contents/skills/nsight-systems/SKILL.md`
  before use on this Mac. On other hosts, use the installed skill's location;
  report if unavailable rather than assuming this macOS path exists there.
- Microbenchmarks and frozen attention replay do not establish serving
  TPOT/TTFT, SLO capacity, or closed-loop agent task quality.
