# Collect device-time labels from final A5 LLVM IR

Install this Triton branch, the matching late-IR `bishengir-compile` and the
training repository's `a5cost_data` module in the collection environment.
Put the compiler where the Ascend backend normally finds it. Set the environment
before importing Triton and decorating kernels.

```bash
export TRITON_BENCH_METHOD=npu
export TRITON_ASCEND_VF_DATASET=/data/a5/run.sqlite
# Optional example of standard tuner settings; use the same policy for a campaign.
export TRITON_NPU_BENCH_LOWER_QUANTILE=0.25
export TRITON_NPU_BENCH_UPPER_QUANTILE=0.75
export TRITON_NPU_BENCH_STABILITY_RUNS=3
export TRITON_NPU_BENCH_MAX_RETRIES=3
python my_benchmark.py
```

Every generated or user-provided autotuner configuration is examined before
performance pruning, including fixed `@triton.jit` launches. Additional configurations
produced by UB repair during ordinary autotuning are captured with their effective flags. For a given tile
the collector requests SimFuse ordinals starting at zero, up to 32 real entries,
then MaxParallel and All-op. Each is compiled for unroll factors 1, 2, 4 and 8.
The compiler reports the real count for that tile. A zero count drops all SimFuse
rows. Separate configurations with identical encodings keep separate identities.
The collector then performs the application's ordinary launch once, respecting
the tuner's configured reset/restore hooks. A normal autotune cache miss can
therefore still benchmark its ordinary candidates. For mutable arguments, set
the normal tuner's restore hooks as needed for those ordinary benchmarks.

For each binary the collector uses the same `do_bench_npu` profiler used by the
autotuner. Its configured cache policy, quantile trim, stability confirmations
and retries apply. There is no fallback to event or wall-clock labels. Device
time in milliseconds is converted to microseconds once. Tensor storages are
snapshotted once per launch, accounting for aliased views, and restored before
each profiling invocation and before cold-cache eviction. Custom Python hooks
that have side effects outside input tensors must provide their own restoration.

Rows carry the actual launch grid, tile and flags, mode, ordinal, factor,
toolchain identities, SHA-256 of the executed binary and exact captured input.
A failed compile or measurement has no time label. No numeric correctness gate
is applied by the collector. Completed rows are committed one at a time; a new
process may recompile candidates to verify their identities, but skips their
profiling when the same captured bytes, binary and protocol already have a
measurement. Failed or empty groups remain available for retry on later launches,
with in-process backoff up to five minutes. Checksums distinguish changed compiler outputs. The database is
bounded to 10 GB by the storage library and fails visibly if full. Binaries
and intermediate compiler caches live in a temporary directory per candidate.
Explicit debug dumps for transient candidates are suppressed. External binary
overrides must be disabled because a replacement binary has no matching captured IR.
A hard process kill can leave its last temporary directory. The ordinary Triton
cache stays separate.

For inference, unset `TRITON_ASCEND_VF_DATASET` and pass the model to the normal
compiler through `TRITON_ASCEND_VF_MODEL=/path/model` or the per-launch
`vf_late_model` option. Replacing weights at the same path invalidates compiled binaries
and autotuner tile decisions using the content SHA-256. A running compiler uses
a private verified copy for the entire sweep. Concurrent replacement during tuning
can request a retry. With neither mode selected, ordinary execution requires no
dataset or model package.

```bash
# Portable contract checks, no device required
python third_party/ascend/unittest/autotune_ut/test_late_dataset_contract.py
# Real A5 smoke: fixed JIT, two autotuner tiles, per-binary labels and mutation safety
RUN_A5_VF_COLLECTION=1 pytest -q third_party/ascend/unittest/autotune_ut/test_late_dataset_device.py
```
