# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import builtins
import math
import os
import time
from typing import Optional

import triton.runtime as runtime
from triton import knobs
from triton.knobs import cache
from ._autotune_report import log_stage


class ProfilerResultMismatchError(RuntimeError):

    def __init__(self, target_kernel_name: str, expected_rows: int, actual_rows: int):
        self.target_kernel_name = target_kernel_name
        self.expected_rows = expected_rows
        self.actual_rows = actual_rows
        super().__init__(
            "Profiler rows filtered by target kernel name do not match the expected count. "
            f"target_kernel_name={target_kernel_name!r}, expected_rows={expected_rows}, actual_rows={actual_rows}")


def _npu_bench_options(warmup=5, active=30, clear_l2_cache=False):
    reliable = knobs.ascend.use_reliable_bench
    defaults = (
        ("ACTIVE", active),
        ("STABILITY_RUNS", 4 if reliable else 1),
        ("STABILITY_TOLERANCE", 0.015 if reliable else 0.01),
        ("LOWER_QUANTILE", 0.25 if reliable else 0.0),
        ("UPPER_QUANTILE", 0.75 if reliable else 1.0),
        ("MEASURE_BUDGET_MS", 3.0 if reliable else 0.0),
        ("MAX_RETRIES", 5 if reliable else 0),
        ("CACHE_MODE", "cold" if clear_l2_cache else "hot"),
    )
    values = tuple(type(default)(os.getenv("TRITON_NPU_BENCH_" + name, default)) for name, default in defaults)
    active, confirmations, tolerance, lower, upper, budget, batches, mode = values
    if not (active > 0 and confirmations > 0 and batches >= 0 and math.isfinite(tolerance) and tolerance >= 0
            and math.isfinite(budget) and budget >= 0 and 0 <= lower < upper <= 1 and mode in ("hot", "cold")):
        raise ValueError("Invalid TRITON_NPU_BENCH settings")
    if reliable or any("TRITON_NPU_BENCH_" + name in os.environ for name, _ in defaults):
        warmup = max(1, math.ceil(active / 10))
    return (warmup, *values)


def do_bench_npu_profiler(
        funcs,
        warmup=5,
        active=30,
        clear_l2_cache=False,
        prof_dir=None,
        keep_res=False,
        target_kernel_name: Optional[str] = None,
        _raise_on_mismatch: bool = False,
        quantiles=(0, 1),
):
    import torch
    import torch_npu
    if not isinstance(funcs, list):
        funcs = [funcs]

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )

    if keep_res and prof_dir is not None:
        torch_path = prof_dir
    else:
        # Cleanup must never remove the caller's directory or an earlier run.
        base_path = prof_dir or cache.get_triton_dir("profile_results")
        torch_path = os.path.join(base_path, f"prof_{time.time_ns()}_{os.getpid()}")

    if clear_l2_cache:
        buffer = runtime.driver.active.get_empty_cache_for_benchmark()
        buffer = buffer.float()  # to avoid type cast
        buffer.sum()
        torch.npu.synchronize()  # shake out of any npu error

    total = warmup + active
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(torch_path),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
            with_modules=False,
            experimental_config=experimental_config,
    ) as prof:
        for fn in funcs:
            for _ in builtins.range(total):
                if clear_l2_cache:
                    buffer.sum()  # use buffer read to clear l2 cache
                    torch.npu.synchronize()
                fn()
                torch.npu.synchronize()
    if clear_l2_cache:
        del buffer

    try:
        return _collect_prof_result(
            torch_path,
            funcs,
            warmup,
            active,
            target_kernel_name=target_kernel_name,
            clear_l2_cache=clear_l2_cache,
            _raise_on_mismatch=_raise_on_mismatch,
            quantiles=quantiles,
        )
    finally:
        _rm_dic(keep_res, torch_path)


def _rm_dic(keep_res, torch_path):
    if keep_res:
        return
    import shutil

    if os.path.exists(torch_path):
        shutil.rmtree(torch_path)


def _read_npu_profile(base_dir):
    from pathlib import Path
    import pandas as pd

    direct = Path(base_dir) / "kernel_details.csv"
    files = [direct] if direct.is_file() else (list(Path(base_dir).rglob("kernel_details.csv"))[:1]
                                               or sorted(Path(base_dir).rglob("op_summary*.csv")))
    if not files:
        return None
    columns = {
        "Op Name": "Name", "OP Type": "Type", "Task Start Time(us)": "Start Time(us)", "Task Duration(us)":
        "Duration(us)", "Task Type": "Accelerator Core"
    }
    frames = [pd.read_csv(path).rename(columns=columns, copy=False) for path in files]
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True).sort_values(
        "Start Time(us)", kind="stable")


def _collect_prof_result(
        base_dir: str,
        funcs,
        num_warmup: int,
        num_active: int,
        target_kernel_name: Optional[str] = None,
        clear_l2_cache: bool = False,
        _raise_on_mismatch: bool = False,
        quantiles=(0, 1),
):
    """
    Collect kernel performance from task_time*.csv or kernel_details.csv, returned in millisecond.
    Uses task_time*.csv by default. If target_kernel_name is provided, scans for kernel_details.csv as a fallback for accuracy.
    The first `num_warmup` rows of each function are warmup data and will be ignored, the next `num_active` rows will be averaged.

    :param base_dir: the profiler path
    :type base_dir: str
    :param funcs: a list of Callable being profiled
    :type funcs: List[Callable]
    :param num_warmup: warmup count in task_time*.csv or kernel_details.csv of each fn
    :type num_warmup: int
    :param num_active: active count in task_time*.csv or kernel_details.csv of each fn
    :type num_active: int
    :param target_kernel_name: target triton kernel name reported by profiler
    :type target_kernel_name: Optional[str]
    """

    import numpy as np
    import pandas as pd
    from pathlib import Path
    files = sorted(Path(base_dir).rglob("task_time*.csv")) if target_kernel_name is None else []
    use_task_time = bool(files)
    num_funcs = len(funcs)

    def _error(msg: str):
        print(f"[Error] {msg}")
        if num_funcs == 1:
            return float("inf")
        return [float("inf")] * num_funcs

    if use_task_time:
        frames = []
        for path in files:
            frame = pd.read_csv(path, keep_default_na=False)
            placeholder = frame["kernel_name"].astype(str).str.strip() == "N/A"
            if not frame.empty and placeholder.iloc[0]:
                frame = frame.iloc[1:]
            if not frame.empty and placeholder.iloc[-1]:
                frame = frame.iloc[:-1]
            frames.append(frame)
        df = pd.concat(frames, ignore_index=True)
    else:
        df = _read_npu_profile(base_dir)
        if df is None:
            return _error(f"No profiling data found under {base_dir}")

    if df.empty:
        return _error("No profiling data on the device side.")

    if use_task_time:
        col_time = "task_time(us)"
        filter_cond = (not clear_l2_cache) | ~df["kernel_name"].str.contains(r"^ReduceSum", case=False, na=False)
    else:
        col_time = "Duration(us)"
        filter_cond = (not clear_l2_cache) | ~df["Type"].str.contains(r"^ReduceSum$", case=False, na=False)
    # filter out l2 cache clearing operation
    filter_df = df[filter_cond]
    if target_kernel_name is not None:
        filter_df = filter_df[filter_df["Name"] == target_kernel_name]

    expected_rows = num_funcs * (num_warmup + num_active)
    actual_rows = len(filter_df)

    mul, remainder = divmod(actual_rows, expected_rows)
    if not mul or remainder or (mul > 1 and not all(fn is funcs[0] for fn in funcs)):
        if target_kernel_name is not None and _raise_on_mismatch:
            raise ProfilerResultMismatchError(target_kernel_name, expected_rows, actual_rows)
        return _error(f"Expected {expected_rows} kernel launches, got {actual_rows} profiler rows.")
    samples = filter_df[col_time].to_numpy(dtype=float).reshape(num_funcs, num_warmup + num_active, mul)[:, num_warmup:]
    valid = np.isfinite(samples).all(axis=(1, 2)) & (samples > 0).all(axis=(1, 2))
    samples = samples.sum(axis=2) / 1e3
    if num_active >= 10 and quantiles != (0, 1):
        start, end = (int(num_active * quantile) for quantile in quantiles)
        samples = np.sort(samples, axis=1)[:, start:max(start + 1, end)]
    time_cost = np.where(valid, samples.mean(axis=1), np.inf).tolist()

    if num_funcs == 1:
        return time_cost[0]
    else:
        return time_cost


try:
    from mspti import KernelMonitor
except ImportError:
    KernelMonitor = None

try:
    from triton.backends.ascend.utils import is_cann_version_at_least
    CANN_VERSION_AVAILABLE = True
except ImportError:
    CANN_VERSION_AVAILABLE = False
    print("[WARNING] triton.backends.ascend.utils not found. CANN version check skipped.")


# If the CANN version is earlier than 9.1.0, it needs to set libmspti.so in LD_PRELOAD to use mspti.
def do_bench_npu_mspti(
        funcs,
        warmup=5,
        active=30,
        clear_l2_cache=False,
        target_kernel_name: Optional[str] = None,
        quantiles=(0, 1),
        trace_dir=None,
):
    import torch
    import mspti
    if not isinstance(funcs, list):
        funcs = [funcs]

    if clear_l2_cache:
        buffer = runtime.driver.active.get_empty_cache_for_benchmark()
        buffer = buffer.float()  # to avoid type cast
        buffer.sum()
        torch.npu.synchronize()  # shake out of any npu error
    else:
        buffer = None

    total = warmup + active
    records = []
    trace = [] if trace_dir is not None else None
    seen_records = False

    def capture(data):
        nonlocal seen_records
        seen_records = True
        name = data.name
        is_eviction = buffer is not None and "reducesum" in name.lower()
        if trace is not None:
            trace.append((data.start, data.end - data.start, name, data.type, is_eviction))
        if is_eviction or (target_kernel_name is not None and target_kernel_name not in name):
            return
        records.append((data.start, data.end - data.start))

    monitor = KernelMonitor()
    torch.npu.synchronize()
    result = monitor.start(capture)
    if result is not None and result != mspti.MsptiResult.MSPTI_SUCCESS:
        raise RuntimeError(f"msPTI start failed: {result}")
    try:
        for fn in funcs:
            for _ in builtins.range(total):
                if buffer is not None:
                    buffer.sum()
                    torch.npu.synchronize()
                fn()
                torch.npu.synchronize()
    finally:
        result = monitor.stop()
        if result is not None and result != mspti.MsptiResult.MSPTI_SUCCESS:
            raise RuntimeError(f"msPTI stop failed: {result}")

    expected_rows = len(funcs) * total
    if not expected_rows or not seen_records or any(start <= 0 or duration <= 0 for start, duration in records):
        raise RuntimeError("msPTI returned missing or invalid kernel timestamps; check LD_PRELOAD and CANN support")

    if trace is not None:
        import csv

        trace.sort(key=lambda row: row[0])
        os.makedirs(trace_dir, exist_ok=True)
        with open(os.path.join(trace_dir, "kernel_details.csv"), "w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(("Name", "Type", "Start Time(us)", "Duration(us)", "Accelerator Core"))
            writer.writerows((name, "ReduceSum" if is_eviction else kind, start / 1e3, duration / 1e3, kind)
                             for start, duration, name, kind, is_eviction in trace)

    actual_rows = len(records)
    mul, remainder = divmod(actual_rows, expected_rows)
    if not mul or remainder or (mul > 1 and not all(fn is funcs[0] for fn in funcs)):
        if target_kernel_name is not None:
            raise ProfilerResultMismatchError(target_kernel_name, expected_rows, actual_rows)
        raise RuntimeError(f"msPTI recorded {actual_rows} kernel events for {expected_rows} launches")

    records.sort(key=lambda row: row[0])
    durations = [duration for _, duration in records]
    warmup *= mul
    total *= mul
    scores = []
    for offset in builtins.range(0, actual_rows, total):
        samples = durations[offset + warmup:offset + total]
        if mul > 1:
            samples = [sum(samples[index:index + mul]) for index in builtins.range(0, len(samples), mul)]
        if active >= 10 and quantiles != (0, 1):
            start, end = (int(active * quantile) for quantile in quantiles)
            samples = sorted(samples)[start:max(start + 1, end)]
        scores.append(sum(samples) / len(samples) / 1e6)

    return scores[0] if len(funcs) == 1 else scores


def _check_mspti_env():
    if CANN_VERSION_AVAILABLE:
        if not is_cann_version_at_least(9, 1, 0):
            if 'libmspti.so' not in os.getenv('LD_PRELOAD', ''):
                print("[WARNING] libmspti.so not set in LD_PRELOAD, please set libmspti.so in LD_PRELOAD to use mspti.")


def _retry_active(active, budget, scores, pending, batches, confirmations, active_limit, level):
    if active_limit is not None:
        reason = "CV limit applies"
    elif confirmations == 1:
        reason = "confirmation disabled"
    elif not pending:
        reason = "all minima confirmed in batch 1"
    elif batches <= 1:
        reason = "batch limit reached"
    else:
        best = min(scores)
        if 0 < best < math.inf:
            adjusted = max(active, math.ceil(budget / best))
            log_stage(level, "Retry budget", f"{budget:g} ms, best={best * 1000:g} us, active={active} -> {adjusted}")
            return adjusted
        reason = "invalid minimum score"
    log_stage(level, "Retry budget", f"{budget:g} ms skipped: {reason}")
    return active


def _profile_npu_batch(funcs, warmup, active, clear_l2_cache, directory, keep_res, target, quantiles, mode, autotune):
    if mode != "torch_npu":
        try:
            scores = do_bench_npu_mspti(funcs, warmup, active, clear_l2_cache, target, quantiles,
                                        directory if keep_res else None)
            values = scores if isinstance(scores, list) else [scores]
            if mode == "mspti" or all(math.isfinite(value) and value > 0 for value in values):
                return scores
        except Exception as exc:
            if mode == "mspti":
                raise
            log_stage(os.getenv("TRITON_NPU_BENCH_LOG_LEVEL", "off"), "msPTI fallback", str(exc))
    return do_bench_npu_profiler(funcs, warmup, active, clear_l2_cache, directory, keep_res, target, autotune,
                                 quantiles)


def do_bench_npu(
    funcs,
    warmup=5,
    active=30,
    clear_l2_cache=False,
    prof_dir=None,
    keep_res=False,
    target_kernel_name: Optional[str] = None,
    _active_limit=None,
    _stats=None,
):
    """
    Benchmark the runtime of the provided function on NPU.
    this function utilizes NPU profiling tools (mspti or torch_npu.profiler) to capture pure Device-side kernel execution time.
    By default, it returns the mean runtime in milliseconds of the provided function(s) based on `active` iterations.
    TRITON_NPU_BENCH_RELIABLE=1 enables minimum confirmation with TRITON_BENCH_METHOD=npu.
    Explicit test-branch settings override the preset. The retry budget can increase active once,
    before batch 2, only for pending candidates without CV limits.
    TRITON_NPU_BENCH_PROFILER_MODE selects mspti, torch_npu or the native auto fallback.

    :param funcs: Function (or list of functions) to benchmark. If a list is provided, returns a list of mean runtimes.
    :type funcs: Callable or List[Callable]
    :param warmup: Warmup iterations. Runs the function before actual timing to stabilize performance.
        Reliable mode uses ceil(active / 10) instead.
    :type warmup: int
    :param active: Active iterations to record for timing. The final result is the average over these iterations. Defaults to 30.
    :type active: int
    :param clear_l2_cache: Whether to clear the L2 cache before each function execution. Defaults to False.
    :type clear_l2_cache: bool, optional
    :param prof_dir: Directory to save profiler results. If None, defaults to a temporary directory under triton cache. In auto mode this selects torch_npu.profiler.
    :type prof_dir: str, optional
    :param keep_res: Whether to keep the raw profiler result files (e.g., CSVs) after parsing. Defaults to False. In auto mode this selects torch_npu.profiler.
    :type keep_res: bool, optional
    :param target_kernel_name: Specific NPU kernel name to filter and benchmark. If None, benchmarks the entire function. If specified, returns the execution time of only that kernel. Defaults to None.
        Both profilers support filtering. In auto mode, a target outside NPU autotuning selects torch_npu.profiler.
    :type target_kernel_name: str, optional
    """
    import torch
    use_autotune = isinstance(funcs, list) and knobs.ascend.bench_method.lower() == "npu"
    if not isinstance(funcs, list):
        funcs = [funcs]
    if not funcs:
        raise ValueError("Expected at least one benchmark function")
    if _active_limit is not None and knobs.ascend.use_reliable_bench:
        active = min(active, 30)
    warmup, active, confirmations, tolerance, lower, upper, budget, batches, cache_mode = _npu_bench_options(
        warmup, active, clear_l2_cache)
    clear_l2_cache = cache_mode == "cold"
    if _active_limit is not None and active > _active_limit:
        active = _active_limit
        warmup = max(1, math.ceil(active / 10))

    mode = os.getenv("TRITON_NPU_BENCH_PROFILER_MODE", "auto").strip().lower()
    if mode not in ("auto", "mspti", "torch_npu"):
        raise ValueError("Invalid TRITON_NPU_BENCH_PROFILER_MODE")
    if mode == "auto" and (KernelMonitor is None or prof_dir is not None or keep_res or
                           (target_kernel_name is not None and not use_autotune)):
        mode = "torch_npu"
    if mode != "torch_npu":
        if KernelMonitor is None:
            raise RuntimeError("TRITON_NPU_BENCH_PROFILER_MODE=mspti requires the mspti package")
        _check_mspti_env()
    level = os.getenv("TRITON_NPU_BENCH_LOG_LEVEL", "off")

    for fn in funcs:
        fn()
        torch.npu.synchronize()

    base_dir = prof_dir
    if base_dir is None and (batches > 1 or keep_res):
        base_dir = os.path.join(cache.get_triton_dir("profile_results"), f"prof_{time.time_ns()}_{os.getpid()}")
    histories = [[] for _ in funcs]
    pending = list(builtins.range(len(funcs)))
    if _stats is not None:
        _stats.extend({"samples": 0} for _ in funcs)
    for batch in builtins.range(max(1, batches)):
        selected = [funcs[index] for index in pending] * confirmations
        quantiles = (lower, upper) if active >= 10 else (0, 1)
        batch_dir = os.path.join(base_dir, f"batch_{batch}") if batches > 1 else base_dir
        log_stage(
            level, "Profiler measurement",
            f"Batch {batch + 1}: {len(pending)} candidates, {confirmations} series each; "
            f"warmup={warmup}, active={active}, export={mode}")
        started = time.perf_counter()
        results = _profile_npu_batch(selected, warmup, active, clear_l2_cache, batch_dir, keep_res, target_kernel_name,
                                     quantiles, mode, use_autotune)
        log_stage(level, "Profiler complete", f"Batch {batch + 1}: {time.perf_counter() - started:.3f} s")
        if len(selected) == 1:
            results = [results]
        for position, index in enumerate(pending):
            histories[index] = sorted(histories[index] + results[position::len(pending)])[:confirmations]
            if _stats is not None:
                _stats[index].update(warmup=warmup, active=active, cache_mode=cache_mode, quantiles=quantiles)
                _stats[index]["samples"] += active * confirmations
        pending = [
            index for index in pending
            if confirmations > 1 and (len(histories[index]) < confirmations or not math.isfinite(histories[index][-1])
                                      or histories[index][0] <= 0 or histories[index][-1] > histories[index][0] *
                                      (1 + tolerance))
        ]
        if batch == 0 and budget:
            adjusted = _retry_active(active, budget, results, pending, batches, confirmations, _active_limit, level)
            if adjusted != active:
                active = adjusted
                warmup = max(1, math.ceil(active / 10))
                for index in pending:
                    histories[index].clear()
        if not pending:
            break
    if batches > 1 and prof_dir is None:
        _rm_dic(keep_res, base_dir)
    if pending:
        print(f"NPU benchmark: minimum not confirmed for configurations {[index + 1 for index in pending]}")
    scores = [history[0] for history in histories]
    return scores[0] if len(funcs) == 1 else scores


def benchmark_npu(kernel, grid=None, *args, **kwargs):
    """Reuse autotune measurements, or benchmark a fixed launch through do_bench_npu."""
    from ._autotune_comparison import _perf_measured

    launch = kernel if grid is None else lambda: kernel[grid](*args, **kwargs)
    fn = kernel
    while grid is not None and hasattr(fn, "fn"):
        if isinstance(fn, runtime.Autotuner):
            return launch()
        fn = fn.fn
    token = _perf_measured.set(False)
    try:
        result = launch()
        measured = _perf_measured.get()
    finally:
        _perf_measured.reset(token)
    if measured:
        _perf_measured.set(True)
    else:
        compiled = (result[0] if isinstance(result, tuple) else result) if grid is not None else None
        target = getattr(compiled, "packed_metadata", {}).get("kernel_name")
        do_bench_npu(launch, target_kernel_name=target)
    return result
