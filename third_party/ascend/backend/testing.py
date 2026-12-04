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
import multiprocessing
import os
from datetime import datetime, timezone
from typing import Optional

import triton.runtime as runtime


class ProfilerResultMismatchError(RuntimeError):
    def __init__(self, target_kernel_name: str, expected_rows: int, actual_rows: int):
        self.target_kernel_name = target_kernel_name
        self.expected_rows = expected_rows
        self.actual_rows = actual_rows
        super().__init__(
            "Profiler rows filtered by target kernel name do not match the expected count. "
            f"target_kernel_name={target_kernel_name!r}, expected_rows={expected_rows}, actual_rows={actual_rows}"
        )


def _npu_bench_options(warmup=5, active=30, clear_l2_cache=False):
    values = tuple(
        type(default)(os.getenv("TRITON_NPU_BENCH_" + name, default)) for name, default in (
            ("ACTIVE", active),
            ("STABILITY_RUNS", 1),
            ("STABILITY_TOLERANCE", 0.01),
            ("LOWER_QUANTILE", 0.0),
            ("UPPER_QUANTILE", 1.0),
            ("MEASURE_BUDGET_MS", 0.0),
            ("MAX_RETRIES", 0),
            ("CACHE_MODE", "cold" if clear_l2_cache else "hot"),
        ))
    active, confirmations, tolerance, lower, upper, budget, batches, mode = values
    if not (active > 0 and confirmations > 0 and batches >= 0
            and math.isfinite(tolerance) and tolerance >= 0 and math.isfinite(budget) and budget >= 0
            and 0 <= lower < upper <= 1 and mode in ("hot", "cold")):
        raise ValueError("Invalid TRITON_NPU_BENCH settings")
    return (max(1, math.ceil(active / 10)), *values)


def do_bench_npu(
    funcs,
    warmup=5,
    active=30,
    clear_l2_cache=False,
    prof_dir=None,
    keep_res=False,
    target_kernel_name: Optional[str] = None,
    _active_limit=None,
):
    """Confirm minima when TRITON_NPU_BENCH_STABILITY_RUNS > 1, within STABILITY_TOLERANCE.
    Retry budgets use the lowest series score from the first batch.
    """
    import torch
    import torch_npu

    if not isinstance(funcs, list):
        funcs = [funcs]
    warmup, active, confirmations, tolerance, lower, upper, budget, batches, mode = _npu_bench_options(
        warmup, active, clear_l2_cache)
    clear_l2_cache = mode == "cold"
    if _active_limit is not None:
        active = min(active, _active_limit)
        budget = 0

    # warmup kernel
    for fn in funcs:
        prepare = getattr(fn, "_prepare_vf_sample", None)
        if prepare is not None:
            prepare()
        fn()
        torch.npu.synchronize()

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )

    if prof_dir is not None:
        torch_path = prof_dir
    else:
        process = multiprocessing.current_process()
        pid = process.pid
        process_name = process.name
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_path = os.path.join(
            runtime.cache.get_home_dir(), ".triton", "profile_results"
        )
        torch_path = os.path.join(base_path, f"prof_{timestamp}_{process_name}-{pid}")

    buffer = None
    if clear_l2_cache:
        buffer = runtime.driver.active.get_empty_cache_for_benchmark()
        buffer = buffer.float()  # to avoid type cast
        buffer.sum()
        torch.npu.synchronize()  # shake out of any npu error

    histories = [[] for _ in funcs]
    pending = list(builtins.range(len(funcs)))
    for batch in builtins.range(max(1, batches)):
        warmup = max(1, math.ceil(active / 10))
        selected = [funcs[index] for index in pending] * confirmations
        batch_path = os.path.join(torch_path, f"batch_{batch}") if batches > 1 else torch_path
        quantiles = (lower, upper) if active >= 10 else (0, 1)
        scores = _profile_npu_batch(selected, warmup, active, buffer, batch_path, experimental_config,
                                    target_kernel_name, quantiles, keep_res)
        if scores is None:
            try:
                scores = _collect_prof_result(batch_path, selected, warmup, active, target_kernel_name, clear_l2_cache,
                                              quantiles)
            finally:
                _rm_dic(keep_res, torch_path)
        if len(selected) == 1:
            scores = [scores]
        for position, index in enumerate(pending):
            histories[index] = sorted(histories[index] + scores[position::len(pending)])[:confirmations]
        pending = [
            index for index in pending
            if confirmations > 1 and (len(histories[index]) < confirmations or not math.isfinite(histories[index][-1])
                                      or histories[index][0] <= 0 or histories[index][-1] > histories[index][0] *
                                      (1 + tolerance))
        ]
        if not pending:
            break
        if batch == 0 and batches > 1 and budget and 0 < min(scores) < math.inf:
            previous_active = active
            active = max(active, math.ceil(budget / min(scores)))
            if active != previous_active:
                for index in pending:
                    histories[index].clear()
    if clear_l2_cache:
        del buffer
    if pending:
        print(f"NPU benchmark: minimum not confirmed for configurations {[index + 1 for index in pending]}")
    time_cost = [history[0] for history in histories]
    return time_cost[0] if len(funcs) == 1 else time_cost


def _profile_npu_batch(funcs, warmup, active, buffer, torch_path, experimental_config, target_kernel_name=None,
                       quantiles=(0, 1), keep_res=False):
    import torch
    import torch_npu

    mode = os.getenv("TRITON_NPU_BENCH_PROFILER_MODE", "torch_npu").strip().lower()
    if any(getattr(fn, "_vf_require_mspti", False) for fn in funcs):
        mode = "mspti"
    if mode not in ("torch_npu", "mspti"):
        raise ValueError("Invalid TRITON_NPU_BENCH_PROFILER_MODE")
    if mode == "mspti":
        return _mspti_npu_profile(funcs, warmup, active, buffer, target_kernel_name, quantiles,
                                  torch_path if keep_res else None)

    total = warmup + active
    profile = torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(torch_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    )
    with profile as prof:
        for fn in funcs:
            prepare = getattr(fn, "_prepare_vf_sample", None)
            for _ in builtins.range(total):
                if prepare is not None:
                    prepare()
                if buffer is not None:
                    buffer.sum()  # use buffer read to clear l2 cache
                    torch.npu.synchronize()
                fn()
                torch.npu.synchronize()


def _mspti_npu_profile(funcs, warmup, active, buffer, target_kernel_name, quantiles, trace_dir=None):
    import torch
    from mspti import KernelMonitor, MsptiResult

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
    if result != MsptiResult.MSPTI_SUCCESS:
        raise RuntimeError(f"msPTI start failed: {result}")
    try:
        for fn in funcs:
            prepare = getattr(fn, "_prepare_vf_sample", None)
            for _ in builtins.range(total):
                if prepare is not None:
                    prepare()
                if buffer is not None:
                    buffer.sum()
                    torch.npu.synchronize()
                fn()
                torch.npu.synchronize()
    finally:
        result = monitor.stop()
        if result != MsptiResult.MSPTI_SUCCESS:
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
    quantiles=(0, 1),
    means=None,
):
    """
    Collect kernel performance from kernel_details.csv or CANN op_summary CSVs, returned in milliseconds.
    The first `num_warmup` rows of each function are warmup data and will be ignored, the next `num_active` rows will be averaged.

    :param base_dir: the profiler path
    :type base_dir: str
    :param funcs: a list of Callable being profiled
    :type funcs: List[Callable]
    :param num_warmup: warmup count in kernel_details.csv of each fn
    :type num_warmup: int
    :param num_active: active count in kernel_details.csv of each fn
    :type num_active: int
    :param target_kernel_name: target triton kernel name reported by profiler
    :type target_kernel_name: Optional[str]
    :param quantiles: lower and upper sorted-sample boundaries; retain at least one duration
    :param means: optional output list of ordinary means in milliseconds, before trimming
    """

    import numpy as np
    num_funcs = len(funcs)
    df = _read_npu_profile(base_dir)
    if df is None:
        if num_funcs == 1:
            return float("inf")
        else:
            return [float("inf")] * num_funcs

    # filter out l2 cache clearing operation
    filter_cond = (not clear_l2_cache) | ~df["Type"].str.contains(r"^ReduceSum$", case=False, na=False)
    filter_df = df[filter_cond]
    if target_kernel_name is not None:
        filter_df = filter_df[filter_df["Name"] == target_kernel_name]

    expected_rows = num_funcs * (num_warmup + num_active)
    actual_rows = len(filter_df)
    if target_kernel_name is not None and actual_rows != expected_rows:
        raise ProfilerResultMismatchError(target_kernel_name, expected_rows, actual_rows)

    durations = filter_df["Duration(us)"].to_numpy(dtype=float)[:expected_rows].reshape(
        num_funcs, num_warmup + num_active)
    samples = durations[:, num_warmup:] / 1e3
    valid = np.isfinite(samples).all(axis=1) & (samples > 0).all(axis=1)
    if means is not None:
        means.extend(np.where(valid, samples.mean(axis=1), np.inf).tolist())
    start, end = (int(num_active * quantile) for quantile in quantiles)
    time_cost = (samples.mean(axis=1) if quantiles == (0, 1) else np.where(
        valid,
        np.sort(samples, axis=1)[:, start:max(start + 1, end)].mean(axis=1), np.inf)).tolist()

    if num_funcs == 1:
        return time_cost[0]
    else:
        return time_cost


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
