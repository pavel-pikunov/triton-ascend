"""Test-branch diagnostics and repeated decisions for NPU and event benchmarks."""

import functools
import os
import time
from contextvars import ContextVar
from dataclasses import replace

from triton import knobs
from . import _autotune_report as report

_perf_measured = ContextVar("npu_perf_measured", default=False)


def initialize(tuner):
    if knobs.ascend.bench_method.lower() == "npu_legacy":
        raise ValueError("npu_legacy was removed; use TRITON_BENCH_METHOD=npu or default")
    tuner.report_best_config = report.resolve_report_best_config()
    tuner.report_timing = report.resolve_report_timing()
    tuner._autotune_timing = None
    tuner._autotune_selection = None
    tuner._autotune_runs, tuner._autotune_csv_dir = report.resolve_comparison_options()
    tuner._autotune_comparison = None


def comparison_enabled(tuner):
    if not hasattr(tuner, "_autotune_runs"):
        initialize(tuner)
    return tuner._autotune_runs > 1 or tuner._autotune_csv_dir is not None


def profile_single(tuner):
    return (os.getenv("TRITON_NPU_BENCH_SINGLE_CONFIG") == "1" and knobs.ascend.bench_method.lower() == "npu"
            and not tuner.user_defined_do_bench)


def repeat_autotune(tuner, args, kwargs):
    if tuner.user_defined_do_bench:
        raise ValueError("Autotune CSV comparison requires a built-in benchmarker with scores in milliseconds")
    comparison = report.AutotuneComparison(tuner._autotune_runs, tuner._autotune_csv_dir)
    tuner._autotune_comparison = comparison
    try:
        for index in range(comparison.runs):
            result = tuner.run(*args, _comparison_pass=True, _comparison_tune_only=index + 1 < comparison.runs,
                               **kwargs)
            if comparison.cache_hit:
                return result
            if index + 1 < comparison.runs:
                # Retain all JIT/compiler caches and choices for other input keys.
                tuner.cache.pop(comparison.key, None)
        summary = comparison.timing_summary()
        message = (f"Triton autotune comparison: {comparison.completed} runs; "
                   f"mean autotune: {summary['mean_autotune_s']:.6f} s")
        if comparison.directory is not None:
            path = comparison.write_csv(tuner.base_fn.__name__)
            message += f"; CSV: {path}"
        print(message)
        return result
    except BaseException:
        if comparison.key is not None:
            tuner.cache.pop(comparison.key, None)
        raise
    finally:
        tuner._autotune_comparison = None
        tuner._autotune_selection = None
        tuner._autotune_timing = None
        tuner.nargs = None


def candidates(tuner):
    return getattr(tuner, "_vf_candidates", getattr(tuner, "configs", ()))


def capture_selection(tuner, key, cache_miss):
    tuner._autotune_selection = None
    if tuner._autotune_comparison is not None:
        tuner._autotune_selection = tuner._autotune_comparison.prepare(candidates(tuner), key, cache_miss)
    elif cache_miss and tuner.report_best_config:
        tuner._autotune_selection = report.report_safely(lambda: report.snapshot_candidates(candidates(tuner), key))


def record_comparison(tuner, config, timings, cache_miss):
    if cache_miss and tuner._autotune_comparison is not None:
        tuner._autotune_comparison.record(tuner._autotune_selection, config, timings)


def record_scored_candidates(tuner, configs):
    if configs:
        _perf_measured.set(True)
    if tuner._autotune_selection is not None:
        report.report_safely(lambda: report.record_scored_candidates(tuner._autotune_selection, configs))


def profile_scores(reports, run_fns, costs, stats):
    for config, cost, data in zip(run_fns, costs, stats):
        # A finalist at U1 is measured in both stages. Only the last score participates in selection.
        if config in reports:
            data["samples"] += reports[config].samples
        reports[config] = report.ScoreReport(cost, False, "npu", **data)


def start_timing(tuner):
    _perf_measured.set(True)  # A cache hit is also handled by the autotuner.
    enabled = tuner.report_timing or tuner._autotune_comparison is not None
    tuner._autotune_timing = (time.perf_counter(), {}) if enabled else None


def add_timing(tuner, name, elapsed):
    if tuner._autotune_timing is not None:
        durations = tuner._autotune_timing[1]
        durations[name] = durations.get(name, 0) + elapsed


def begin_stage(tuner, title=None, message=""):
    if title is not None and knobs.ascend.bench_method.lower() == "npu":
        report.log_stage(os.getenv("TRITON_NPU_BENCH_LOG_LEVEL", "off"), title, message)
    return time.perf_counter() if getattr(tuner, "_autotune_timing", None) is not None else None


def log_candidates(tuner, title, count, total):
    if knobs.ascend.bench_method.lower() == "npu":
        report.log_stage(os.getenv("TRITON_NPU_BENCH_LOG_LEVEL", "off"), title, f"{count}/{total} candidates continue")


def compilation_result(tuner, configs, run_fns):
    log_candidates(tuner, "Compilation result", len(run_fns), len(configs))


def end_stage(tuner, name, started):
    if started is not None:
        add_timing(tuner, name, time.perf_counter() - started)


def call_stage(tuner, name, fn, /, *args, **kwargs):
    with report.timing_stage(timing_sink(tuner), name):
        return fn(*args, **kwargs)


def timing_sink(tuner):
    return functools.partial(add_timing, tuner) if getattr(tuner, "_autotune_timing", None) is not None else None


def finish_timing(tuner, cache_miss):
    timing = tuner._autotune_timing
    tuner._autotune_timing = None
    if cache_miss and timing is not None:
        total = time.perf_counter() - timing[0]
        if tuner._autotune_comparison is not None:
            tuner._autotune_comparison.record_timing(total, timing[1])
        if tuner.report_timing:
            report.report_safely(lambda: report.print_timing_report(tuner.base_fn.__name__, *timing, total=total))
        return dict(timing[1], total=total)


def bench_events(tuner, run_fns):
    report_sink = getattr(tuner, "_score_reports", None)
    with report.timing_stage(timing_sink(tuner), "measurements"):
        costs = {config: tuner._bench_config(config, fn) for config, fn in run_fns.items()}
    if report_sink is not None:
        report.report_safely(lambda: report_sink.update(
            {config: report.ScoreReport(score, tuner.user_defined_do_bench)
             for config, score in costs.items()}))
    return costs


def print_winner(tuner, config, reports, timing):
    if reports is not None:
        try:
            sink = report._perf_report_sink.get()
            if sink is not None and reports.get(config) is not None:
                samples = {cfg: item.samples for cfg, item in reports.items() if item.samples}
                sink(tuner.base_fn.__name__, replace(reports[config], timing=timing, config_samples=samples))
            if not tuner.report_best_config:
                return
            report.report_safely(lambda: report.print_best_config_report(tuner.base_fn.__name__, candidates(
                tuner), config, reports.get(config), selection=tuner._autotune_selection))
        finally:
            reports.clear()
            tuner._autotune_selection = None


def capture_reports(tuner, cache_miss):
    return {} if cache_miss and (tuner.report_best_config or report._perf_report_sink.get() is not None) else None
