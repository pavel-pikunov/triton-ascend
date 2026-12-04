"""Measure final LLVM IR candidates with the NPU autotuner's own profiler."""
import copy
import functools
import hashlib
import json
import math
import os
import tempfile
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_collecting = ContextVar("collecting_vf_inputs", default=False)
_cache = ContextVar("vf_candidate_cache", default=None)
_grid = ContextVar("vf_candidate_grid", default=None)
FACTORS = (1, 2, 4, 8)
CAPTURE = "input.a5ir"
VF_INSTR_REPLAY_VERSION = 1


def in_collection():
    return _collecting.get()


def candidate_cache():
    cache = _cache.get()
    if cache is None:
        raise RuntimeError("vf_dataset_scratch is internal to VF dataset collection")
    return cache


def capture_grid(grid):
    dims = tuple(int(d) for d in grid)
    if _grid.get() is not None and _grid.get() != dims:
        raise RuntimeError("Kernel launch grid changed while profiling the same candidate")
    _grid.set(dims)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_hash(data):
    return _digest(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


@functools.lru_cache(maxsize=32)
def _file_sha(path, dev, ino, size, mtime_ns, ctime_ns):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_identity(path):
    path = Path(path).resolve(strict=True)
    s = path.stat()
    return str(path), _file_sha(str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def bind_weights(options):
    path = options.get("vf_late_model") or os.getenv("TRITON_ASCEND_VF_MODEL")
    if not path:
        return
    if os.getenv("TRITON_KERNEL_OVERRIDE") == "1":
        raise ValueError("Disable external kernel overrides for VF model selection")
    if options.get("vf_dataset_variant") or os.getenv("TRITON_ASCEND_VF_DATASET"):
        raise ValueError("Choose either VF dataset collection or VF model selection")
    path, digest = weights_identity(path)
    expected = options.get("vf_late_model_sha256")
    if expected and expected != digest:
        raise RuntimeError("VF model weights changed during compilation; retry the launch")
    options.update(vf_late_model=path, vf_late_model_sha256=digest)


def model_decision_key(key, weights, configs):
    # Configs may use different weights; preserve their identities and positions.
    override = tuple((i, weights_identity(c.kwargs["vf_late_model"])) for i, c in configs
                     if c.kwargs.get("vf_late_model"))
    return key + (("vf-late-model/v1", weights_identity(weights) if weights else None, override),)


def pin_winner_model(stamp, launch, config=None):
    # Pin the *decision* across an arbitrary user pre_hook before final JIT.
    # Preserve the normal duplicate-key diagnostics of **launch, **config.
    _, default, overrides = stamp
    config = {} if config is None else config
    explicit = config.get("vf_late_model") or launch.get("vf_late_model")
    if explicit:
        choices = dict(identity for _, identity in overrides)
        if default:
            choices[default[0]] = default[1]
        path = str(Path(explicit).resolve(strict=True))
        if path not in choices:
            raise RuntimeError("VF model changed after selecting the autotuner tile; retry the launch")
        selected = (path, choices[path])
    else:
        selected = default
    if selected:
        for name, value in zip(("vf_late_model", "vf_late_model_sha256"), selected):
            (config if name in config else launch)[name] = value


def _snapshot_weights(opt, directory):
    # A probe sweep can take minutes. Keep one immutable generation for the
    # compiler and its predictor subprocess, even if the user replaces the file.
    path = Path(directory) / "selection-weights.pt"
    h = hashlib.sha256()
    with open(opt.vf_late_model, "rb") as src, path.open("xb") as dst:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
            dst.write(chunk)
    if h.hexdigest() != opt.vf_late_model_sha256:
        raise RuntimeError("VF model weights changed before selection; retry the launch")
    return str(path)


def _set_switches(argv, switches):
    # Accept both LLVM spellings (-key and --key), including split arguments.
    keep = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        i += 1
        key, eq, _ = arg.partition("=")
        key = "--" + key.lstrip("-") if key.startswith("-") else key
        if key not in switches:
            keep.append(arg)
        elif not eq and i < len(argv) and (key != "--enable-vf-fusion" or argv[i].lower() in
                                           ("true", "false", "0", "1")):
            i += 1
    argv[:] = keep + [f"{k}={v}" for k, v in switches.items()]


def apply_compiler_options(argv, opt, directory=None):
    if opt.vf_late_model:
        if opt.vf_dataset_variant:
            raise ValueError("Cannot combine model selection with a fixed collection candidate")
        _set_switches(argv, {"--enable-vf-fusion": "true", "--vf-late-model": _snapshot_weights(opt, directory)})
        return
    mode, selected, factor = opt.vf_dataset_variant.split(":")
    if mode not in ("sim-fuse", "max-parallel", "all-op") or int(factor) not in FACTORS:
        raise ValueError(f"Unknown collection candidate {opt.vf_dataset_variant}")
    # Replacing any existing value avoids LLVM's duplicate option diagnostic.
    switches = {"--vf-fusion-mode": mode, "--enable-vf-fusion": "true", "--vf-loops-unroll-factor": factor}
    switches.update({"--vf-best-fusions-count": "32",
                     "--vf-selected-fusion": selected if mode == "sim-fuse" else "0"})
    switches["--vf-late-input"] = str(Path(opt.vf_dataset_scratch) / CAPTURE)
    _set_switches(argv, switches)


def _read_count(path):
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest == {}:
        return None  # compile failed before partition discovery
    n = manifest["simfuse_count"]
    if type(n) is not int or not 0 <= n <= 32:
        raise RuntimeError(f"Invalid compiler simfuse_count: {n!r}")
    return n


def walk_candidates(visit):
    """Stop only on the count reported by this input's compiler invocation."""
    available = None
    for selected in range(32):
        if available is not None and selected >= available:
            break
        for unroll in FACTORS:
            n = visit("sim-fuse", selected, unroll)
            if n is not None:
                if available is not None and n != available:
                    raise RuntimeError("SimFuse count changed for the same configuration")
                available = n
            if available is not None and selected >= available:
                break
    for mode in ("max-parallel", "all-op"):
        for unroll in FACTORS:
            visit(mode, None, unroll)


def _tensor_description(x):
    return {"shape": list(x.shape), "dtype": str(x.dtype), "stride": list(x.stride()),
            "storage_offset": x.storage_offset(), "device": str(x.device),
            "alignment16": x.data_ptr() % 16}


def describe(x):
    if callable(x):
        # Record actual grid separately after evaluating the same JIT binding.
        return getattr(x, "__qualname__", type(x).__qualname__)
    if hasattr(x, "data_ptr") and hasattr(x, "shape"):
        return _tensor_description(x)
    if isinstance(x, (tuple, list)):
        return [describe(v) for v in x]
    if isinstance(x, dict):
        return {str(k): describe(v) for k, v in x.items()}
    if x is None or isinstance(x, (int, float, str, bool)):
        return x
    # torch.dtype / tl.dtype and symbolic compiler options are metadata only.
    return str(x)


class Snapshots:
    """One copy of each backing storage, including partially aliased tensor views."""

    def __init__(self, tree):
        import torch
        self.torch = torch
        self.copies = {}
        def visit(x):
            if isinstance(x, (list, tuple, dict)):
                for value in (x.values() if isinstance(x, dict) else x):
                    visit(value)
            elif isinstance(x, torch.Tensor):
                storage = x.untyped_storage()
                key = (x.device, storage.data_ptr(), storage.nbytes())
                if key not in self.copies and storage.nbytes():
                    buf = torch.empty(0, dtype=torch.uint8, device=x.device).set_(
                        storage, 0, (storage.nbytes(),), (1,))
                    self.copies[key] = (buf, buf.clone())
        with torch.no_grad():
            visit(tree)

    def restore(self):
        with self.torch.no_grad():
            for buf, original in self.copies.values():
                buf.copy_(original)


def _jit(fn):
    while not hasattr(fn, "binder"):
        if not hasattr(fn, "fn"):
            raise TypeError("VF data collection requires a Triton JIT kernel")
        fn = fn.fn
    return fn



def _unload(cache):
    from triton.runtime import driver
    live = [k for k in cache.values() if getattr(k, "module", None)]
    if not live:
        return
    driver.active.get_device_interface().synchronize()
    unload = driver.active.utils._load_mod().unload_profiled_binary
    for k in live:
        unload(k.module)
        k.module = k.function = None


@contextmanager
def _scratch():
    with tempfile.TemporaryDirectory(prefix="vf-sample-") as directory:
        cache = {}
        token = _cache.set(cache)
        grid_token = _grid.set(None)
        try:
            yield directory
        finally:
            _grid.reset(grid_token)
            _cache.reset(token)
            _unload(cache)


def _provenance():
    import torch
    import torch_npu
    from triton.compiler.compiler import triton_key
    from triton.runtime import driver
    from .utils import _get_npucompiler_path, get_cann_version_file_hash
    device = driver.active.get_current_device()
    compiler, _ = _get_npucompiler_path()
    return {"triton": _digest(triton_key().encode()), "compiler": weights_identity(compiler)[1],
            "cann": get_cann_version_file_hash(), "torch": str(torch.__version__),
            "torch_npu": str(torch_npu.__version__), "device": torch.npu.get_device_name(device),
            "target": str(driver.active.get_current_target()),
            "benchmark": {k: os.environ["TRITON_NPU_BENCH_" + k] for k in (
                "ACTIVE", "STABILITY_RUNS", "STABILITY_TOLERANCE", "LOWER_QUANTILE", "UPPER_QUANTILE",
                "MEASURE_BUDGET_MS", "MAX_RETRIES", "CACHE_MODE", "PROFILER_MODE")
                if "TRITON_NPU_BENCH_" + k in os.environ}}


def _measure_all(dataset, compile_one, prepare_call, common, snapshots, replay=None):
    from .testing import do_bench_npu

    completed = failed = 0

    def visit(mode, selected, unroll):
        nonlocal completed, failed
        identity = dict(common, fusion=mode, selected=selected, unroll=unroll)
        variant = f"{mode}:{selected if selected is not None else '-'}:{unroll}"
        with _scratch() as directory:
            options = {"vf_dataset_variant": variant, "vf_dataset_scratch": directory}
            path = Path(directory) / CAPTURE
            manifest = path.with_suffix(path.suffix + ".json")
            try:
                kernel = compile_one(options)
                if hasattr(kernel, "result"):
                    kernel = kernel.result()
            except Exception as exc:
                if replay is not None:
                    raise
                count = _read_count(manifest) if mode == "sim-fuse" else None
                if count is not None and selected >= count:
                    return count
                if "vf-late-input" in str(exc) and "unknown command line argument" in str(exc).lower():
                    raise RuntimeError("Install bishengir-compile with --vf-late-input support") from exc
                failed += 1
                dataset.record(identity=identity, model_input=None, runtime_us=None,
                               status="compile_failed", detail=str(exc)[-1800:])
                return count
            count = _read_count(manifest) if mode == "sim-fuse" else None
            if mode == "sim-fuse" and (count is None or selected >= count):
                raise RuntimeError("Compiler returned an unverified SimFuse ordinal")
            # A missing sidecar after successful compilation is an integration
            # failure. Never assign a performance label without this evidence.
            model_input = path.read_bytes()
            if not model_input or kernel.metadata.vf_dataset_variant != variant:
                raise RuntimeError("The timed kernel does not match the captured VF input")
            identity["binary_sha256"] = _digest(kernel.kernel)
            identity["input_sha256"] = _digest(model_input)
            if _grid.get() is None:
                raise RuntimeError("Missing launch grid from the compiled JIT specialization")
            identity["grid"] = list(_grid.get())
            name = kernel.packed_metadata["kernel_name"]
            if not name:
                raise RuntimeError("No device kernel name for target-only profiling")
            identity.update(device_kernel=name, timing_source="mspti")
            if replay is None and dataset.contains(identity):
                completed += 1
                return count
            call = prepare_call(options)

            def measured():
                if call() is not kernel:
                    raise RuntimeError("JIT returned a different binary during profiling")

            if replay is not None:
                # An isolated process under msOpProf. Never invoke the timing
                # profiler or change the dataset in this branch.
                if _json_hash(identity) != _json_hash(replay.identity):
                    raise RuntimeError("VF replay grid, binary, input or launch differs from measured sample")
                import torch
                snapshots.restore()
                kernel._init_handles()
                torch.npu.synchronize()
                measured()
                torch.npu.synchronize()
                with open(os.environ["TRITON_ASCEND_VF_RECEIPT"], "x") as out:
                    json.dump(dict(sample_id=replay.sample_id, binary_sha256=identity["binary_sha256"],
                                   input_sha256=identity["input_sha256"]), out)
                raise SystemExit(0)
            measured._prepare_vf_sample = snapshots.restore
            measured._vf_require_mspti = True
            try:
                # The stock benchmark returns milliseconds, including its
                # requested trim, repeats and retries. Only device rows count.
                kernel._init_handles()
                if not (kernel.module and kernel.function):
                    raise RuntimeError("The A5 runtime could not load the compiled binary")
                score_us = 1000.0 * float(do_bench_npu([measured], clear_l2_cache=True,
                                                        prof_dir=os.path.join(directory, "profile"),
                                                        target_kernel_name=name))
                if not math.isfinite(score_us) or score_us <= 0:
                    raise ValueError(f"Invalid NPU score: {score_us} us")
            except Exception as exc:
                failed += 1
                dataset.record(identity=identity, model_input=model_input, runtime_us=None,
                               status="measurement_failed", detail=str(exc)[-1800:])
            else:
                dataset.record(identity=identity, model_input=model_input, runtime_us=score_us, status="ok")
                completed += 1
            return count
    if replay is not None:
        meta = replay.identity
        visit(meta["fusion"], meta["selected"], meta["unroll"])
        raise RuntimeError("requested VF replay candidate is unavailable")
    walk_candidates(visit)
    return completed, failed


def effective_config(config):
    if config is None:
        return {}
    return {**config.all_kwargs(), **getattr(config, "ubtune_cfg", {})}


def _collect(fn, args, kwargs, path, tuner=None, repaired=None):
    if os.getenv("TRITON_KERNEL_OVERRIDE") == "1":
        raise ValueError("Disable external kernel overrides for VF collection: a replaced binary has no matching IR")
    if os.getenv("TRITON_COMPILE_ONLY", "").lower() in ("1", "true"):
        raise ValueError("VF dataset collection requires a real A5 launch")
    if os.getenv("TRITON_ASCEND_VF_MODEL") or kwargs.get("vf_late_model"):
        raise ValueError("Choose either VF dataset collection or VF model selection")
    from a5cost_data import Dataset
    from triton.runtime import driver
    if not hasattr(driver.active.utils._load_mod(), "unload_profiled_binary"):
        raise RuntimeError("VF dataset collection requires the CANN 9.1+ A5 binary API")
    source = _jit(fn)
    environment = _provenance()
    environment.setdefault("benchmark", {})["PROFILER_MODE"] = "mspti"
    replay_id = os.getenv("TRITON_ASCEND_VF_REPLAY_ID")
    named = dict(zip(source.arg_names, args), **kwargs)
    group = _json_hash({"fn": source.cache_key, "args": describe(named), "stack": environment})
    # Generate this key's full list even if an earlier ordinary run
    # selected a winner. Never erase the caller's ordinary decision cache.
    working = copy.copy(tuner) if tuner is not None else None
    if repaired is not None:
        indices, configs = zip(*repaired)
    elif working is not None:
        working.cache = {}
        working.generate_key_and_configs(*args, **kwargs)
        configs = working.configs
        indices = range(len(configs))
    else:
        configs, indices = [None], [0]
    if working is not None and working.is_simt_mode and kwargs.get("simt_stack_limit") is None:
        kwargs = dict(kwargs, simt_stack_limit=working.simt_stack_limit)
    specs = [describe(effective_config(c)) for c in configs]

    def options_for(c):
        return {**kwargs, **effective_config(c)}

    owner = tuner if tuner is not None else fn
    if not hasattr(owner, "_vf_collection_state"):
        owner._vf_collection_state = ({}, set())
    deferred, complete = owner._vf_collection_state
    # A grid callback may capture changing values. Bind it for each tiling
    # before deciding whether this invocation is already complete.
    resolved_grids = []
    for config in configs:
        run_kw = options_for(config)
        grid = run_kw["grid"]
        if callable(grid):
            if source.binder is None:
                from triton.compiler import make_backend
                source.create_binder(make_backend(driver.active.get_current_target()))
            try:
                grid = grid(source.binder(*args, **{k: v for k, v in run_kw.items() if k != "grid"})[0])
            except (TypeError, KeyError):
                # A nested heuristics decorator may supply additional bindings.
                # Bypass the shortcut. JIT will capture its actual grid.
                grid = None
        resolved_grids.append(list(grid) if grid is not None else None)
    tag = (str(Path(path).resolve()), _json_hash([group, list(indices), specs, resolved_grids]))
    unknown_grid = None in resolved_grids
    failures, retry_after = deferred.get(tag, (0, 0.0))
    if (tag not in complete or unknown_grid) and time.monotonic() >= retry_after:
        snapshots = Snapshots((args, kwargs))
        measured = missed = 0
        try:
            with (Dataset(path, read_only=True) if replay_id else Dataset(path)) as dataset:
                replay = dataset.get(replay_id) if replay_id else None
                if replay and replay.group != group:
                    raise RuntimeError("Run the original workload with only the requested VF launch")
                for index, config in enumerate(configs):
                    if replay and (indices[index] != replay.identity["config_index"] or
                                   specs[index] != replay.identity["autotune"]):
                        continue
                    original = options_for(config)
                    if config is not None and kwargs.keys() & config.kwargs.keys():
                        raise ValueError("Conflicting launch and autotuner parameters")
                    common = {"group": group, "kernel": source.fn.__name__, "launch": describe(named),
                              "stack": environment, "autotune": specs[index], "config_index": indices[index],
                              "grid": resolved_grids[index]}

                    def compile_one(opts):
                        snapshots.restore()
                        if working is None:
                            return fn.run(*args, **dict(original, warmup=True, **opts))
                        callback = working._make_kernel_call(*args, config=config, **dict(kwargs, **opts))
                        # This uses exactly the launch hooks/UB overrides of the measured path.
                        result = callback(warmup=True)
                        # Stock _make_kernel_call invokes post_hook for real launches
                        # and exceptions; balance the successful compile-only warmup too.
                        working.post_hook({**working.nargs, **original, **opts}, exception=None)
                        return result

                    def make_call(opts):
                        if working is None:
                            return lambda: fn.run(*args, **dict(original, warmup=False, **opts))
                        callback = working._make_kernel_call(*args, config=config, **dict(kwargs, **opts))
                        return lambda: callback(warmup=False)

                    if replay:
                        _measure_all(dataset, compile_one, make_call, common, snapshots, replay)
                        raise RuntimeError("isolated VF replay returned unexpectedly")
                    ok, failed = _measure_all(dataset, compile_one, make_call, common, snapshots)
                    measured += ok
                    missed += failed
                if replay:
                    raise RuntimeError("requested VF tile is unavailable in this workload")
        finally:
            snapshots.restore()
        if measured and not missed:
            complete.add(tag)
            deferred.pop(tag, None)
        else:
            delay = min(300, 2 ** min(failures + 1, 9))
            deferred[tag] = (failures + 1, time.monotonic() + delay)
            warnings.warn(f"VF dataset group has {measured} measured and {missed} failed candidates. "
                          f"Retry eligible in {delay}s; completed measurements are reused.", RuntimeWarning)
    # Preserve the return value, configured autotuning policy and visible
    # side effects of exactly one ordinary user launch.
    if repaired is not None:
        return
    if tuner is None:
        return fn.run(*args, **dict(kwargs, warmup=False))
    return tuner.run(*args, **kwargs)


def _scoped_collect(fn, args, kwargs, path, tuner=None):
    token = _collecting.set(True)
    try:
        return _collect(fn, args, kwargs, path, tuner)
    finally:
        _collecting.reset(token)


def collect_repaired(tuner, args, kwargs, path):
    # UB tuning can introduce additional flags only after ordinary compilation
    # fails. Observe those actual configs before the user's final launch.
    if in_collection():
        repaired = [(i, c) for i, c in enumerate(tuner.configs) if getattr(c, "ubtune_cfg", None)]
        if repaired:
            _collect(tuner.fn, args, kwargs, path, tuner, repaired=repaired)


def collect_fixed(fn, args, kwargs, path):
    return _scoped_collect(fn, args, kwargs, path)


def collect_autotuned(tuner, args, kwargs, path):
    return _scoped_collect(tuner.fn, args, kwargs, path, tuner)
