"""Contract tests. Run with Python alone, without installing Triton or torch."""
import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


path = Path(__file__).resolve().parents[2] / "backend" / "_late_dataset.py"
spec = importlib.util.spec_from_file_location("test_ascend._late_dataset", path)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class DatasetContract(unittest.TestCase):
    def test_dataset_uses_mspti_without_torch_profiler(self):
        spec = importlib.util.spec_from_file_location("isolated_testing", path.with_name("testing.py"))
        testing = importlib.util.module_from_spec(spec)
        triton = ModuleType("triton")
        triton.runtime = ModuleType("triton.runtime")
        torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None))
        mspti = ModuleType("mspti")
        callbacks = []
        class Monitor:
            def start(self, capture):
                callbacks.append(capture)
                return 0
            def stop(self):
                return 0
        mspti.KernelMonitor = Monitor
        mspti.MsptiResult = SimpleNamespace(MSPTI_SUCCESS=0)
        def measured():
            callbacks[-1](SimpleNamespace(name="other", start=1, end=60))
            callbacks[-1](SimpleNamespace(name="kernel", start=17, end=12517))
        measured._vf_require_mspti = True
        with patch.dict(sys.modules, {"triton": triton, "triton.runtime": triton.runtime,
                                      "torch": torch, "torch_npu": ModuleType("torch_npu"), "mspti": mspti}), \
                patch.dict(collector.os.environ, {"TRITON_NPU_BENCH_PROFILER_MODE": "torch_npu"}):
            spec.loader.exec_module(testing)
            score = testing._profile_npu_batch([measured], 1, 2, None, None, None, "kernel")
            self.assertEqual(score*1000, 12.5)
            self.assertEqual(len(callbacks), 1)

    def test_real_candidate_count(self):
        for count, total in ((0, 9), (3, 20), (32, 136)):
            seen = []
            def visit(*item):
                seen.append(item)
                return count if item[0] == "sim-fuse" else None
            collector.walk_candidates(visit)
            self.assertEqual(len(seen), total)  # includes S0 discovery when no partition
            self.assertEqual(len(set(seen)), total)
            self.assertEqual(seen[-8:],
                             [(m, None, u) for m in ("max-parallel", "all-op") for u in (1, 2, 4, 8)])

    def test_compiler_options_replace_conflicting_values(self):
        argv = ["compile", "-vf-fusion-mode", "max-parallel", "--enable-vf-fusion", "false", "--original=42"]
        opt = SimpleNamespace(vf_late_model="", vf_dataset_variant="sim-fuse:7:2", vf_dataset_scratch="/tmp/test")
        collector.apply_compiler_options(argv, opt)
        self.assertEqual(argv.count("--original=42"), 1)
        self.assertNotIn("false", argv)
        self.assertIn("--vf-selected-fusion=7", argv)
        self.assertIn("--vf-loops-unroll-factor=2", argv)
        self.assertEqual([x for x in argv if x.startswith("--vf-fusion-mode")], ["--vf-fusion-mode=sim-fuse"])

    def test_keeps_failure_tie_resume_and_binary_binding(self):
        class Store:
            def __init__(self):
                self.rows = {}
            def contains(self, identity):
                row = self.rows.get(json.dumps(identity, sort_keys=True))
                return row is not None and row["runtime_us"] is not None
            def record(self, **row):
                self.rows[json.dumps(row["identity"], sort_keys=True)] = row
        store = Store()
        current = {}
        attempts = []
        restores = []
        @contextlib.contextmanager
        def scratch():
            with tempfile.TemporaryDirectory() as d:
                token = collector._grid.set(None)
                try:
                    yield d
                finally:
                    collector._grid.reset(token)

        def compile_one(opts):
            folder = Path(opts["vf_dataset_scratch"])
            v = opts["vf_dataset_variant"]
            attempts.append(v)
            if v.startswith("sim-fuse"):
                (folder / "input.a5ir.json").write_text('{"simfuse_count":1}')
            if v == "max-parallel:-:4":
                raise RuntimeError("UB overflow")
            (folder / "input.a5ir").write_bytes(b"identical model input")
            meta = SimpleNamespace(vf_dataset_variant=v)
            current[v] = SimpleNamespace(metadata=meta, kernel=v.encode(), packed_metadata={"kernel_name": "k"},
                                         _init_handles=lambda: None, module=1, function=2)
            collector.capture_grid((33,))
            return current[v]

        def make_call(opts):
            v = opts["vf_dataset_variant"]
            return lambda: object() if v == "all-op:-:8" else current[v]

        ms = []
        def bench(fns, **kw):
            self.assertTrue(fns[0]._vf_require_mspti)
            self.assertEqual(Path(kw.pop("prof_dir")).name, "profile")
            self.assertEqual(kw, {"clear_l2_cache": True, "target_kernel_name": "k"})
            fns[0]._prepare_vf_sample()
            fns[0]()
            ms.append(0.0125)
            return ms[-1]

        testing = ModuleType("test_ascend.testing")
        testing.do_bench_npu = bench
        with patch.object(collector, "_scratch", scratch), patch.dict(sys.modules, {"test_ascend.testing": testing}):
            for _ in range(2):
                collector._measure_all(store, compile_one, make_call, {"group": "g"}, SimpleNamespace(
                    restore=lambda: restores.append(1)))
        self.assertEqual(len(attempts), 2 * 12)
        self.assertEqual(len(store.rows), 12)
        self.assertEqual(len(ms), 10)
        self.assertEqual(len(restores), 12)
        self.assertEqual(sorted(row["status"] for row in store.rows.values()).count("measurement_failed"), 1)
        self.assertEqual(sorted(row["status"] for row in store.rows.values()).count("compile_failed"), 1)
        good = [row for row in store.rows.values() if row["status"] == "ok"]
        self.assertEqual({row["runtime_us"] for row in good}, {12.5})
        self.assertTrue(all(row["identity"]["grid"] == [33] for row in good))
        self.assertEqual({row["identity"]["input_sha256"] for row in good},
                         {hashlib.sha256(b"identical model input").hexdigest()})

        first = good[0]["identity"]
        self.assertEqual(first["timing_source"], "mspti")
        self.assertEqual(first["device_kernel"], "k")
        replay = SimpleNamespace(identity=dict(first), sample_id="1"*64)
        torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None))
        with tempfile.TemporaryDirectory() as d, patch.object(collector, "_scratch", scratch), patch.dict(
                sys.modules, {"test_ascend.testing": testing, "torch": torch}), patch.dict(
                collector.os.environ, {"TRITON_ASCEND_VF_RECEIPT": d+"/receipt"}):
            def profile():
                collector._measure_all(store, compile_one, make_call, {"group": "g"},
                                       SimpleNamespace(restore=lambda: None), replay)
            with self.assertRaises(SystemExit) as stop:
                profile()
            self.assertEqual(stop.exception.code, 0)
            self.assertEqual(json.loads(Path(d, "receipt").read_text())["sample_id"], replay.sample_id)
            self.assertEqual(len(ms), 10)
            replay.identity["binary_sha256"] = "0"*64
            with self.assertRaisesRegex(RuntimeError, "differs"):
                profile()

    def test_prediscovery_and_effective_ub_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "manifest"
            f.write_text("{}")
            self.assertIsNone(collector._read_count(f))
            f.write_text('{"simfuse_count":0}')
            self.assertEqual(collector._read_count(f), 0)
        cfg = SimpleNamespace(all_kwargs=lambda: {"tile": 32, "multibuffer": True},
                              ubtune_cfg={"multibuffer": False, "other": 1})
        self.assertEqual(collector.effective_config(cfg), {"tile": 32, "multibuffer": False, "other": 1})

    def test_tuner_orchestration_and_retry(self):
        def kernel_fn():
            pass
        jit = SimpleNamespace(binder=lambda *a, **k: (k,), arg_names=["x"],
                              cache_key="source", fn=kernel_fn)
        devices = SimpleNamespace(utils=SimpleNamespace(
            _load_mod=lambda: SimpleNamespace(unload_profiled_binary=bool)))
        src = SimpleNamespace(driver=SimpleNamespace(active=devices))
        cfgs = [SimpleNamespace(all_kwargs=lambda c=c: {"tile": c}, kwargs={"tile": c},
                                ubtune_cfg={"ub": c == 8}) for c in (4, 8)]
        events = []
        class Tuner:
            fn = jit
            is_simt_mode = False
            def generate_key_and_configs(self, *a, **kw):
                self.configs = cfgs
                self.nargs = {"x": a[0]}
            def post_hook(self, full, exception=None):
                events.append(("post", full["ub"]))
            def _make_kernel_call(self, *args, config, **kw):
                def execute(warmup):
                    events.append(("warmup" if warmup else "profile", collector.effective_config(config)))
                    return "compiled"
                return execute
            def run(self, *args, **kw):
                events.append(("ordinary", None))
                return "ordinary result"
        tuner = Tuner()
        seen = []
        def measure(db, compile_one, prepare_call, common, snapshots):
            seen.append((common["config_index"], common["grid"], common["autotune"]))
            assert compile_one({}) == prepare_call({})() == "compiled"
            return (0, 1) if len(seen) <= 2 else (1, 0)
        data = SimpleNamespace(Dataset=lambda _: contextlib.nullcontext(object()))
        clock = [0]
        with patch.dict(sys.modules, {"triton.runtime": src, "a5cost_data": data}), patch.object(
                collector, "Snapshots", lambda _: SimpleNamespace(restore=lambda: None)), patch.object(
                collector, "_provenance", lambda: {}), patch.object(collector, "_measure_all", measure), patch.object(
                collector.time, "monotonic", lambda: clock[0]), patch.dict(collector.os.environ, {}, clear=True):
            def run():
                return collector.collect_autotuned(tuner, [8], {"grid": lambda meta: (meta["tile"],)}, "sample.db")
            with self.assertWarnsRegex(RuntimeWarning, "0 measured"):
                self.assertEqual(run(), "ordinary result")
            run()  # backed off; never published as completed
            self.assertEqual(len(seen), 2)
            clock[0] += 3
            run()
            run()
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen[:2], [(0, [4], {"tile": 4, "ub": False}), (1, [8], {"tile": 8, "ub": True})])
        self.assertEqual(sum(event[0] == "ordinary" for event in events), 4)
        self.assertEqual(sum(event[0] == "post" for event in events), 4)

    def test_same_path_replacement_retimes_tiles_in_one_tuner(self):
        # Exercise the actual Autotuner.run/cache, without a Triton installation
        # or device. Only the benchmark and device driver are substituted.
        repo = Path(__file__).resolve().parents[4]
        path = repo / "python/triton/runtime/autotuner.py"
        spec = importlib.util.spec_from_file_location("vf_test_runtime.autotuner", path)
        mod = importlib.util.module_from_spec(spec)
        driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: SimpleNamespace(backend="npu")))
        deps = {"vf_test_runtime.jit": SimpleNamespace(KernelInterface=object),
                "vf_test_runtime.errors": SimpleNamespace(OutOfResources=RuntimeError),
                "vf_test_runtime.driver": SimpleNamespace(driver=driver),
                "triton.backends.ascend._late_dataset": collector}
        with patch.dict(sys.modules, deps), tempfile.TemporaryDirectory() as d:
            spec.loader.exec_module(mod)
            weights = Path(d) / "model.pt"
            weights.write_bytes(b"old")
            env = {"TRITON_ASCEND_VF_MODEL": str(weights)}
            with patch.dict(collector.os.environ, env, clear=True):
                tuner = mod.Autotuner.__new__(mod.Autotuner)
                tuner.arg_names, tuner.keys, tuner.cache = ["n"], ["n"], {}
                tuner.configs = [mod.Config({"tile": 4}), mod.Config({"tile": 8})]
                tuner._vf_model_configs = ()
                tuner.prune_configs = lambda kw: tuner.configs
                tuner.pre_hook = lambda *a, **k: None
                tuner.fn = SimpleNamespace(run=lambda *a, **kw: kw["tile"])
                seen = []
                def bench(*a, config, **kw):
                    seen.append(config.kwargs["tile"])
                    return float(config.kwargs["tile"] != (4 if weights.read_bytes() == b"old" else 8))
                tuner._bench = bench
                self.assertEqual(tuner.run(64), 4)
                self.assertEqual(tuner.run(64), 4)
                self.assertEqual(len(seen), 2)
                new = Path(d) / "next"
                new.write_bytes(b"new")
                stamp = weights.stat().st_mtime_ns
                collector.os.utime(new, ns=(stamp, stamp))
                new.replace(weights)  # same path, size, and mtime
                self.assertEqual(tuner.run(64), 8)
                self.assertEqual(tuner.run(64), 8)
                self.assertEqual(len(seen), 4)
                self.assertEqual(len(tuner.cache), 2)
                # Replacing from a user hook after tile choice cannot pair that
                # old tile with a new JIT generation on the final launch.
                tuner.configs[1].pre_hook = lambda _: weights.write_bytes(b"old")
                tuner.fn.run = lambda *a, **kw: collector.bind_weights(kw)
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    tuner.run(64)

    def test_real_jit_kernel_cache_after_same_path_replacement(self):
        from collections import defaultdict
        from types import MethodType
        repo = Path(__file__).resolve().parents[4]
        spec = importlib.util.spec_from_file_location("vf_stub.runtime.jit", repo / "python/triton/runtime/jit.py")
        module = importlib.util.module_from_spec(spec)
        driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: SimpleNamespace(backend="npu"),
                                                         get_current_device=lambda: 0, get_current_stream=lambda _: 0))
        backend = SimpleNamespace(parse_options=lambda kw: SimpleNamespace(**kw),
                                  get_attrs_descriptor=lambda *_: SimpleNamespace(get_constants=lambda: ()))
        deps = {"vf_stub.runtime": SimpleNamespace(_async_compile=None),
                "vf_stub.runtime.driver": SimpleNamespace(driver=driver),
                "vf_stub.compiler": SimpleNamespace(make_backend=lambda _: backend),
                "triton._C.libtriton": SimpleNamespace(get_cache_invalidating_env_vars=lambda: {}),
                "triton.backends.ascend._late_dataset": collector}
        with patch.dict(sys.modules, deps), tempfile.TemporaryDirectory() as d:
            spec.loader.exec_module(module)
            weights = Path(d) / "model"
            weights.write_bytes(b"a")
            cache = defaultdict(dict)
            fn = SimpleNamespace(pre_run_hooks=[], binder=lambda **kw: ({}, (), (), (), kw), cache=cache,
                                 params=(), non_constexpr_indices=(), used_global_vals={})
            builds = []
            def compile_one(key, sig, dev, backend, target, constants, options, attrs, warmup):
                builds.append(options.vf_late_model_sha256)
                cache[dev][key] = result = SimpleNamespace(digest=builds[-1])
                return result
            fn._do_compile = compile_one
            run = MethodType(module.JITFunction.run, fn)
            with patch.dict(collector.os.environ, {"TRITON_ASCEND_VF_MODEL": str(weights)}, clear=True):
                a = run(grid=(1,), warmup=True)
                self.assertIs(run(grid=(1,), warmup=True), a)
                weights.write_bytes(b"b")
                b = run(grid=(1,), warmup=True)
                self.assertIs(run(grid=(1,), warmup=True), b)
            self.assertEqual(builds, [hashlib.sha256(x).hexdigest() for x in (b"a", b"b")])
            self.assertNotEqual(a.digest, b.digest)

    def test_selection_snapshot_and_option_identity(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(collector.os.environ, {}, clear=True):
            f = Path(d) / "weights.pt"
            f.write_bytes(b"aaa")
            options = {"vf_late_model": str(f)}
            collector.bind_weights(options)
            opts = SimpleNamespace(**options, vf_dataset_variant="")
            argv = ["compile", "--target=Ascend910_9589", "-enable-vf-fusion=false", "--append-bisheng-options=X"]
            collector.apply_compiler_options(argv, opts, d)
            pinned = Path([s.split("=", 1)[1] for s in argv if s.startswith("--vf-late-model=")][0])
            self.assertEqual(pinned.read_bytes(), b"aaa")
            self.assertIn("--append-bisheng-options=X", argv)
            self.assertIn("--target=Ascend910_9589", argv)
            self.assertEqual([x for x in argv if "enable-vf-fusion" in x], ["--enable-vf-fusion=true"])
            cfg = SimpleNamespace(kwargs={"vf_late_model": str(f)})
            a = collector.model_decision_key(("fp32",), None, ((1, cfg),))
            f.write_bytes(b"bbb")
            self.assertEqual(pinned.read_bytes(), b"aaa")  # in-flight invocation keeps its generation
            self.assertNotEqual(a, collector.model_decision_key(("fp32",), None, ((1, cfg),)))
            with self.assertRaisesRegex(RuntimeError, "changed"):
                collector.bind_weights(options)
            with tempfile.TemporaryDirectory() as other, self.assertRaisesRegex(RuntimeError, "changed"):
                collector.apply_compiler_options([], opts, other)

    def test_external_binary_override_never_gets_a_label(self):
        with patch.dict(collector.os.environ, {"TRITON_KERNEL_OVERRIDE": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "matching IR"):
                collector.collect_fixed(None, (), {}, "unused.db")
        self.assertFalse(collector.in_collection())

    def test_mutated_weights_same_filename(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "model"
            f.write_bytes(b"first")
            p1, s1 = collector.weights_identity(f)
            f.write_bytes(b"second")
            p2, s2 = collector.weights_identity(f)
            self.assertEqual(p1, p2)
            self.assertNotEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
