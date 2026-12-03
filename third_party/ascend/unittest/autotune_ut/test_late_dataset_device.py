"""Opt-in real A5 test with the installed compiler, backend and dataset package."""
import hashlib
import os

import pytest

if os.getenv("RUN_A5_VF_COLLECTION") == "1":
    import torch
    import torch_npu
    import triton
    import triton.language as tl

    @triton.jit
    def _add_inplace(X, BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(X + off, tl.load(X + off) + 1)


@pytest.mark.skipif(os.getenv("RUN_A5_VF_COLLECTION") != "1", reason="requires the A5 collection toolchain")
@pytest.mark.parametrize("autotuned", [False, True], ids=["plain_jit", "two_tiles"])
def test_real_a5_collection(tmp_path, monkeypatch, autotuned):
    from a5cost_data import Dataset

    path = tmp_path / "device.sqlite"
    monkeypatch.setenv("TRITON_ASCEND_VF_DATASET", str(path))
    monkeypatch.setenv("TRITON_BENCH_METHOD", "npu")
    monkeypatch.delenv("TRITON_ASCEND_VF_MODEL", raising=False)

    add_inplace = _add_inplace

    n = 4096
    x = torch.zeros(n, device="npu", dtype=torch.float32)
    if autotuned:
        add_inplace = triton.autotune(
            configs=[triton.Config({"BLOCK": 128}), triton.Config({"BLOCK": 256})],
            key=[], restore_value=["X"])(add_inplace)
        kwargs = {}
    else:
        kwargs = {"BLOCK": 128}
    grid = lambda m: (triton.cdiv(n, m["BLOCK"]),)
    add_inplace[grid](x, **kwargs)
    torch.npu.synchronize()
    # Profiling launches must not mutate user state.
    assert torch.all(x == 1).item()
    with Dataset(path, read_only=True) as db:
        samples = list(db.samples())
        stats = db.stats()
    assert stats["configurations"] == stats["measured"], stats
    assert {s.identity["config_index"] for s in samples} == ({0, 1} if autotuned else {0})
    for tile in (128, 256) if autotuned else (128,):
        rows = [s for s in samples if s.identity["grid"] == [n // tile]]
        variants = {(s.identity["fusion"], s.identity["selected"], s.identity["unroll"]) for s in rows}
        assert len(rows) == len(variants) <= 136
        assert {(m, None, u) for m in ("max-parallel", "all-op") for u in (1, 2, 4, 8)} <= variants
        selected = {i for m, i, u in variants if m == "sim-fuse"}
        assert selected == set(range(len(selected)))
        assert all(("sim-fuse", i, u) in variants for i in selected for u in (1, 2, 4, 8))
        for s in rows:
            assert s.runtime_us > 0
            assert hashlib.sha256(s.model_input).hexdigest() == s.identity["input_sha256"]
            assert len(bytes.fromhex(s.identity["binary_sha256"])) == 32
    # In-process resume must not add rows or run extra visible kernels.
    add_inplace[grid](x, **kwargs)
    torch.npu.synchronize()
    assert torch.all(x == 2).item()
    with Dataset(path, read_only=True) as db:
        assert db.stats()["configurations"] == stats["configurations"]
