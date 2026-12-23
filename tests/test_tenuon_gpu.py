# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon parity check and its parity record file.

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import json

import pytest

from ventorum import gpu


def _requires_tenuon():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ok, reason = gpu.tenuon_available()
    if not ok:
        pytest.skip(f"Tenuon is not available: {reason}")


@pytest.mark.gpu
def test_tenuon_parity_check_passes_and_records(tmp_path, monkeypatch):
    """Every fixed parity case of Tenuon passes, and the record in a temporary folder is accepted."""
    _requires_tenuon()
    from ventorum.hardware import profile as prof

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    try:
        report = gpu.check_tenuon_parity(record=True)
        assert report["ok"] is True, report["errors"]
        assert report["parity"] == "ok" and report["errors"] == []
        assert set(report["families"]) == {"lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense"}
        for name, family in report["families"].items():
            assert family["ok"] is True, (name, family)
            assert family["cases"]
            for case_name, rec in family["cases"].items():
                assert rec["rel"] <= rec["tolerance"], (name, case_name, rec)
        assert set(report["tolerances"]) == {"float64", "float32", "float32_output"}
        assert report["version"] and report["gpu"]
        assert isinstance(report["capabilities"], dict) and report["capabilities"]["cuda_compiled"] is True
        assert not prof.profile_path().exists()
        assert prof.active_profile() is None
        data = json.loads((tmp_path / "tenuon_parity.json").read_text(encoding="utf-8"))
        entry = data["gpu"]
        record = entry["record"]
        assert entry["version"] == report["version"] and entry["gpu"] == report["gpu"]
        assert record["parity"] == "ok" and record["version"] == report["version"]
        assert record["capabilities"] == report["capabilities"]
        assert record["families"] == {name: True for name in report["families"]}
        state, reason, _ = gpu._tenuon_record_state()
        assert state == "ok" and reason is None
    finally:
        prof.reset_profile_cache()


@pytest.mark.gpu
def test_tenuon_parity_check_covers_eval_masked_forward_and_double_sets(tmp_path, monkeypatch):
    """The GPU parity gate checks the eval, masked-forward and double-sets operators that the wrappers call."""
    _requires_tenuon()
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import profile as prof

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    prof.reset_profile_cache()
    try:
        report = gpu.check_tenuon_parity(record=False)
        fam = report["families"]
        # The table of the case names is the content of the suite: the check runs these cases and no other ones.
        assert {name: tuple(sorted(rec["cases"])) for name, rec in fam.items()} == {
            name: tuple(sorted(cases)) for name, cases in tenuon_parity.CASES.items()}
        # Every float64 case has the round-off tolerance.
        for family, rec in fam.items():
            for name, case in rec["cases"].items():
                expected = 2.0e-7 if name.endswith("float32_output") else 2.0e-5 if name.endswith("float32") else 1.0e-12
                assert case["tolerance"] == expected and case["rel"] <= expected, (family, name, case)
        for family, name in (("lattice", "eval_free"), ("lattice", "eval_ground"),
                             ("vjp", "masked_forward_matrix"), ("vjp", "masked_forward_vector"),
                             ("panel3d", "double_sets")):
            rec = fam[family]["cases"][name]
            assert rec["pass"] is True, (family, name, rec)
        # The float32 output of every matrix operator of the 3D panel path: the error is the rounding to float32.
        for name in ("B", "C", "pair_C", "double_sets"):
            rounded, exact = fam["panel3d"]["cases"][f"{name}_float32_output"], fam["panel3d"]["cases"][name]
            assert rounded["pass"] is True and exact["rel"] < 1.0e-12 < 1.0e-10 < rounded["rel"] <= 2.0e-7, (name, rounded)
        assert report["ok"] is True, report["errors"]
    finally:
        prof.reset_profile_cache()
