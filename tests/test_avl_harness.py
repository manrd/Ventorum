# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the AVL comparison harness.

Tests 1-7 run without AVL. Tests 8-10 need the real ``avl.exe`` and
skip with "AVL not found: set VENTORUM_AVL_EXE" when it is absent.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from validation.avl import compare
from validation.avl.avl_files import (
    QUIT_PADDING,
    build_case,
    command_stream,
    session_command_stream,
)
from validation.avl.avl_output import parse_ft, parse_st
from validation.avl.avl_run import (
    AvlCase,
    AvlRunResult,
    check_parsed,
    find_avl,
    run_case,
    run_session,
)
from validation.avl.compare import (
    ROOT,
    _triple_avl,
    build_dihedral,
    build_rect,
    main,
    refuse_inside_repository,
)
from ventorum.core.datatypes import Aircraft, LinearAirfoil, SolverSettings, TabulatedAirfoil

DATA = Path(__file__).resolve().parent / "data" / "avl"


def _sections(text: str) -> list[tuple[float, float, float, float, float]]:
    """Parse the SECTION data lines as (x, y, z, chord, ainc)."""
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.strip() == "SECTION":
            out.append(tuple(float(v) for v in lines[i + 1].split()))
    return out


def _clafs(text: str) -> list[float]:
    """Parse the CLAF values in order."""
    lines = text.splitlines()
    return [float(lines[i + 1]) for i, line in enumerate(lines) if line.strip() == "CLAF"]


def _avl_exe():
    """Return the AVL program or skip."""
    exe = find_avl()
    if exe is None:
        pytest.skip("AVL not found: set VENTORUM_AVL_EXE")
    return exe


# --------------------------------------------------------------------------
# Without AVL
# --------------------------------------------------------------------------

def test_writer_symmetric_wing_file():
    """Rectangular symmetric wing: references, duplication, sections, CLAF, incidence."""
    ac = build_rect()
    settings = SolverSettings(solver_type="vlm", n_panels=20, n_chord=4)
    case = build_case(ac, settings, alpha_deg=4.0)
    text = case.avl_text
    assert "YDUPLICATE" in text
    assert "0.0" in text.split("YDUPLICATE")[1].split("SECTION")[0]
    header = text.splitlines()
    assert [float(v) for v in header[3].split()] == [8.0, 1.0, 8.0]
    secs = _sections(text)
    assert len(secs) == 2
    assert secs[0][:3] == (0.0, 0.0, 0.0)
    assert secs[1][:3] == (0.0, 4.0, 0.0)
    assert secs[0][3] == 1.0 and secs[1][3] == 1.0
    assert secs[0][4] == 0.0 and secs[1][4] == 0.0
    assert _clafs(text) == [1.0, 1.0]
    assert case.run_alpha_deg == 4.0
    assert case.run_beta_deg == 0.0
    assert case.notes == ()


def test_writer_alpha_L0_goes_into_incidence():
    """alpha_L0 = -2 deg and twist 1 deg give an incidence of 3 deg."""
    airfoil = LinearAirfoil(a0=2.0 * np.pi, alpha_L0=np.radians(-2.0))
    surf = vt.LiftingSurface(
        name="Wing",
        semi_span=4.0,
        sections=[
            vt.WingSection(0.0, 1.0, twist=np.radians(1.0), airfoil=airfoil),
            vt.WingSection(1.0, 1.0, twist=np.radians(1.0), airfoil=airfoil),
        ],
    )
    ac = Aircraft(name="twisted", surfaces=[surf])
    case = build_case(ac, SolverSettings(n_panels=10, n_chord=4), alpha_deg=0.0)
    secs = _sections(case.avl_text)
    assert len(secs) == 2
    assert abs(secs[0][4] - 3.0) < 1e-9
    assert abs(secs[1][4] - 3.0) < 1e-9


def test_writer_refuses_tabulated_and_cm0():
    """Tabulated airfoils and nonzero Cm0 are refused with names."""
    tabulated = TabulatedAirfoil(
        name="polar",
        alpha=np.radians(np.array([-2.0, 0.0, 2.0])),
        Cl_data=np.array([-0.2, 0.0, 0.2]),
        Cd_data=np.array([0.01, 0.01, 0.01]),
    )
    surf = vt.LiftingSurface(
        name="WingTab",
        semi_span=4.0,
        sections=[
            vt.WingSection(0.0, 1.0, airfoil=tabulated),
            vt.WingSection(1.0, 1.0, airfoil=tabulated),
        ],
    )
    with pytest.raises(ValueError, match="WingTab"):
        build_case(Aircraft(name="a", surfaces=[surf]), SolverSettings())
    cambered = LinearAirfoil(Cm0=0.05)
    surf2 = vt.LiftingSurface(
        name="WingCm",
        semi_span=4.0,
        sections=[
            vt.WingSection(0.0, 1.0, airfoil=cambered),
            vt.WingSection(1.0, 1.0, airfoil=cambered),
        ],
    )
    with pytest.raises(ValueError, match="WingCm"):
        build_case(Aircraft(name="a", surfaces=[surf2]), SolverSettings())
    with pytest.raises(ValueError, match="Cm0"):
        build_case(Aircraft(name="a", surfaces=[surf2]), SolverSettings())
    case = build_case(Aircraft(name="a", surfaces=[surf2]), SolverSettings(),
                      allow_cm0=True)
    assert any("Cm0" in note for note in case.notes)


def test_writer_ground_effect_rotation():
    """Rotated leading edges equal rotation about ref; Zsym = Zref - h."""
    ac = build_rect()
    ac.ref_point = np.array([2.0, 0.0, 0.5])
    alpha_deg, h = 5.0, 1.0
    case = build_case(ac, SolverSettings(n_panels=10, n_chord=4),
                      alpha_deg=alpha_deg, ground_h=h)
    assert case.ground
    assert case.run_alpha_deg == 0.0
    assert case.zsym == pytest.approx(0.5 - h)
    header = case.avl_text.splitlines()
    assert header[2].split()[:2] == ["0", "1"]
    assert float(header[2].split()[2]) == pytest.approx(0.5 - h)
    secs = _sections(case.avl_text)
    angle = np.radians(alpha_deg)
    ca, sa = math.cos(angle), math.sin(angle)
    ref = np.array([2.0, 0.0, 0.5])
    for (x, y, z, _chord, ainc), (lx, ly, lz) in zip(
        secs, [(0.0, 0.0, 0.0), (0.0, 4.0, 0.0)]
    ):
        dx, dz = lx - ref[0], lz - ref[2]
        assert abs(x - (ref[0] + dx * ca + dz * sa)) < 1e-12
        assert abs(y - ly) < 1e-12
        assert abs(z - (ref[2] - dx * sa + dz * ca)) < 1e-12
        assert abs(ainc - alpha_deg) < 1e-9


def test_parsers_on_stored_output():
    """Parse the stored AVL files; check numbers read from the text."""
    ft = parse_ft((DATA / "rect_ft.txt").read_text(encoding="utf-8"))
    st = parse_st((DATA / "rect_st.txt").read_text(encoding="utf-8"))
    assert ft["Alpha"] == pytest.approx(4.0)
    assert ft["CLtot"] == pytest.approx(0.31949)
    assert ft["CDff"] == pytest.approx(0.0041856)
    assert ft["e"] == pytest.approx(0.9721)
    assert ft["Cmtot"] == pytest.approx(-0.07738)
    assert ft["Sref"] == pytest.approx(8.0)
    assert st["CLa"] == pytest.approx(4.560632)
    assert st["Cma"] == pytest.approx(-1.101173)
    assert st["CLq"] == pytest.approx(6.942764)
    assert st["Cmq"] == pytest.approx(-2.391322)
    assert st["Clp"] == pytest.approx(-0.513857)
    assert st["Xnp"] == pytest.approx(0.241452)


def test_parser_refuses_truncated_output(tmp_path):
    """A cut file gives an error, never zeros."""
    full = (DATA / "rect_st.txt").read_text(encoding="utf-8")
    cut = tmp_path / "cut.txt"
    cut.write_text(full[: len(full) // 2], encoding="utf-8")
    with pytest.raises(ValueError):
        parse_st(cut.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        parse_ft("")
    with pytest.raises(ValueError):
        parse_ft(full[:200])


@pytest.mark.parametrize("name, label, bad", [
    ("rect_ft.txt", "CLtot", "1.234E-"),
    ("rect_ft.txt", "CLtot", "1.234E"),
    ("rect_st.txt", "CLa", "2.345E+"),
    ("rect_st.txt", "CLa", "2.345x"),
])
def test_parser_refuses_an_incomplete_number(name, label, bad):
    """Regression: a truncated exponent was read as its mantissa (1.234E- as 1.234)."""
    import re

    text = (DATA / name).read_text(encoding="utf-8")
    corrupt, n = re.subn(label + r"(\s*=\s*)\S+", lambda m: label + m.group(1) + bad, text, count=1)
    assert n == 1
    parse = parse_ft if name.endswith("ft.txt") else parse_st
    with pytest.raises(ValueError, match=label):
        parse(corrupt)


def test_out_dir_inside_repository_is_refused(tmp_path):
    """An output folder inside the repository is refused before writing."""
    with pytest.raises(ValueError, match="inside the repository"):
        refuse_inside_repository(ROOT / "tmp_avl_refuse_check")
    with pytest.raises(ValueError, match="inside the repository"):
        refuse_inside_repository(Path("validation") / "tmp_avl_refuse_check")
    dummy = tmp_path / "avl.exe"
    dummy.write_text("not a program", encoding="utf-8")
    target = ROOT / "tmp_avl_refuse_check"
    assert main(["--avl", str(dummy), "--out", str(target)]) == 2
    assert not target.exists()


# --------------------------------------------------------------------------
# With AVL
# --------------------------------------------------------------------------

def test_avl_runs_rectangular_wing(tmp_path):
    """One run: CL at alpha 4 deg within 2 % of Ventorum VLM, body wake."""
    exe = _avl_exe()
    ac = build_rect()
    mesh = 20
    settings = SolverSettings(solver_type="vlm", n_panels=mesh, n_chord=4)
    case = build_case(ac, settings, alpha_deg=4.0)
    result = run_case(exe, case, tmp_path / "run")
    assert result.ok, f"AVL run failed: {result.error}"
    cl_avl = result.forces["CLtot"]
    totals = vt.analyze(
        ac,
        condition=vt.FlightCondition(alpha=np.radians(4.0)),
        settings=SolverSettings(solver_type="vlm", n_panels=mesh, n_chord=4,
                                wake_alignment="body"),
    ).totals
    assert abs(cl_avl - totals.CL) / abs(totals.CL) < 0.02


def test_sideslip_sign_agrees(tmp_path):
    """Wing with dihedral at beta = +2 deg: same Cl sign in AVL and Ventorum."""
    exe = _avl_exe()
    ac = build_dihedral()
    case = build_case(ac, SolverSettings(n_panels=20, n_chord=4),
                      alpha_deg=4.0, beta_deg=2.0)
    result = run_case(exe, case, tmp_path / "run")
    assert result.ok, f"AVL run failed: {result.error}"
    cl_avl = result.forces["Cltot"]
    totals = vt.analyze(
        ac,
        condition=vt.FlightCondition(alpha=np.radians(4.0), beta=np.radians(2.0)),
        settings=SolverSettings(solver_type="vlm", n_panels=20, n_chord=4,
                                wake_alignment="body"),
    ).totals
    assert cl_avl != 0.0 and totals.Cl != 0.0
    assert math.copysign(1.0, cl_avl) == math.copysign(1.0, totals.Cl)


def test_failed_run_is_reported(tmp_path):
    """A wrong path or a broken input gives a failed row, not zeros."""
    ac = build_rect()
    case = build_case(ac, SolverSettings(n_panels=20, n_chord=4), alpha_deg=4.0)
    bad = run_case(tmp_path / "no_such_avl.exe", case, tmp_path / "bad_path")
    assert not bad.ok
    assert bad.forces is None and bad.stabderivs is None
    assert bad.error is not None
    exe = _avl_exe()
    broken = run_case(exe, AvlCase(avl_text="this is not a valid geometry file\n"),
                      tmp_path / "broken", timeout=30.0)
    assert not broken.ok
    assert broken.forces is None and broken.stabderivs is None
    assert broken.error is not None


# --------------------------------------------------------------------------
# Regression tests of the review of the harness
# --------------------------------------------------------------------------

def _fake_parsed(**values: float) -> dict[str, float]:
    """Parsed AVL FT plus ST dict with every key at 0 except *values*."""
    keys = list(parse_st((DATA / "rect_st.txt").read_text(encoding="utf-8")))
    out = {key: 0.0 for key in keys}
    out.update(values)
    return out


def _mirror_aircraft() -> Aircraft:
    """Wing plus an off-plane surface and its mirror copy."""
    wing = vt.LiftingSurface(
        name="Wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
    )
    pod = vt.LiftingSurface(
        name="Pod", semi_span=1.0, is_symmetric=False,
        position=np.array([2.0, 1.0, 0.0]),
        sections=[vt.WingSection(0.0, 0.5), vt.WingSection(1.0, 0.4)],
    )
    return Aircraft(name="mirror", surfaces=[wing, pod, pod.mirrored()])


def _surface_blocks(text: str) -> dict[str, list[str]]:
    """Split the .avl text into the lines of each SURFACE, by name."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == "SURFACE"]
    out = {}
    for k, i in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        out[lines[i + 1].strip()] = lines[i:end]
    return out


def test_check_parsed_refuses_wrong_angles():
    """Alpha and Beta of the file must equal the requested angles."""
    ft = parse_ft((DATA / "rect_ft.txt").read_text(encoding="utf-8"))
    check_parsed(ft, AvlCase(avl_text="", run_alpha_deg=4.0, run_beta_deg=0.0))
    check_parsed(ft, AvlCase(avl_text="", run_alpha_deg=4.00005, run_beta_deg=0.0))
    with pytest.raises(ValueError, match="Alpha"):
        check_parsed(ft, AvlCase(avl_text="", run_alpha_deg=8.0, run_beta_deg=0.0))
    with pytest.raises(ValueError, match="Beta"):
        check_parsed(ft, AvlCase(avl_text="", run_alpha_deg=4.0, run_beta_deg=1.0))


def test_check_parsed_refuses_mesh_count_mismatch():
    """The FT header counts must equal the counts that the writer expects."""
    ft = parse_ft((DATA / "rect_ft.txt").read_text(encoding="utf-8"))
    assert (ft["n_surfaces"], ft["n_strips"], ft["n_vortices"]) == (2, 40, 160)
    case = build_case(build_rect(), SolverSettings(solver_type="vlm", n_panels=20, n_chord=4),
                      alpha_deg=4.0)
    assert (case.n_surfaces, case.n_strips, case.n_vortices) == (2, 40, 160)
    check_parsed(ft, case)
    clamped = build_case(build_rect(), SolverSettings(solver_type="vlm", n_panels=20, n_chord=5),
                         alpha_deg=4.0)
    with pytest.raises(ValueError, match="n_vortices"):
        check_parsed(ft, clamped)
    with pytest.raises(ValueError, match="n_strips"):
        check_parsed(ft, AvlCase(avl_text="", run_alpha_deg=4.0, n_strips=41))


def test_run_case_deletes_stale_output(tmp_path):
    """Old ft.txt and st.txt in the run folder never give a good result.

    A stand-in program (the Python interpreter that runs the case text)
    prints the AVL banner and writes no output files, as AVL does when
    it cancels a write. The old files of an earlier run must be gone.
    """
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "ft.txt").write_text((DATA / "rect_ft.txt").read_text(encoding="utf-8"),
                                   encoding="utf-8")
    (folder / "st.txt").write_text((DATA / "rect_st.txt").read_text(encoding="utf-8"),
                                   encoding="utf-8")
    fake = AvlCase(avl_text="print('Athena Vortex Lattice  Program  Version 3.52')\n",
                   run_alpha_deg=4.0)
    result = run_case(sys.executable, fake, folder, timeout=60.0)
    assert not result.ok
    assert result.forces is None and result.stabderivs is None
    assert "missing" in result.error
    assert not (folder / "ft.txt").exists()


def test_run_case_refuses_output_of_other_angle(tmp_path):
    """An output file with other angles than requested fails the run."""
    ft_text = (DATA / "rect_ft.txt").read_text(encoding="utf-8")
    st_text = (DATA / "rect_st.txt").read_text(encoding="utf-8")
    program = (
        "from pathlib import Path\n"
        "print('Athena Vortex Lattice  Program  Version 3.52')\n"
        f"Path('ft.txt').write_text({ft_text!r})\n"
        f"Path('st.txt').write_text({st_text!r})\n"
    )
    result = run_case(sys.executable, AvlCase(avl_text=program, run_alpha_deg=8.0),
                      tmp_path / "run", timeout=60.0)
    assert not result.ok
    assert "Alpha" in result.error
    good = run_case(sys.executable, AvlCase(avl_text=program, run_alpha_deg=4.0),
                    tmp_path / "run", timeout=60.0)
    assert good.ok, good.error


def test_command_stream_pads_before_quit():
    """The stream has blank lines before QUIT to leave any menu."""
    lines = command_stream(4.0, 0.0).split("\n")
    quit_at = lines.index("QUIT")
    assert lines[quit_at - 1 - QUIT_PADDING: quit_at] == [""] * (QUIT_PADDING + 1)
    assert 3 <= QUIT_PADDING <= 4
    session = session_command_stream([(None, -4.0, 0.0, "ft0.txt", "st0.txt"),
                                      ("c1.avl", 4.0, 0.0, "ft1.txt", "st1.txt")]).split("\n")
    assert session.count("OPER") == 2
    assert session[session.index("LOAD") + 1] == "c1.avl"
    quit_at = session.index("QUIT")
    assert session[quit_at - QUIT_PADDING: quit_at] == [""] * QUIT_PADDING


def test_writer_mirror_copy_spacing_and_component():
    """A mirror copy flips the spacing sign and shares its partner's COMPONENT."""
    case = build_case(_mirror_aircraft(),
                      SolverSettings(n_panels=10, n_chord=4, spacing="half-cosine"))
    blocks = _surface_blocks(case.avl_text)
    pod, mirror, wing = blocks["Pod"], blocks["Pod (mirror)"], blocks["Wing"]
    assert float(pod[2].split()[3]) == -2.0
    assert float(mirror[2].split()[3]) == 2.0
    component = {name: int(b[b.index("COMPONENT") + 1]) for name, b in blocks.items()}
    assert component["Pod"] == component["Pod (mirror)"]
    assert component["Wing"] != component["Pod"]
    assert "YDUPLICATE" not in mirror and "YDUPLICATE" in wing
    secs = _sections("\n".join(mirror))
    assert [s[1] for s in secs] == [-2.0, -1.0]
    assert [s[3] for s in secs] == [0.4, 0.5]
    assert (case.n_surfaces, case.n_strips, case.n_vortices) == (4, 40, 160)


def test_triple_avl_uses_near_field_side_force():
    """CY comes from CYtot (near field), as CL comes from CLtot."""
    parsed = _fake_parsed(CLtot=0.5, CYtot=0.1, CYff=0.2, CDff=0.01)
    triple = _triple_avl(parsed, stability=False)
    assert triple["CY"] == 0.1
    assert triple["CL"] == 0.5


def _fake_solve_avl(fail_at=None):
    """Return a stand-in of compare.solve_avl with linear AVL results."""
    def fake(avl_exe, alpha_deg, beta_deg, base_settings, ac, h, folder, timeout):
        case = build_case(ac, base_settings, alpha_deg=alpha_deg, beta_deg=beta_deg,
                          ground_h=h)
        if fail_at is not None and (alpha_deg, beta_deg) == fail_at:
            return case, AvlRunResult(ok=False, error="stand-in failure")
        parsed = _fake_parsed(
            Alpha=alpha_deg, Beta=beta_deg,
            CLtot=0.1 * alpha_deg, Cmtot=-0.02 * alpha_deg, CYtot=-0.01 * beta_deg,
            Cl_prim=-0.003 * beta_deg, Cn_prim=0.002 * beta_deg,
            CLa=999.0, Cma=-999.0, CYb=999.0, Clb=999.0, Cnb=999.0, Xnp=99.0,
            CLq=2.0, Clp=-0.4,
        )
        return case, AvlRunResult(ok=True, banner="Athena Vortex Lattice Program Version 3.52",
                                  forces=parsed, stabderivs=parsed)
    return fake


def _small_spec(h=None, cd0=0.0):
    """Case spec of a small rectangular wing (fast Ventorum solves)."""
    def build():
        airfoil = LinearAirfoil(Cd0=cd0)
        surf = vt.LiftingSurface(
            name="Wing", semi_span=4.0,
            sections=[vt.WingSection(0.0, 1.0, airfoil=airfoil),
                      vt.WingSection(1.0, 1.0, airfoil=airfoil)],
        )
        return Aircraft(name="small", surfaces=[surf])
    return {"id": "small", "label": "Small wing", "build": build, "h": h}


@pytest.mark.parametrize("h", [None, 1.0])
def test_avl_derivatives_come_from_extra_runs(tmp_path, monkeypatch, h):
    """AVL CL_alpha, Cm_alpha, beta derivatives and xnp use the extra runs.

    The ST table values (999 in the stand-in) stay in the AVL_ST column.
    """
    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl())
    record = compare.run_set(None, _small_spec(h), 6, [4.0], tmp_path, 10.0)
    derivs = record["derivatives"]
    per_deg = 180.0 / math.pi
    assert derivs["avl"]["CL_alpha"] == pytest.approx(0.1 * per_deg)
    assert derivs["avl"]["Cm_alpha"] == pytest.approx(-0.02 * per_deg)
    assert derivs["avl"]["CY_beta"] == pytest.approx(-0.01 * per_deg)
    assert derivs["avl"]["Cl_beta"] == pytest.approx(-0.003 * per_deg)
    assert derivs["avl"]["Cn_beta"] == pytest.approx(0.002 * per_deg)
    assert derivs["avl_st"]["CL_alpha"] == 999.0
    ac = _small_spec(h)["build"]()
    ac.compute_reference_values()
    x_ref = float(ac.moment_reference()[0])
    assert derivs["xnp"]["avl"] == pytest.approx(x_ref + ac.c_ref * 0.2)
    assert derivs["xnp"]["avl_st"] == 99.0
    assert derivs["notes"] == []


def test_failed_extra_run_gives_na_and_note(tmp_path, monkeypatch):
    """A failed extra AVL run is never dropped silently."""
    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl(fail_at=(4.5, 0.0)))
    record = compare.run_set(None, _small_spec(1.0), 6, [4.0], tmp_path, 10.0)
    derivs = record["derivatives"]
    assert derivs["avl"]["CL_alpha"] is None
    assert derivs["avl"]["Cm_alpha"] is None
    assert derivs["xnp"]["avl"] is None
    assert derivs["avl"]["Cl_beta"] is not None
    assert len(derivs["notes"]) == 1
    assert "4.5" in derivs["notes"][0] and "stand-in failure" in derivs["notes"][0]


def test_case_notes_are_kept_in_rows(tmp_path):
    """The notes of the AVL writer reach each row and the set record."""
    record = compare.run_set(tmp_path / "no_such_avl.exe", _small_spec(cd0=0.01), 6,
                             [4.0], tmp_path, 10.0)
    row = record["rows"][0]
    assert any("Cd0" in note for note in row["notes"])
    assert any("Cd0" in note for note in record["notes"])
    assert row["avl"] is None and "avl_error" in row


def _fake_timing() -> dict:
    """Timing record with fixed values for the report test."""
    return {
        "avl_native_s": [1.0], "avl_native_median_s": 1.0,
        "avl_session_s": [0.5], "avl_session_median_s": 0.5,
        "avl_enhanced_s": [0.2], "avl_enhanced_median_s": 0.2,
        "ventorum_cpu_s": [0.1], "ventorum_cpu_median_s": 0.1,
        "ventorum_auto_s": [0.1], "ventorum_auto_median_s": 0.1,
        "avl_failed_runs": {"avl_native": 0, "avl_enhanced": 0, "avl_session": 0},
        "workers": 2, "repeats": 1,
    }


def _comparison_text(record):
    """Render one record with fixed metadata and no timing run."""
    meta = {"date": "d", "ventorum_version": "v", "git_commit": "c", "avl_banner": "b",
            "cpu_cores": 2, "workers": 2}
    return compare.write_markdown(meta, [dict(record, timing=_fake_timing())])


@pytest.mark.parametrize("h", [None, 0.5])
def test_rate_comparison_uses_stability_axes_and_the_base_condition(tmp_path, monkeypatch, h):
    """Check both wake columns against the rate solver and the AVL ST table."""
    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl())
    spec = _small_spec(h)
    record = compare.run_set(None, spec, 6, [-4.0, 4.0], tmp_path, 10.0)
    derivs = record["derivatives"]
    text = _comparison_text(record)
    assert "not available yet" not in text
    assert "stability axes" in text and "p b/(2V)" in text
    assert derivs["avl_rates"]["CLq"] == 2.0
    for wake in ("body", "freestream"):
        rates = derivs[f"ventorum_{wake}_rates"]
        if h is not None and wake == "body":
            assert rates is None
            continue
        cond = vt.FlightCondition(V_inf=compare.V_INF, alpha=np.radians(4.0), h=h)
        settings = compare.ventorum_settings(6, wake)
        expected = vt.rate_derivatives(spec["build"](), cond, settings, axes="stability")
        assert set(rates) == set(compare.RATE_VARS)
        for key, value in expected.derivatives.items():
            assert rates[key.replace("_", "")] == pytest.approx(value, rel=1e-12, abs=1e-14)
    for name in compare.RATE_VARS:
        row = next(line for line in text.splitlines() if line.startswith(f"| {name} |"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        avl = derivs["avl_rates"][name]
        assert float(cells[3]) == avl
        for i, wake in enumerate(("body", "freestream"), start=1):
            rates = derivs[f"ventorum_{wake}_rates"]
            if rates is None:
                assert cells[i] == cells[i + 3] == "n/a"
            else:
                assert float(cells[i]) == pytest.approx(rates[name], rel=0, abs=5e-7)
                assert float(cells[i + 3]) == pytest.approx(rates[name] - avl, rel=0, abs=5e-7)


def test_rate_comparison_reports_failures_separately(tmp_path, monkeypatch):
    """Failed rate solves leave the other wake and the static results intact."""
    real = vt.rate_derivatives

    def broken(ac, condition, settings, **kwargs):
        if settings.wake_alignment == "body":
            raise RuntimeError("rate solver failure")
        return real(ac, condition, settings, **kwargs)

    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl(fail_at=(4.0, 0.0)))
    monkeypatch.setattr(vt, "rate_derivatives", broken)
    record = compare.run_set(None, _small_spec(), 6, [4.0], tmp_path, 10.0)
    derivs = record["derivatives"]
    assert derivs["ventorum_body"] is not None and derivs["ventorum_body_rates"] is None
    assert derivs["avl_rates"] is None
    text = _comparison_text(record)
    assert "rate solver failure" in text
    rate = derivs["ventorum_freestream_rates"]["Clp"]
    assert f"| Clp | failed | {rate:.6f} | failed | n/a | n/a |" in text


def test_rate_comparison_without_a_base_row(tmp_path, monkeypatch):
    """An omitted AVL base angle gives no comparison for that angle."""
    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl())
    record = compare.run_set(None, _small_spec(), 6, [2.0], tmp_path, 10.0)
    assert record["derivatives"]["avl_rates"] is None
    assert "the sweep has no alpha = 4 deg row" in _comparison_text(record)


def test_failed_ventorum_solve_reads_failed(tmp_path, monkeypatch):
    """A failed Ventorum solve prints 'failed'; planned empty cells print 'n/a'."""
    real = compare.solve_ventorum

    def broken(ac, mesh, wake, alpha_deg, beta_deg=0.0, h=None):
        if wake == "freestream":
            raise RuntimeError("stand-in solver failure")
        return real(ac, mesh, wake, alpha_deg, beta_deg, h)

    monkeypatch.setattr(compare, "solve_avl", _fake_solve_avl())
    monkeypatch.setattr(compare, "solve_ventorum", broken)
    record = compare.run_set(None, _small_spec(1.0), 6, [4.0], tmp_path, 10.0)
    record["timing"] = _fake_timing()
    meta = {"date": "d", "ventorum_version": "v", "git_commit": "c", "avl_banner": "b",
            "cpu_cores": 2, "workers": 2}
    text = compare.write_markdown(meta, [record])
    cl_line = next(line for line in text.splitlines() if line.startswith("| 4.00 | CL |"))
    cells = [c.strip() for c in cl_line.strip("|").split("|")]
    assert cells[2] == "n/a"      # body wake in ground effect: empty by plan
    assert cells[3] == "failed"   # free-stream solve failed
    assert "stand-in solver failure" in text
    assert "AVL, one session" in text
    assert "chord" in text.lower() and "1e-5" in text


def test_time_device_sweep_warms_up(monkeypatch):
    """One untimed warm-up sweep runs before the timed repeats."""
    calls = []

    def fake_sweep(ac, mesh, h, angles):
        calls.append(1)
        return 0.01 * len(calls)

    monkeypatch.setattr(compare, "_ventorum_sweep_once", fake_sweep)
    _median, samples = compare.time_device_sweep(build_rect(), 6, None, [4.0], "cpu", 2)
    assert len(calls) == 3
    assert samples == [0.02, 0.03]


def test_avl_stale_folder_gives_new_values(tmp_path):
    """Two runs in one folder (alpha 4 then 8) give the alpha 8 values."""
    exe = _avl_exe()
    settings = SolverSettings(solver_type="vlm", n_panels=20, n_chord=4)
    first = run_case(exe, build_case(build_rect(), settings, alpha_deg=4.0), tmp_path / "run")
    second = run_case(exe, build_case(build_rect(), settings, alpha_deg=8.0), tmp_path / "run")
    assert first.ok and second.ok, (first.error, second.error)
    assert second.forces["Alpha"] == pytest.approx(8.0)
    assert second.stabderivs["Alpha"] == pytest.approx(8.0)
    assert second.forces["CLtot"] > first.forces["CLtot"] + 0.1


def test_avl_session_equals_single_runs(tmp_path):
    """One AVL session gives the same values as one process per angle."""
    exe = _avl_exe()
    settings = SolverSettings(solver_type="vlm", n_panels=20, n_chord=4)
    for h in (None, 1.0):
        cases = [build_case(build_rect(), settings, alpha_deg=a, ground_h=h)
                 for a in (-4.0, 4.0, 10.0)]
        session = run_session(exe, cases, tmp_path / f"session_{h}")
        for k, case in enumerate(cases):
            single = run_case(exe, case, tmp_path / f"single_{h}_{k}")
            assert session[k].ok and single.ok, (session[k].error, single.error)
            for key in ("CLtot", "CDff", "Cmtot", "CYtot"):
                assert session[k].forces[key] == single.forces[key]


def test_avl_mirror_copy_equals_yduplicate(tmp_path):
    """A written mirror copy gives the AVL result of the YDUPLICATE image."""
    exe = _avl_exe()
    settings = SolverSettings(solver_type="vlm", n_panels=10, n_chord=4,
                              spacing="half-cosine")
    mirror_case = build_case(_mirror_aircraft(), settings, alpha_deg=4.0)
    lines = mirror_case.avl_text.splitlines()
    cut = lines.index("Pod (mirror)") - 1
    lines = lines[:cut]
    comp_at = lines.index("COMPONENT", lines.index("Pod"))
    lines[comp_at + 2:comp_at + 2] = ["YDUPLICATE", "0.0"]
    dup_case = AvlCase(avl_text="\n".join(lines) + "\n", run_alpha_deg=4.0,
                       n_surfaces=4, n_strips=40, n_vortices=160)
    res_m = run_case(exe, mirror_case, tmp_path / "mirror")
    res_d = run_case(exe, dup_case, tmp_path / "dup")
    assert res_m.ok and res_d.ok, (res_m.error, res_d.error)
    for key in ("CLtot", "CDff", "Cmtot", "Cltot", "Cntot", "CYtot"):
        assert res_m.forces[key] == pytest.approx(res_d.forces[key], abs=2e-5), key


def test_writer_ground_pitch_incidence_follows_the_local_dihedral():
    """In ground effect a vertical fin gets no pitch incidence; a dihedral wing gets alpha cos(dihedral)."""
    from ventorum.core.datatypes import LiftingSurface, WingSection

    dihedral = np.radians(20.0)
    wing = LiftingSurface(name="wing", semi_span=4.0, dihedral=dihedral,
                          sections=[WingSection(0.0, 1.0), WingSection(1.0, 1.0)])
    fin = LiftingSurface(name="fin", semi_span=1.0, is_symmetric=False, dihedral=np.pi / 2,
                         position=np.array([3.0, 0.0, 0.0]),
                         sections=[WingSection(0.0, 0.8), WingSection(1.0, 0.6)])
    alpha_deg = 4.0
    case = build_case(Aircraft(name="a", surfaces=[wing, fin]), SolverSettings(n_panels=8, n_chord=4),
                      alpha_deg=alpha_deg, ground_h=2.0)
    secs = _sections(case.avl_text)
    assert len(secs) == 4
    for _x, _y, _z, _chord, ainc in secs[:2]:
        assert ainc == pytest.approx(alpha_deg * np.cos(dihedral), abs=1e-6)
    for _x, _y, _z, _chord, ainc in secs[2:]:
        assert ainc == pytest.approx(0.0, abs=1e-9)
