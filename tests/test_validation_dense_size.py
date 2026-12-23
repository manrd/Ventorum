"""Check solver memory limits with small meshes and a fixed byte budget.

A case above the limit gives a warning and is solved (owner decision:
warn and solve when memory is short).
"""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.geometry import lattice_cache
from ventorum.solvers import fourier, panel3d
from ventorum.solvers.lattice_base import CONTROL_MIN_AUTO_N_CHORD, DEFAULT_N_CHORD
from ventorum.utils import validation


def _wing():
    return vt.LiftingSurface(
        semi_span=3.0, sections=[vt.WingSection(0, 1.0, shape="0012"), vt.WingSection(1, 1.0, shape="0012")],
    )


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("half", [False, True])
def test_panel_limit_counts_built_mesh(monkeypatch, direct, half):
    """Include the tip, added control stations and the actual number of halves.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): above the limit the solve gives a warning and continues.
    """
    wing = _wing()
    wing.n_panels = 6
    wing.controls = [vt.ControlSurface(eta_start=0.2, eta_end=0.8, hinge_x_c=0.7, deflection=0.1)]
    st = vt.SolverSettings(n_panels=4, n_chord=6, use_symmetry=half, panel_backend="numpy")
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)

    def solve():
        if direct:
            return panel3d.PanelMethodSolver().solve(wing, condition, st)
        return vt.analyze(wing, condition, st, solver="panel3d")

    n = len(solve().details["mesh"].panels)
    assert n > (2 * wing.n_panels + 1) * st.n_chord * (1 if half else 2)
    work = validation.dense_work_bytes(n, "panel3d")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work)
    assert solve().converged
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work - 1)
    with pytest.warns(RuntimeWarning, match=f"{n} unknowns.*bytes"):
        assert solve().converged


def test_panel_limit_before_large_mesh(monkeypatch):
    """Warn about an oversized surface before the mesh builder allocates its arrays.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the surface is not refused.
    """
    wing = _wing()
    wing.n_panels = 20
    st = vt.SolverSettings(n_panels=4, n_chord=8, panel_cache=False)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * 300**2)
    real = panel3d.mesh_lifting_surface
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def checked_mesh(*a, **k):
            assert any("unknowns" in str(w.message) for w in caught), "late size check"
            return real(*a, **k)

        monkeypatch.setattr(panel3d, "mesh_lifting_surface", checked_mesh)
        assert panel3d.PanelMethodSolver().solve(wing, vt.FlightCondition(), st).converged


def test_panel_limit_includes_both_sides_and_tip(monkeypatch):
    """The smallest symmetric mesh has an upper side, a lower side and a tip.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the warning names the complete mesh, and the solve continues.
    """
    st = vt.SolverSettings(solver_type="3dp", n_panels=8, n_chord=6)
    monkeypatch.setattr(validation, "_dense_matrix_limit",
                        lambda: validation.dense_work_bytes(17 * 6, "panel3d") - 1)
    with pytest.warns(RuntimeWarning, match=f"{17 * 6} unknowns.*bytes"):
        assert vt.analyze(_wing(), vt.FlightCondition(), st).converged


@pytest.mark.parametrize("solver", ["panel3d", "fourier", "direct_fourier", "vlm", "linear", "nonlinear"])
def test_small_surface_count_overrides_large_default(monkeypatch, solver):
    wing = _wing()
    wing.n_panels = 4
    st = vt.SolverSettings(n_panels=200, n_chord=6, panel_backend="numpy")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * 100**2)
    if solver == "direct_fourier":
        result = fourier.FourierSolver().solve(wing, vt.FlightCondition(alpha=0.05), st)
    else:
        result = vt.analyze(wing, vt.FlightCondition(alpha=0.05), st, solver=solver)
    assert result.converged and np.isfinite(result.totals.CL)


def test_lattice_checks_overrides_before_build(monkeypatch):
    """Count the two halves of a wing and the single side of a fin.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the lattice is not refused.
    """
    from ventorum.geometry import lattice

    wing, fin = _wing(), _wing()
    wing.n_panels = 6
    fin.name = "fin"
    fin.n_panels = 5
    fin.is_symmetric = False
    fin.dihedral = np.pi / 2
    fin.position = np.array([4.0, 0.0, 0.0])
    ac = vt.Aircraft(surfaces=[wing, fin])
    st = vt.SolverSettings(n_panels=4, n_chord=3)
    n = (2 * wing.n_panels + fin.n_panels) * st.n_chord
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * n**2 - 1)
    real = lattice._build_lattice
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def checked_build(*a, **k):
            assert any(f"{n} panels" in str(w.message) for w in caught), "late size check"
            return real(*a, **k)

        monkeypatch.setattr(lattice, "_build_lattice", checked_build)
        assert vt.analyze(ac, vt.FlightCondition(), st).converged


def test_direct_panel_count_can_come_from_each_surface():
    wing = _wing()
    wing.n_panels = 4
    st = vt.SolverSettings(n_panels=None, n_chord=6, panel_backend="numpy")
    solver = panel3d.PanelMethodSolver()
    fc = vt.FlightCondition(alpha=0.05)
    explicit = solver.solve(wing, fc, vt.SolverSettings(n_panels=4, n_chord=6, panel_backend="numpy"))
    assert solver.solve(wing, fc, st).totals.CL == pytest.approx(explicit.totals.CL, rel=1e-12, abs=1e-14)
    wing.n_panels = None
    with pytest.raises(vt.InputError, match="n_panels"):
        solver.solve(wing, fc, st)


def test_fourier_eigenvalue_workspace(monkeypatch):
    """The Fourier set-up above the limit warns with its size.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the set-up is not refused.
    """
    n = 8
    q = 8 * n
    size = 8 * (3 * q**2 + q * n + n**2)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: size)
    validation._check_fourier_size(n)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: size - 1)
    with pytest.warns(RuntimeWarning, match=f"Fourier.*{size} bytes"):
        validation._check_fourier_size(n)


@pytest.mark.parametrize("override", [False, True])
def test_fourier_quadrature_and_tables(monkeypatch, override):
    """Warn about the quadrature work matrices and sine tables before set-up.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the set-up is not refused.
    """
    n = 16
    wing = _wing()
    for section in wing.sections:
        section.shape = None
    if override:
        wing.n_panels = n
    st = vt.SolverSettings(solver_type="fourier", n_panels=4 if override else n)
    q = 8 * n
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * (2 * q**2 + q * n - 1))
    real = fourier._fourier_basis
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def checked_basis(*a, **k):
            assert any("Fourier" in str(w.message) for w in caught), "late size check"
            return real(*a, **k)

        monkeypatch.setattr(fourier, "_fourier_basis", checked_basis)
        assert vt.analyze(wing, vt.FlightCondition(), st).converged


@pytest.mark.parametrize("shape,count", [(None, DEFAULT_N_CHORD), ("0012", CONTROL_MIN_AUTO_N_CHORD)])
def test_free_air_lattice_uses_default_count(monkeypatch, shape, count):
    """The budget fits the automatic count for this surface exactly.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): one byte less gives a warning, and the solve keeps the count.
    """
    wing = _wing()
    for sec in wing.sections:
        sec.shape = shape
    st = vt.SolverSettings(solver_type="lattice", n_panels=8)
    # The symmetric case folds the panels: the solve has half of them.
    limit = validation.dense_work_bytes(st.n_panels * count, "vlm")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit)
    result = vt.analyze(wing, vt.FlightCondition(alpha=0.05), st)
    assert np.isfinite(result.totals.CL)
    assert result.details["lattice"].n_chord == count
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit - 1)
    with pytest.warns(RuntimeWarning, match=f"{st.n_panels * count} unknowns.*bytes"):
        result = vt.analyze(wing, vt.FlightCondition(alpha=0.05), st)
    assert np.isfinite(result.totals.CL)
    assert result.details["lattice"].n_chord == count


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("shape,floor,h", [(None, DEFAULT_N_CHORD, 0.15), ("0012", CONTROL_MIN_AUTO_N_CHORD, 0.055)])
def test_automatic_ground_count_checks_the_real_lattice(monkeypatch, cached, shape, floor, h):
    """The size check includes the increase in chordwise count near the ground.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the warning names the real lattice, and the solve continues.

    Regression: an automatic chordwise count raised near the ground (up to
    MAX_AUTO_N_CHORD) passed the settings check and nothing checked the
    real lattice before the dense influence matrix was assembled.
    """
    from ventorum.solvers.core import _unknown_map

    st = vt.SolverSettings(solver_type="vlm", n_panels=8)
    condition = vt.FlightCondition(alpha=0.05, h=h)
    free = vt.FlightCondition(alpha=0.05)
    wing = _wing()
    for sec in wing.sections:
        sec.shape = shape
    free_lattice = vt.analyze(wing, free, st).details["lattice"]
    lattice = vt.analyze(wing, condition, st).details["lattice"]
    n_real = lattice.n_panels
    assert lattice.n_chord > DEFAULT_N_CHORD
    assert lattice.n_chord > floor
    n_unknowns = _unknown_map(lattice, condition, None, True).n
    if not cached:
        lattice_cache.clear()
    # The budget fits the free-air solve only.
    n_free = _unknown_map(free_lattice, free, None, True).n
    monkeypatch.setattr(validation, "_dense_matrix_limit",
                        lambda: validation.dense_work_bytes(n_free, "vlm"))
    with pytest.warns(RuntimeWarning, match=f"{n_unknowns} unknowns.*bytes"):
        vt.analyze(wing, condition, st)
    assert any(lat.n_panels == n_real for lat in lattice_cache.entries())
