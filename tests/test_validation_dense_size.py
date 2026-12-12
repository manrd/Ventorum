"""Check solver memory limits with small meshes and a fixed byte budget."""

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
    """Include the tip, added control stations and the actual number of halves."""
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
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * n**2)
    assert solve().converged
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * n**2 - 1)
    monkeypatch.setattr(panel3d.PanelMethodSolver, "_resolve_backend", lambda *a: pytest.fail("late size check"))
    with pytest.raises(vt.InputError, match=f"{n} panels.*bytes"):
        solve()


def test_panel_limit_before_large_mesh(monkeypatch):
    """Refuse an oversized surface before the mesh builder allocates its arrays."""
    wing = _wing()
    wing.n_panels = 20
    st = vt.SolverSettings(n_panels=4, n_chord=8, panel_cache=False)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * 300**2)
    monkeypatch.setattr(panel3d, "mesh_lifting_surface", lambda *a, **kw: pytest.fail("late size check"))
    with pytest.raises(vt.InputError, match="panels.*bytes"):
        panel3d.PanelMethodSolver().solve(wing, vt.FlightCondition(), st)


def test_panel_limit_includes_both_sides_and_tip(monkeypatch):
    """The smallest symmetric mesh has an upper side, a lower side and a tip."""
    st = vt.SolverSettings(solver_type="3dp", n_panels=8, n_chord=6)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * (17 * 6)**2 - 1)
    with pytest.raises(vt.InputError, match="panels.*bytes"):
        vt.analyze(_wing(), vt.FlightCondition(), st)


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
    """Count the two halves of a wing and the single side of a fin."""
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
    monkeypatch.setattr(lattice, "_build_lattice", lambda *a, **kw: pytest.fail("late size check"))
    with pytest.raises(vt.InputError, match=f"{n} panels.*bytes"):
        vt.analyze(ac, vt.FlightCondition(), st)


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
    n = 8
    q = 8 * n
    size = 8 * (3 * q**2 + q * n + n**2)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: size)
    validation._check_fourier_size(n)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: size - 1)
    with pytest.raises(vt.InputError, match=f"Fourier.*{size} bytes"):
        validation._check_fourier_size(n)


@pytest.mark.parametrize("override", [False, True])
def test_fourier_quadrature_and_tables(monkeypatch, override):
    """Check the quadrature work matrices and the sine tables before set-up."""
    n = 16
    wing = _wing()
    for section in wing.sections:
        section.shape = None
    if override:
        wing.n_panels = n
    st = vt.SolverSettings(solver_type="fourier", n_panels=4 if override else n)
    q = 8 * n
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * (2 * q**2 + q * n - 1))
    monkeypatch.setattr(fourier, "_fourier_basis", lambda *a: pytest.fail("late size check"))
    with pytest.raises(vt.InputError, match="Fourier.*bytes.*limit"):
        vt.analyze(wing, vt.FlightCondition(), st)


@pytest.mark.parametrize("shape,count", [(None, DEFAULT_N_CHORD), ("0012", CONTROL_MIN_AUTO_N_CHORD)])
def test_free_air_lattice_uses_default_count(monkeypatch, shape, count):
    """The budget fits the automatic count for this surface exactly."""
    wing = _wing()
    for sec in wing.sections:
        sec.shape = shape
    st = vt.SolverSettings(solver_type="lattice", n_panels=8)
    limit = 8 * (2 * st.n_panels * count)**2
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit)
    result = vt.analyze(wing, vt.FlightCondition(alpha=0.05), st)
    assert np.isfinite(result.totals.CL)
    assert result.details["lattice"].n_chord == count
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit - 1)
    with pytest.raises(vt.InputError, match="panels.*bytes"):
        vt.analyze(wing, vt.FlightCondition(alpha=0.05), st)


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("shape,floor,h", [(None, DEFAULT_N_CHORD, 0.15), ("0012", CONTROL_MIN_AUTO_N_CHORD, 0.055)])
def test_automatic_ground_count_checks_the_real_lattice(monkeypatch, cached, shape, floor, h):
    """The size check includes the increase in chordwise count near the ground.

    Regression: an automatic chordwise count raised near the ground (up to
    MAX_AUTO_N_CHORD) passed the settings check and nothing checked the
    real lattice before the dense influence matrix was assembled.
    """
    st = vt.SolverSettings(solver_type="vlm", n_panels=8)
    condition = vt.FlightCondition(alpha=0.05, h=h)
    wing = _wing()
    for sec in wing.sections:
        sec.shape = shape
    lattice = vt.analyze(wing, condition, st).details["lattice"]
    n_real = lattice.n_panels
    assert lattice.n_chord > DEFAULT_N_CHORD
    assert lattice.n_chord > floor
    if not cached:
        lattice_cache.clear()
    # The budget fits the free-air count only.
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 8 * (2 * st.n_panels * floor) ** 2)
    with pytest.raises(vt.InputError, match=f"{n_real} panels.*bytes"):
        vt.analyze(wing, condition, st)
    # A fresh build must fail before the cache can admit the oversized lattice.
    assert any(lat.n_panels == n_real for lat in lattice_cache.entries()) is cached
