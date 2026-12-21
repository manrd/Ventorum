"""Check that the common direction at a joint of three branches does not depend on the surface order."""

import itertools
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice

_NAMES = ("CL", "CDi", "CY", "Cl", "Cm", "Cn")


@pytest.fixture
def float64():
    precision = gpu._precision
    gpu.set_precision("float64")
    try:
        yield
    finally:
        gpu.set_precision(precision)


def _section(eta, chord, shape):
    polar = vt.LinearAirfoil(alpha_L0={"4412": -0.07, "2412": -0.035, "0012": 0.}[shape])
    return vt.WingSection(eta, chord, shape=shape, airfoil=polar)


def _y_joint(upper_deg, lower_deg):
    """Return the parts of a cambered wing with an upper and a lower winglet at each tip [deg].

    Each part is a list of surfaces that stays together (a mirrored pair).
    """
    main = vt.LiftingSurface("Wing", semi_span=4., sections=[_section(0., 1.5, "4412"),
                                                             _section(1., 0.6, "4412")])
    parts = [[main]]
    for name, angle in (("Winglet", upper_deg), ("Lower", lower_deg)):
        tip = vt.LiftingSurface(name, semi_span=0.8, is_symmetric=False, dihedral=np.radians(angle),
                                position=np.array([0., 4., 0.]),
                                sections=[_section(0., 0.6, "2412"), _section(1., 0.3, "2412")])
        parts.append([tip, tip.mirrored()])
    return parts


def _wrapped():
    """Return three surfaces at one root with the directions 175, 165 and -165 deg."""
    parts = []
    for name, angle in (("Middle", 175.), ("Upper", 165.), ("Lower", -165.)):
        parts.append([vt.LiftingSurface(
            name=name, semi_span=0.8, is_symmetric=False, position=np.zeros(3),
            dihedral=np.radians(angle), sections=[_section(0., 0.6, "2412"), _section(1., 0.6, "2412")])])
    return parts


def _loads(parts, order, n_panels, alpha_deg):
    ac = vt.Aircraft(surfaces=[s for i in order for s in parts[i]])
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(alpha_deg), beta=np.radians(5.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=4, spacing="cosine")
    t = vt.analyze(ac, cond, st).totals
    return np.array([getattr(t, name) for name in _NAMES])


# Loads of the wrapped joint in the first order (alpha 4 deg, beta 5 deg, 8
# panels). The circular-mean reference keeps them; the values are from this
# Windows build. Other BLAS builds give different last bits (Linux CI:
# CL 0.1427984829957399 and 0.14279848299574457, about 4e-15 relative), so
# compare to round-off.
_WRAPPED_LOADS = {
    "CL": 0.14279848299574568,
    "CY": -0.7386641834086664,
}


@pytest.mark.parametrize("case", ["Y100", "Y60", "wrapped"])
def test_joint_loads_do_not_depend_on_surface_order(case, float64):
    """All orders of the surfaces give the same loads to round-off.

    With branches at +100 and -100 deg on a wing, a reference at the first
    branch put the common direction near +120 deg or -120 deg for some
    orders. The circular mean puts it along the wing for all orders.
    """
    if case == "wrapped":
        parts, n, alpha = _wrapped(), 8, 4.
    else:
        angle = 100. if case == "Y100" else 60.
        parts, n, alpha = _y_joint(angle, -angle), 10, 10.
    loads = np.array([_loads(parts, order, n, alpha) for order in itertools.permutations(range(3))])
    np.testing.assert_allclose(loads, np.broadcast_to(loads[0], loads.shape), rtol=1.e-10, atol=1.e-12)
    if case == "wrapped":
        for name, value in _WRAPPED_LOADS.items():
            assert loads[0][_NAMES.index(name)] == pytest.approx(value, rel=1.e-12, abs=1.e-14)


def _fins(dihedrals, shape="2412"):
    """Return separate surfaces from one root at the given dihedral angles [deg]."""
    return vt.Aircraft(surfaces=[
        vt.LiftingSurface(f"F{k}", semi_span=0.8, is_symmetric=False, dihedral=np.radians(d),
                          position=np.zeros(3), sections=[_section(0., 0.6, shape), _section(1., 0.4, shape)])
        for k, d in enumerate(dihedrals)])


@pytest.mark.parametrize("first_deg", [120., 0.])
def test_degenerate_joint_keeps_first_branch_reference(first_deg):
    """Branches 120 deg apart have no mean direction; the common direction is the first branch."""
    from ventorum.geometry.lattice import _NumpyOps, camber_span_field

    angles = np.radians(first_deg + np.array([0., 120., -120.]))
    chord, peak, distance = 0.6, 0.02, 1.e-3
    le, te, frac, folds = [], [], [], []
    for index, angle in enumerate(angles):
        direction = np.array([0., np.cos(angle), np.sin(angle)])
        edge_le = np.array([[0., 0., 0.], distance * direction])
        le.append(edge_le)
        te.append(edge_le + np.array([chord, 0., 0.]))
        frac.append(np.array([0.5]))
        folds.append({"surface": index, "node": 0, "branches": [(0, 0), (1, 0), (2, 0)],
                      "members": [(index, 0, peak)], "prev": None, "next": None})
    s_node, _, _ = camber_span_field(_NumpyOps, le, te, frac, folds)
    for fold in folds:
        assert fold["branch_no_mean"]
        assert fold["branch_turns"] == (0, 0, 0)
    # Unwrapped around the first branch, the mean is the first branch.
    first = np.radians(first_deg)
    for index in range(3):
        np.testing.assert_allclose(s_node[index][0], [0., np.cos(first), np.sin(first)], rtol=0., atol=1.e-14)


def test_branch_turns_below_the_floor_ignore_the_resultant_direction():
    """A resultant below the floor does not select the turns, whatever its direction."""
    from ventorum.geometry.lattice import JOINT_MEAN_RESULTANT_FLOOR, _branch_turns

    eps = 1.e-12
    # The resultant (about eps) points at -90 deg. Turns around that
    # direction would move the branch at +120 deg by one turn.
    lifted = [0., 2. * np.pi / 3. + eps, -2. * np.pi / 3. + eps]
    assert np.hypot(np.sum(np.cos(lifted)), np.sum(np.sin(lifted))) < JOINT_MEAN_RESULTANT_FLOOR
    assert _branch_turns(lifted) == ((0, 0, 0), True)
    # Above the floor the circular mean selects the turns.
    eps = 1.e-3
    lifted = [0., 2. * np.pi / 3. + eps, -2. * np.pi / 3. + eps]
    assert _branch_turns(lifted) == ((0, -1, 0), False)


def _note_count(records):
    return sum("no mean direction" in str(w.message) for w in records)


@pytest.mark.parametrize("dihedrals", [(90., -30., -150.), (0., 90., 180., -90.)])
def test_degenerate_joint_mesh_note(dihedrals):
    """A cambered joint without a mean direction gives one mesh note per solve, also from the cache."""
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(6.), beta=np.radians(4.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="cosine")
    names = ", ".join(f"'F{k}'" for k in range(len(dihedrals)))
    for _ in range(2):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            result = vt.analyze(_fins(dihedrals), cond, st)
        assert _note_count(records) == 1
        notes = [m for m in result.details["lattice"].mesh_warnings if "no mean direction" in m]
        assert len(notes) == 1
        assert names in notes[0]
        assert any("no mean direction" in w for w in result.totals.trust.warnings)


def test_degenerate_joint_without_height_has_no_note():
    """Symmetric sections have no common offset, so the order of the surfaces does not matter."""
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(6.), beta=np.radians(4.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="cosine")
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = vt.analyze(_fins((90., -30., -150.), "0012"), cond, st)
    assert _note_count(records) == 0
    assert not any("no mean direction" in m for m in result.details["lattice"].mesh_warnings)


@pytest.mark.gpu
@pytest.mark.parametrize("dihedrals", [(90., -30., -150.), (0., 90., 180., -90.)])
def test_degenerate_joint_float32_gpu_gradient(dihedrals):
    """The float32 gradient reference uses the whole turns of the float64 production lattice.

    In float32 the resultant of an exactly symmetric joint is at the
    float32 round-off (about 1e-7), above the floor. A reference copy that
    decides again takes another reference than the production lattice,
    and the gradient call stops with a mismatch of the reference copy.
    """
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(6.), beta=np.radians(4.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="cosine")
    outputs = ("CL", "CY")
    old, precision = gpu.get_device(), gpu._precision
    grads = []
    try:
        for device, dtype in (("cpu", "float64"), ("gpu", "float32")):
            gpu.set_device(device)
            gpu.set_precision(dtype)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                jac = vt.gradients(_fins(dihedrals), cond, st, wrt=("planform",), outputs=outputs).jacobian
            grads.append([jac[o]["planform"][f"F{k}"]["dihedral"] for o in outputs for k in range(len(dihedrals))])
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)
    np.testing.assert_allclose(grads[1], grads[0], rtol=1.e-3, atol=1.e-4)


@pytest.mark.parametrize("dihedrals", [(0., 90., 180., -90.)])
def test_degenerate_joint_float32_cpu_reference_reuses_production_nodes(monkeypatch, dihedrals):
    """The float32 reference copy uses the production node values at the base point.

    Emulation of another GPU's float32 rounding: the float32 planform port
    evaluates sin(dihedral) of the 180 deg fin as sin(float32(pi)) =
    -8.74e-8, so its tip z is negative while the production lattice has
    +9.8e-17. The lifted branch angle then crosses the atan2 branch cut
    (-pi against +pi); the stored whole turns are zero at a joint without a
    mean direction, so the arithmetic mean of the branches turns the common
    direction by 90 deg and the forward check fails (CL, CY, Cl; worst
    0.00046, as on the L4 GPU). On the CPU the float32 port has the same
    negative value on this machine; before the fix this call raised
    RuntimeError. After the fix the reference node tensors are the
    production lattice values at the base point and the float32 gradient
    agrees with the float64 gradient. The test also captures the float32
    input tensors of the gradient reference copy and asserts that every
    node tensor equals the production nodes.
    """
    torch = pytest.importorskip("torch")
    from ventorum.sensitivity import adjoint

    captured = []
    real_make = adjoint.make_input_tensors

    def spy(model, base, wrt, device, precision, prep=None, planform_means_at=None):
        tensors = real_make(model, base, wrt, device, precision, prep, planform_means_at)
        if precision == "float32" and "planform" in wrt:
            captured.append((prep, {key: value.detach().clone()
                                    for key, value in tensors.items() if key.startswith("nodes:")}))
        return tensors

    monkeypatch.setattr(adjoint, "make_input_tensors", spy)
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(6.), beta=np.radians(4.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="cosine")
    outputs = ("CL", "CY")
    old_device, old_precision = gpu.get_device(), gpu._precision
    grads = []
    try:
        for dtype in ("float64", "float32"):
            gpu.set_device("cpu")
            gpu.set_precision(dtype)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                jac = vt.gradients(_fins(dihedrals), cond, st, wrt=("planform",), outputs=outputs).jacobian
            grads.append([jac[o]["planform"][f"F{k}"]["dihedral"]
                          for o in outputs for k in range(len(dihedrals))])
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
    np.testing.assert_allclose(grads[1], grads[0], rtol=1.e-3, atol=1.e-4)
    assert len(captured) == 1
    prep, nodes = captured[0]
    for surface in prep["lattice"].surfaces:
        full_le = np.asarray(surface.edge_le_chord if surface.edge_le_chord is not None else surface.edge_le)
        full_te = np.asarray(surface.edge_te_chord if surface.edge_te_chord is not None else surface.edge_te)
        for tag, production in (("le", full_le), ("te", full_te)):
            tensor = nodes[f"nodes:{surface.name}:{tag}"]
            expected = torch.as_tensor(np.ascontiguousarray(production), dtype=tensor.dtype,
                                       device=tensor.device)
            assert torch.equal(tensor, expected), f"{surface.name} {tag}"


def test_y_joint_has_no_degenerate_warning():
    """A wide Y joint has a clear mean direction and builds without the warning."""
    parts = _y_joint(100., -100.)
    ac = vt.Aircraft(surfaces=[s for i in (1, 0, 2) for s in parts[i]])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no mean direction.*")
        lat = lattice.build_lattice(ac, vt.SolverSettings(n_panels=10, spacing="cosine"), n_chord=4)
    # The joint offset points along the wing normal (common direction 0 deg).
    normals = [frame["normal"] for frame in lat.camber_frames]
    np.testing.assert_allclose(normals[2][-1], [0., 0., 1.], atol=1.e-14)


@pytest.mark.slow
def test_wide_y_joint_gradient(float64):
    """The adjoint through a wide Y joint agrees with central differences of the branch dihedrals."""
    cond = vt.FlightCondition(V_inf=30., alpha=np.radians(10.), beta=np.radians(5.))
    st = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4, spacing="cosine")
    outputs = ("CL", "CY", "Cm")
    order = (1, 0, 2)

    def aircraft(name=None, delta=0.):
        parts = _y_joint(100., -100.)
        surfaces = [s for i in order for s in parts[i]]
        for surf in surfaces:
            if surf.name == name:
                surf.dihedral += delta
        return vt.Aircraft(surfaces=surfaces)

    def loads(name, delta):
        t = vt.analyze(aircraft(name, delta), cond, st).totals
        return np.array([getattr(t, o) for o in outputs])

    jac = vt.gradients(aircraft(), cond, st, wrt=("planform",), outputs=outputs).jacobian
    step = 1.e-5
    for name in ("Winglet", "Lower"):
        grad = np.array([jac[o]["planform"][name]["dihedral"] for o in outputs])
        coarse = (loads(name, step) - loads(name, -step)) / (2. * step)
        fine = (loads(name, 0.5 * step) - loads(name, -0.5 * step)) / step
        # Measured: worst relative difference 6.9e-7 (Lower, CY); the
        # finite differences have a noise of about 1e-6. An adjoint without
        # the joint angle terms differs by 4e-2.
        np.testing.assert_allclose(grad, (4. * fine - coarse) / 3., rtol=1.e-5, atol=1.e-10)
