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
    polar = vt.LinearAirfoil(alpha_L0={"4412": -0.07, "2412": -0.035}[shape])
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
# panels). The circular-mean reference keeps them bit-identical.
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
            assert loads[0][_NAMES.index(name)] == value


def test_degenerate_joint_keeps_first_branch_reference():
    """Branches at 0, 120 and -120 deg have no mean direction; keep the first branch and warn."""
    from ventorum.geometry.lattice import _NumpyOps, camber_span_field

    angles = np.radians([0., 120., -120.])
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
    with pytest.warns(RuntimeWarning, match="no mean direction"):
        s_node, _, _ = camber_span_field(_NumpyOps, le, te, frac, folds)
    # Unwrapped around the first branch: 0, 120 and -120 deg, mean 0 deg.
    for index in range(3):
        np.testing.assert_allclose(s_node[index][0], [0., 1., 0.], rtol=0., atol=1.e-14)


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
        np.testing.assert_allclose(grad, (4. * fine - coarse) / 3., rtol=1.e-6, atol=1.e-10)
