# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the reference build of the adjoint gradients.

The chordwise fractions of a lattice (``_recover_xi``) are recovered in one
pass per base (uniform, then cosine) over all strips. These tests compare
the result bit for bit with the per-strip loop that the pass replaces, on
production lattices and on synthetic strips that match one base, both
bases, a base with a hinge node, or no base.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.sensitivity import adjoint


def _recover_xi_loop(lattice, aircraft=None) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Return the chordwise fractions with the per-strip loop (the replaced form, for reference)."""
    from ventorum.geometry.lattice import _chordwise_fractions

    cache = lattice.geom_cache
    fitted = cache.get("flap_field", {}).get("strip_xi", cache.get("strip_xi"))
    if fitted is not None:
        return fitted.copy()
    n_s = int(lattice.n_strips)
    n_c = int(lattice.n_chord)
    chord = np.asarray(lattice.chord, dtype=float)
    length = np.asarray(lattice.panel_length, dtype=float).reshape(n_s, n_c)
    d = length / np.where(chord > 0.0, chord, 1.0)[:, None]
    xi = np.zeros((n_s, n_c + 1))
    xi[:, 1:] = np.cumsum(d, axis=1)
    xi[:, -1] = 1.0
    hinge = [None] * n_s
    if aircraft is not None and str(lattice.collocation) == "vlm" and n_c >= 2:
        for k, v in enumerate(adjoint._strip_controls(aircraft, lattice)):
            if v is not None and v[1] is not None:
                hinge[k] = float(v[1])
        field = lattice.geom_cache.get("flap_field")
        if field is not None:
            for k in np.flatnonzero(np.isfinite(field["hinge"])):
                if hinge[int(k)] is None:
                    hinge[int(k)] = float(field["hinge"][k])
    bases = [_chordwise_fractions(n_c, "uniform"), _chordwise_fractions(n_c, "cosine")]
    for s in range(n_s):
        for base in bases:
            cand = base.copy()
            if hinge[s] is not None and n_c >= 2:
                kh = 1 + int(np.argmin(np.abs(base[1:n_c] - hinge[s])))
                cand[kh] = hinge[s]
            tol = adjoint._XI_NODE_RTOL * float(np.min(np.diff(cand)))
            if tol > 0.0 and float(np.max(np.abs(cand - xi[s]))) <= tol:
                xi[s] = cand
                break
    return xi


def _assert_bitwise(new: np.ndarray, ref: np.ndarray) -> None:
    assert new.shape == ref.shape and new.dtype == ref.dtype
    assert new.tobytes() == ref.tobytes()


def _flap_wing(hinge: float, n_chord: int) -> vt.Aircraft:
    sec = vt.LinearAirfoil(name="Sec", a0=2.0 * np.pi, alpha_L0=np.radians(-2.0), Cd0=0.008, Cm0=-0.05)
    w = vt.LiftingSurface(
        name="Wing", semi_span=5.0, dihedral=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=2.0, airfoil=sec),
                  vt.WingSection(y_frac=1.0, chord=1.0, airfoil=sec)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.55, hinge_x_c=hinge,
                                    deflection=np.radians(5.0), symmetric=True),
                  vt.ControlSurface(name="ail", eta_start=0.6, eta_end=0.9, hinge_x_c=0.7,
                                    deflection=np.radians(-3.0), symmetric=False)])
    return vt.Aircraft(name="Wing", surfaces=[w])


def _swept_wing() -> vt.Aircraft:
    w = vt.LiftingSurface(
        name="W", semi_span=5.0, sweep_le=np.radians(20.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.5), vt.WingSection(y_frac=1.0, chord=0.6)])
    return vt.Aircraft(name="W", surfaces=[w])


_LATTICES = {
    "vlm_uniform": (_swept_wing, dict(solver_type="vlm", n_panels=24, n_chord=6)),
    "vlm_cosine": (_swept_wing, dict(solver_type="vlm", n_panels=12, n_chord=5, chord_spacing="cosine")),
    "vlm_two_rows": (_swept_wing, dict(solver_type="vlm", n_panels=10, n_chord=2)),
    "vlm_flap_on_node": (lambda: _flap_wing(0.75, 4), dict(solver_type="vlm", n_panels=10, n_chord=4)),
    "vlm_flap_fitted": (lambda: _flap_wing(0.7, 5), dict(solver_type="vlm", n_panels=10, n_chord=5)),
    "vlm_flap_cosine": (lambda: _flap_wing(0.7, 6),
                        dict(solver_type="vlm", n_panels=10, n_chord=6, chord_spacing="cosine")),
    "linear": (_swept_wing, dict(solver_type="linear", n_panels=40)),
    "linear_flap": (lambda: _flap_wing(0.75, 1), dict(solver_type="linear", n_panels=12)),
}


def _lattice(key: str):  # type: ignore[no-untyped-def]
    from ventorum.solvers.factory import make_solver

    make, kw = _LATTICES[key]
    ac = make().clone()
    ac.compute_reference_values()
    st = vt.SolverSettings(**kw)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    return make_solver(kw["solver_type"]).build(ac, st, cond), ac


@pytest.mark.parametrize("key", sorted(_LATTICES))
def test_recover_xi_equals_the_strip_loop_on_production_lattices(key: str) -> None:
    """The one-pass recovery gives bitwise the fractions of the per-strip loop on production lattices."""
    lattice, ac = _lattice(key)
    _assert_bitwise(adjoint._recover_xi(lattice, ac), _recover_xi_loop(lattice, ac))
    _assert_bitwise(adjoint._recover_xi(lattice), _recover_xi_loop(lattice))


def _synthetic_strips(n_c: int, seed: int) -> tuple[SimpleNamespace, list]:
    """Return a lattice-like object whose strips match a base, a base with a hinge node, or no base."""
    from ventorum.geometry.lattice import _chordwise_fractions

    rng = np.random.default_rng(seed)
    uni = _chordwise_fractions(n_c, "uniform")
    cos = _chordwise_fractions(n_c, "cosine")
    rows, hinges = [], []
    kinds = ["uniform", "cosine", "uniform_hinge", "cosine_hinge", "near", "far", "random", "zero_chord",
             "nan_hinge", "hinge_no_match"]
    for k in range(4 * len(kinds)):
        kind = kinds[k % len(kinds)]
        base = uni if k % 2 == 0 else cos
        xi = (uni if kind.startswith("uniform") else cos if kind.startswith("cosine") else base).copy()
        h = None
        if kind.endswith("_hinge") and n_c >= 2:
            h = float(rng.uniform(0.55, 0.85))
            kh = 1 + int(np.argmin(np.abs(xi[1:n_c] - h)))
            xi[kh] = h
        elif kind == "near":
            xi[1:-1] += 1e-9 * rng.normal(size=n_c - 1) * np.min(np.diff(base))
        elif kind == "far":
            xi[1:-1] += 1e-4 * np.min(np.diff(base))
        elif kind == "random":
            xi = np.concatenate(([0.0], np.sort(rng.uniform(0.0, 1.0, n_c - 1)), [1.0]))
        elif kind == "nan_hinge" and n_c >= 2:
            h = float("nan")
        elif kind == "hinge_no_match" and n_c >= 2:
            h = 0.3337
        rows.append(xi)
        hinges.append(h)
    xi = np.array(rows)
    n_s = xi.shape[0]
    chord = rng.uniform(0.5, 2.0, n_s)
    chord[[k for k in range(n_s) if kinds[k % len(kinds)] == "zero_chord"]] = 0.0
    length = np.diff(xi, axis=1) * np.where(chord > 0.0, chord, 1.0)[:, None]
    lattice = SimpleNamespace(geom_cache={}, n_strips=n_s, n_chord=n_c, chord=chord,
                              panel_length=length.reshape(-1), collocation="vlm")
    return lattice, hinges


@pytest.mark.parametrize("n_c", [1, 2, 3, 4, 6, 9])
def test_recover_xi_equals_the_strip_loop_on_synthetic_strips(n_c: int, monkeypatch) -> None:
    """The one-pass recovery gives bitwise the loop result for every kind of strip, with and without hinges."""
    lattice, hinges = _synthetic_strips(n_c, 100 + n_c)
    _assert_bitwise(adjoint._recover_xi(lattice), _recover_xi_loop(lattice))
    # Hinge nodes of the controls and of the joins (flap field) of the strips.
    controls = [None if h is None or k % 3 == 0 else (object(), h) for k, h in enumerate(hinges)]
    field_hinge = np.array([h if (h is not None and k % 3 == 0) else np.nan for k, h in enumerate(hinges)])
    lattice.geom_cache["flap_field"] = {"hinge": field_hinge}
    monkeypatch.setattr(adjoint, "_strip_controls", lambda aircraft, lat: controls)
    new = adjoint._recover_xi(lattice, object())
    ref = _recover_xi_loop(lattice, object())
    _assert_bitwise(new, ref)
    if n_c >= 2:
        # The hinge strips took their hinge candidates (the test covers that path).
        hit = [k for k, h in enumerate(hinges) if h is not None and np.isfinite(h) and h != 0.3337]
        assert any(np.any(new[k] == hinges[k]) for k in hit)


def test_recover_xi_returns_a_copy_of_the_fitted_grid() -> None:
    """A lattice with stored fractions returns a copy of them (no recovery)."""
    lattice, _ = _synthetic_strips(4, 3)
    stored = np.linspace(0.0, 1.0, 5)[None, :].repeat(lattice.n_strips, axis=0)
    lattice.geom_cache["strip_xi"] = stored
    out = adjoint._recover_xi(lattice)
    _assert_bitwise(out, stored)
    assert out is not stored
