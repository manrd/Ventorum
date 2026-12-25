# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Fully simultaneous viscous-inviscid Newton solver of Ventorum-2D.

One global Newton system holds the boundary-layer variables of the upper
surface, the lower surface and the wake: the momentum thickness theta, the
mass defect m = ue delta_star and the third variable c (the amplification
exponent N in laminar flow, sqrt(Ctau) in turbulent flow and in the wake).
The edge velocity is eliminated through the mass-defect influence of the
panel method (fully simultaneous coupling; Drela and Giles 1987; Drela
1989)::

    ue = ue_inv + D m,    delta_star = m / ue.

D maps the station mass defects to the station edge velocities through the
wall and wake transpiration sources (sigma = dm/dxi on each source panel;
Lighthill 1958); the factorization of the inviscid matrix is reused (see
:mod:`ventorum.panel2d.coupling`). The station equations are those of
:mod:`ventorum.ibl2d.equations`, the same as in the direct march, with their
exact Jacobians; the chain rule through ue and delta_star gives the exact
Jacobian of the coupled system.

Structure updates between Newton iterations (documented in
``docs/theory/panel2d_viscous.md``):

* Stagnation point: between the two nodes where the total gamma changes
  sign, by linear interpolation; it follows alpha and the viscous solution.
  The first station of each side holds the stagnation-point similarity
  equations with the velocity gradient a = (ue_upper + ue_lower) / ds of the
  stagnation panel (Drela 1989, Fidkowski 2022, sec. IV.C). A node too
  close to the stagnation point has zero mass defect. The side then starts
  at the next node. Check the distance again even on the same panel.
  Near the cutoff, compare both station sets at full coupling.
* Transition: the transition interval of each side is the first interval
  where N reaches ncrit (or the forced position); when it moves, the third
  variable of the stations that change regime is set from the state
  (sqrt(TRANSITION_CTAU_FACTOR Ctau_eq) or the integrated N).

Newton step control (path only, not the converged solution): the step is
limited so that theta, m and c fall by at most 50 % and rise by at most
200 %, H - 1 falls by at most 50 % and ue stays positive; a backtracking
line search then halves the step until the 2-norm of the residual
decreases (Armijo condition with coefficient 1e-4). When the accepted Newton step factor is below LM_SWITCH
(a near-singular Jacobian, for example near laminar separation), a
Levenberg-Marquardt step with adaptive damping is taken instead (Levenberg
1944; Marquardt 1963). A first estimate far from the solution can give a
negative edge velocity; a cold start therefore begins with the coupling
term D m scaled by omega = 1/64 and doubles omega whenever the largest
residual is below OMEGA_STEP_RESIDUAL, until omega is 1 (continuation in
the coupling strength). Convergence requires two evaluations at omega = 1
without a structure change. The largest absolute residual and each change
in Cl, Cd, Cm and transition x/c across the accepted step must be below
``tol`` (output monitoring after P. C. Bavitz 1975 and the NPARC Alliance).
The change of a damped or Levenberg-Marquardt step is scaled to the full
Newton correction.
The residuals are relative (logarithmic
differences and ratios), except the amplification equation, which is
absolute in N.

Early stops (fail fast): a case stops with status "stagnation" when its
smallest residual has not fallen by the factor STALL_FACTOR in the last
STALL_WINDOW iterations (the window starts again when omega changes and,
at omega = 1, when the structure changes), or when, at omega = 1, the line
search and the Levenberg-Marquardt fallback both fail twice on the same
state and structure (the iteration would then repeat itself exactly);
both stagnation stops apply only while the smallest residual is above
STALL_FLOOR times the tolerance (near the tolerance the residual can stall
at the round-off level of float32 and still reach it); it
stops with status "divergence" when, at omega = 1, the residual exceeds
DIVERGENCE_FACTOR times its smallest earlier value. After a
Levenberg-Marquardt step of a solve found no decrease while the residual
was above STALL_FLOOR times the tolerance, the later ones of that solve
try at most ``lm_trials`` damping values instead of LM_TRIALS.
A singular Newton matrix is a failed step (see :func:`newton_solve`).
When enabled for the quasi-simultaneous first estimate of a cold start,
the first residual-window stop retries in place with that window rule off.
The stage retains its original iteration limit;
the failed-step and divergence rules still apply. The retry preserves all
state and step-control data and reports both its first stop and its outcome.

The same code runs with numpy (one case) and with torch (a batch of cases
with the same node and wake counts, on the CPU or on CUDA).
"""

from __future__ import annotations

import threading
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from typing import NamedTuple

import numpy as np

from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import equations as eq
from ventorum.ibl2d import march as mr
from ventorum.ibl2d import transition as tr
from ventorum.ibl2d.dual import variables
from ventorum.ibl2d.dual import variables as _SEED_VARIABLES
from ventorum.panel2d import kernels_tenuon as _ktn
from ventorum.panel2d import viscous_numba as _vnb
from ventorum.panel2d import _elimination
from ventorum.panel2d.coupling import CouplingSystem
from ventorum.utils.parallel import _panel2d_parallel_rows, blas_single_thread

__all__ = ["CaseSetup", "CaseState", "NewtonResult", "newton_solve", "initial_state", "start_residual", "case_outputs"]

#: At and below the low-Re warning boundary the full pivot sequence is
#: necessary. A change of LU order alone can move a stalled retry by
#: more than round-off (symmetric airfoil, zero incidence).
_FULL_LU_RE = 1e5
#: A node closer to the stagnation point than this fraction of its next interval is not a station [-].
STAGNATION_DROP = 0.1
#: Resolve a tie in the distance fraction by omitting the node on either side [-].
STAGNATION_TIE = 1e-4
#: Check for a second solution within this fraction of the next interval on either side of the cutoff [-].
STAGNATION_CHECK = 0.02
#: Largest residual at which the coupling factor omega of a cold start is doubled (path only) [-].
OMEGA_STEP_RESIDUAL = 0.1
#: Iterations without halving the residual after which omega is doubled anyway (path only).
OMEGA_STALL = 4
#: Largest residual at which the transition intervals are updated when TRANSITION_EVERY_ITERATION is
#: False [-].
STRUCTURE_RESIDUAL = 1e-3
#: Iterations without halving the residual after which the structure is updated anyway (path only).
STALL_ITERATIONS = 8
#: Update the transition intervals at every Newton iteration (True), or only below STRUCTURE_RESIDUAL
#: or after a stall (False).
TRANSITION_EVERY_ITERATION = True
#: Tolerance band of the transition rule, as a fraction of an interval [-]. The current interval is
#: kept while its transition fraction w is at most 1 + EPS_W, and an upstream interval is taken only
#: when its fraction is at most 1 - EPS_W. This decides a transition point that lies on a station to
#: within the solve tolerance: there the two intervals give the same equations and the same loads. A
#: shift of one interval changes Cl by about 1e-3 and Cd by about 1e-2 (relative), so the band
#: changes the loads by less than 1e-7 and 1e-6. The converged w is uncertain by about 1e-5 (the
#: solve tolerance divided by the N increase of the interval); the band is ten times that.
EPS_W = 1e-4
#: Newton step factor below which a Levenberg-Marquardt step is tried instead (path only) [-].
LM_SWITCH = 1e-2
#: Largest number of damping values (trials, one linear solve each) of one Levenberg-Marquardt step [-].
LM_TRIALS = 12
#: Default trials of a Levenberg-Marquardt step after a step of the same Newton solve found no decrease [-].
LM_RETRY_TRIALS = 2
#: Largest number of quasi-simultaneous sweeps of the second first estimate of a cold start (path
#: only). The sweep with the smallest residual is the start (see :func:`initial_state`). With the
#: relaxation QS_RELAX each sweep moves the mass defects by half of the plain update, so 6 relaxed
#: sweeps move them by the same total amount as the 3 plain sweeps of before. Each sweep costs one
#: march and one residual evaluation, much less than one Newton iteration.
QS_SWEEPS = 6
#: Under-relaxation factor of the mass defects between quasi-simultaneous sweeps (path only) [-]. The
#: plain sweeps oscillate with period two on flapped sections (the trailing-edge ue alternates between
#: high and low values), the sign of a sweep map with a derivative near -1. The relaxed map
#: m + beta (g(m) - m) has the derivative 1 - beta (1 - g'), which is 0 for g' = -1 at beta = 0.5,
#: and it contracts for every g' in (-3, 1).
QS_RELAX = 0.5
#: Number of plain (not relaxed, QS_RELAX 1) quasi-simultaneous sweeps of the first estimate of a solve
#: with the "first_mean" wake weights (the wake-weight continuation, path only). These are the three
#: sweeps of the former first estimate. On the robustness set of the flapped sections, the continuation
#: with this start converged all 25 runs, and with the relaxed start 20 of 25: the relaxed sweeps did not
#: give a usable start at the zero-lift angle of a NACA 2412 with a 15 deg flap (sweep residuals inf,
#: 27.4, 204 against inf, 27.4, 5.93 for the plain sweeps).
QS_PLAIN_SWEEPS = 3
#: Extra quasi-simultaneous sweeps after the requested ones while no sweep gives a finite start residual
#: (path only, and only when the caller asks for them: see :func:`initial_state`) [-]. A sweep set whose
#: best residual is not finite is not a usable start: on NACA 4412 with a sharp trailing edge, 200 panels,
#: 2 deg and Re 1e6, the first six relaxed sweeps keep a negative edge velocity behind the wake join (the
#: smallest edge velocity is -8.39), and sweep 7 leaves that state (residual 6.53). The extra sweeps cost a
#: march and a residual evaluation each. Only the angle probe asks for them: it is the only first estimate
#: without another attempt of its own. The cold start and the restart have other attempts as fallback, and
#: an extra sweep there changed the work counters of a case that converges (closed NACA 4412, 4 deg).
QS_EXTRA_SWEEPS = QS_SWEEPS
#: Window of the stagnation stop [Newton iterations] (0 switches the stagnation stops off).
STALL_WINDOW = 12
#: Factor by which the smallest residual must fall within STALL_WINDOW iterations [-].
STALL_FACTOR = 0.5
#: The stagnation stops apply only while the smallest residual is above this factor times tol [-].
STALL_FLOOR = 1e3
#: Floor of the Newton tolerance in float32 [-]: the round value above the largest converged
#: float32 residual (1.995e-6, measured on the float32 2D workloads) and above the stall of the
#: marginal case on an emulated older CPU (1.83e-6, which failed at tol 1e-6). A requested
#: tolerance below it would make convergence depend on the host arithmetic, so the stop tests use
#: it, and the result reason says so. Float64 keeps the requested tolerance.
FLOAT32_TOL_FLOOR = 2e-6
#: Growth of the residual over its smallest value at omega = 1 that stops a solve as divergent [-] (0: off).
DIVERGENCE_FACTOR = 1e4
#: Largest number of source matrices (one per stagnation structure) kept on a setup (see :func:`_source_matrix`).
SOURCE_CACHE_SIZE = 16
#: Use the fast paths (True): the compiled equations and marches of :mod:`ventorum.panel2d.viscous_numba`
#: for host float64 arrays, the LU solves of torch on the CPU and the reuse of unchanged matrices. False
#: selects the numpy reference code (for the parity tests); both agree to round-off.
_FAST = True


@dataclass
class CaseSetup:
    """Fixed data of one coupled case (host side, numpy).

    Attributes
    ----------
    sys : CouplingSystem
        Inviscid data.
    re : float
        Reynolds number of the reference chord [-].
    ncrit : float
        Critical amplification exponent [-].
    xtr : tuple of float
        Forced transition x/c on the upper and lower side [-]; values of 1
        or more mean free transition.
    wake_weights : {"length", "first_mean"}
        Edge velocity map of the interior wake stations. "length" (the
        discretisation of the solver): linear interpolation of the two
        adjacent wake-panel midpoint velocities with length weights.
        For a sharp edge both maps also include the mean logarithmic
        velocity of each source jump.
        "first_mean": the same, but the plain mean of the two midpoint
        velocities at the first interior wake station. The second map is
        only a step of the path of a failed solve (see
        :func:`ventorum.panel2d.viscous.finish_angle`); a result is always
        a solution of the first map.
    base_drag : bool
        True adds the base pressure loss of a blunt trailing edge to the
        reported drag (see :func:`case_outputs`). False (default) reports
        the uncorrected drag. The option changes only the outputs, not
        the solution.
    """

    sys: CouplingSystem
    re: float
    ncrit: float
    xtr: tuple
    wake_weights: str = "length"
    base_drag: bool = False

    def __post_init__(self):
        s = self.sys
        self.n = s.n_nodes
        self.nw = s.n_wake
        self.n_st = self.n + self.nw
        self.n_src = s.gamma_src.shape[1]
        self.sens = np.concatenate([s.gamma_src, s.q_src], 0)
        self.base = np.concatenate([s.gamma_inv, s.q_inv])
        self.re_l = self.re / s.chord_ref
        P = np.zeros((self.n_st, self.n + self.nw - 1))
        n, nw = self.n, self.nw
        P[n, 0] = 1.0
        # Linear interpolation at the interior wake nodes. Node j lies
        # L_{j-1} / 2 behind the midpoint of panel j - 1 and L_j / 2 ahead of
        # the midpoint of panel j, so the weights are L_j / (L_{j-1} + L_j)
        # on panel j - 1 and L_{j-1} / (L_{j-1} + L_j) on panel j (0.5 and
        # 0.5 for equal lengths only; the wake spacing is geometric).
        wl = s.wake_len
        for j in range(1, nw - 1):
            l_up, l_dn = wl[j - 1], wl[j]
            P[n + j, n + j - 1] = l_dn / (l_up + l_dn)
            P[n + j, n + j] = l_up / (l_up + l_dn)
        if self.wake_weights == "first_mean":
            P[n + 1, n] = P[n + 1, n + 1] = 0.5
        elif self.wake_weights != "length":
            raise ValueError(f"wake_weights must be 'length' or 'first_mean', got {self.wake_weights!r}.")
        # Linear extrapolation from the midpoints of the last two wake panels
        # to the wake end. The midpoints are L_last / 2 and L_last + L_prev / 2
        # upstream of the end, so the weights are 1 + f and -f with
        # f = L_last / (L_last + L_prev) (1.5 and -0.5 for equal lengths only;
        # the wake spacing is geometric).
        l_last, l_prev = s.wake_len[nw - 2], s.wake_len[nw - 3]
        f = l_last / (l_last + l_prev)
        P[n + nw - 1, n + nw - 2] = 1.0 + f
        P[n + nw - 1, n + nw - 3] = -f
        self._p_wake = P
        if s.layout.sharp[0]:
            self._sharp_wake()

    def _sharp_wake(self):
        """Include the local logarithmic velocity of a wake source jump.

        A constant source panel gives a logarithm at each end (J. Katz
        and A. Plotkin, 2001, chapter 10). At a shared node the singular
        term is -(sigma_left - sigma_right) log(|s| / c) / (2 pi), with
        distance s [m] and chord c [m]. The mean of -log(|s| / c) from
        the node to either midpoint exceeds the midpoint value by one.
        Apply this difference to the two coefficients of each interior
        node. Keep the regular part and the wake end as before.
        """
        n = self.n
        weights = self._p_wake[n + 1:, n:]
        # Store the projected rows once for all station sets and backends.
        self.base[n:] = weights @ self.sys.q_inv
        self.sens[n:] = weights @ self.sys.q_src
        weights[:] = np.eye(self.nw - 1)
        j = np.arange(self.nw - 2)
        left = self.sys.layout.n_panels + j
        self.sens[n + j, left] += 1.0 / (2.0 * np.pi)
        self.sens[n + j, left + 1] -= 1.0 / (2.0 * np.pi)


@dataclass
class CaseState:
    """Variables and structure of one case.

    Attributes
    ----------
    x : np.ndarray
        Station variables (theta [m], m [m], c [-]), shape (n_st, 3).
    i_s : int
        Stagnation panel (upper node i_s, lower node i_s + 1).
    drop : int
        Node at the stagnation point that is not a station, or -1.
    itr : list of int
        Position (in the side list) of the last laminar station, per side.
    panel : int
        Panel that holds the stagnation point (gamma changes sign on it).
    """

    x: np.ndarray
    i_s: int
    drop: int = -1
    itr: list = field(default_factory=lambda: [0, 0])
    panel: int = -1
    #: Each side can have onset inside its transition interval.
    _onset: tuple = field(default=(False, False), init=False, repr=False)

    def copy(self):
        """Return a deep copy."""
        result = CaseState(self.x.copy(), self.i_s, self.drop, list(self.itr), self.panel)
        result._onset = self._onset
        return result


@dataclass
class NewtonResult:
    """Outcome of a Newton solve of one case.

    Attributes
    ----------
    state : CaseState
        Final state.
    ue : np.ndarray
        Station edge velocities of the final state [-].
    converged : bool
        True when the convergence test is met.
    iterations : int
        Newton iterations (evaluations of the residual and the Jacobian
        after the first one).
    residual : float
        Largest absolute residual of the final iterate [-].
    reason : str
        Convergence status or failure reason.
    linear_solves : int
        Newton steps and Levenberg-Marquardt trials. Count a Newton
        step once, also when it needs a full factorization.
    status : str
        "converged", "stagnation", "divergence", "not_finite", "singular"
        or "max_iter".
    """

    state: CaseState
    ue: np.ndarray
    converged: bool
    iterations: int
    residual: float
    reason: str
    linear_solves: int = 0
    status: str = ""
    _first_stop: str = field(default="", init=False, repr=False, compare=False)
    _window_stop: bool = field(default=False, init=False, repr=False, compare=False)
    _station_solves: int = field(default=0, init=False, repr=False, compare=False)
    #: Absolute differences in Cl, Cd and Cm [-] between two converged station sets.
    _station_gap: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    #: True when the sharp-edge wake check rejected a candidate (see :func:`_sharp_branch_reason`).
    _rejected: bool = field(default=False, init=False, repr=False, compare=False)
    #: Side with a stalled energy equation in the sharp edge stencil, or None.
    _edge_stall: int | None = field(default=None, init=False, repr=False, compare=False)
    #: First-pass state before a station correction (a start value only), or None.
    _seed: CaseState | None = field(default=None, init=False, repr=False, compare=False)


# ---------------------------------------------------------------------------
# Structure helpers
# ---------------------------------------------------------------------------


def _sides(setup: CaseSetup, st: CaseState):
    """Return the station lists (node indices) of the upper and lower sides."""
    up = np.arange(st.i_s, -1, -1)
    lo = np.arange(st.i_s + 1, setup.n)
    if st.drop >= 0:
        up = up[up != st.drop]
        lo = lo[lo != st.drop]
    return up, lo


def _signs(setup: CaseSetup, st: CaseState):
    """Return the edge-velocity sign of each node (+1 upper, -1 lower, 0 dropped)."""
    sg = np.ones(setup.n)
    sg[st.i_s + 1:] = -1.0
    if st.drop >= 0:
        sg[st.drop] = 0.0
    return sg


def _station_mask(setup: CaseSetup, st: CaseState):
    """Return a mask of the stations that carry boundary-layer variables."""
    m = np.ones(setup.n_st, dtype=bool)
    if st.drop >= 0:
        m[st.drop] = False
    return m


def _dstar_mask(setup: CaseSetup, st: CaseState):
    """Return a mask of the stations whose second variable is delta_star.

    These are the first station of each side: next to the stagnation point
    ue can be very small, and delta_star = m / ue would be ill-conditioned.
    All other stations use the mass defect m.
    """
    up, lo = _sides(setup, st)
    m = np.zeros(setup.n_st, dtype=bool)
    m[up[0]] = True
    m[lo[0]] = True
    return m


def host_edge(setup: CaseSetup, st: CaseState, omega: float = 1.0):
    """Return (ue, delta_star, m) at the stations of a state (numpy).

    ue solves (I - omega D diag(delta_star_S)) ue = ue_inv + omega D m_N,
    where S are the delta_star stations and N the mass-defect stations.
    """
    ue_inv, D = _coupling_matrices(setup, st)
    S = _dstar_mask(setup, st)
    x2 = st.x[:, 1]
    rhs = ue_inv + omega * (D @ np.where(S, 0.0, x2))
    if _FAST:
        ue = _rank2_solver(_NUMPY_BE, (omega * D)[None], S[None].astype(float), x2[None])(rhs[None])[0]
    else:
        A = np.eye(setup.n_st) - omega * D * np.where(S, x2, 0.0)[None, :]
        ue = np.linalg.solve(A, rhs)
    mask = _station_mask(setup, st)
    safe = np.where(mask, ue, 1.0)
    ds = np.where(S, x2, x2 / safe)
    m = np.where(S, ue * x2, x2)
    return ue, ds, m


def _source_matrix(setup: CaseSetup, st: CaseState):
    """Return the source strengths per unit station mass defect, shape (n_src, n_st).

    On an airfoil panel sigma L = (m where the layer leaves the panel) - (m
    where it enters); on the stagnation panel both ends are exits. The
    trailing-edge gap panel carries no viscous source: the gap thickness of
    the wake start is the displacement of its inviscid gap source. On a wake
    panel sigma L = m_downstream - m_upstream.

    With ``_FAST`` the matrix of each structure is kept on the setup and
    returned read-only. The key holds the stagnation panel, the dropped node
    and the bytes of the panel and wake lengths and of the panel node
    indices, so a changed array gives a new matrix. At most
    SOURCE_CACHE_SIZE matrices are kept per setup.
    """
    if not _FAST:
        return _new_source_matrix(setup, st)
    s = setup.sys
    lay = s.layout
    key = (st.i_s, st.drop, setup.n, setup.nw, setup.n_src, lay.n_panels, tuple(int(p) for p in lay.te_panel),
           np.asarray(s.panel_len).tobytes(), np.asarray(s.wake_len).tobytes(), np.asarray(lay.idx1).tobytes(),
           np.asarray(lay.idx2).tobytes())
    cache = setup.__dict__.setdefault("_source_cache", {})
    B = cache.get(key)
    if B is None:
        B = _new_source_matrix(setup, st)
        B.setflags(write=False)
        if len(cache) >= SOURCE_CACHE_SIZE:
            cache.clear()
        cache[key] = B
    return B


def _new_source_matrix(setup: CaseSetup, st: CaseState):
    """Return a new source matrix of :func:`_source_matrix` (writable)."""
    n, nw = setup.n, setup.nw
    s = setup.sys
    sg = _signs(setup, st)
    lay = s.layout
    B = np.zeros((setup.n_src, setup.n_st))
    npn = lay.n_panels
    wall = np.ones(npn, dtype=bool)
    wall[[p for p in lay.te_panel if p >= 0]] = False
    p = np.nonzero(wall)[0]
    i1, i2 = lay.idx1[p], lay.idx2[p]
    L = s.panel_len[p]
    on = sg[i1] != 0.0
    B[p[on], i1[on]] = np.where(sg[i1[on]] > 0.0, 1.0, -1.0) / L[on]
    on = sg[i2] != 0.0
    B[p[on], i2[on]] = np.where(sg[i2[on]] > 0.0, -1.0, 1.0) / L[on]
    j = np.arange(nw - 1)
    B[npn + j, n + j + 1] = 1.0 / s.wake_len[j]
    B[npn + j, n + j] = -1.0 / s.wake_len[j]
    return B


def _coupling_matrices(setup: CaseSetup, st: CaseState):
    """Return (ue_inv, D) at the stations for the current structure.

    Station edge velocities: sign * gamma at the airfoil nodes, gamma of
    the upper trailing-edge node at the first wake station (equal to the
    lower one by the Kutta condition), length-weighted interpolation
    at the interior wake stations and extrapolation at the wake end.
    For sharp edges :meth:`CaseSetup._sharp_wake` includes the mean
    logarithmic velocity in the projected rows of the source matrix.
    """
    key = (st.i_s, st.drop)
    cache = setup.__dict__.setdefault("_coupling_cache", {})
    if _FAST and key in cache:
        return cache[key]
    P, B = _p_and_b(setup, st)
    out = (P @ setup.base, P @ setup.sens @ B)
    if _FAST:
        # The matrices depend on the structure only; the same product is reused (read-only).
        for a in out:
            a.setflags(write=False)
        cache[key] = out
    return out


def _p_and_b(setup: CaseSetup, st: CaseState):
    """Return the station-velocity map P and the source matrix B of a structure."""
    P = setup._p_wake.copy()
    n = setup.n
    P[np.arange(n), np.arange(n)] = _signs(setup, st)
    return P, _source_matrix(setup, st)


def _laminar_rate(setup, th, ds, ue):
    """Return the laminar growth rate dN/dxi of states (values)."""
    return tr.transition_growth_rate(ds / th, th, ue * th * setup.re_l)[0]


def _onset_fraction(setup, x, ds, u1, u2, dx):
    """Locate free transition after onset inside an interval of length dx [m]."""
    v = variables([np.array([a]) for a in (x[0], ds, x[2], u1, u2)], derivatives=False)
    w = eq._coupled_fraction(tuple(v[:4]), v[4], np.array([dx]), setup.re_l, setup.ncrit, 2.0)
    return float(w.val[0])


def _ctau_start(setup, th, ds, ue):
    """Return sqrt(TRANSITION_CTAU_FACTOR Ctau_eq) of states (values)."""
    th = np.atleast_1d(np.asarray(th, dtype=float))
    return mr._turbulent_ceq_sqrt(np, th, np.atleast_1d(ds), np.atleast_1d(ue), np.full(th.size, setup.re_l))


def _side_geometry(setup: CaseSetup, nodes_idx):
    """Return the interval lengths and the x/c of a side."""
    s = setup.sys.s
    return np.abs(np.diff(s[nodes_idx])), setup.sys.x_over_c[nodes_idx]


def _forced_interval(setup: CaseSetup, side: int, nodes_idx):
    """Return (j, w) of the interval that holds the forced transition point, or (None, 2).

    A forced point downstream of the last station of the side has no
    interval: the side then has free transition. This gives a UserWarning,
    once per case and side.
    """
    xf = setup.xtr[side]
    if xf >= 1.0:
        return None, 2.0
    x = setup.sys.x_over_c[nodes_idx]
    j0 = int(np.argmin(x))
    if xf <= x[j0]:
        return j0, 0.0
    for j in range(j0, len(x) - 1):
        if x[j] < xf <= x[j + 1]:
            return j, (xf - x[j]) / (x[j + 1] - x[j])
    warned = setup.__dict__.setdefault("_xtr_warned", {})
    if side not in warned:
        warned[side] = (
            f"Forced transition at x/c = {xf:.6g} on the {('upper', 'lower')[side]} side is downstream of the "
            f"last station of that side (x/c = {float(x[-1]):.6g}). The forced point is not used: that side "
            "has free transition."
        )
        warnings.warn(warned[side], UserWarning, stacklevel=2)
    return None, 2.0


def _failed_trip_note(setup: CaseSetup, result: NewtonResult) -> str | None:
    """Identify a low Re_theta [-] at a forced transition in a failed iterate.

    Interpolate theta [m] and ue [-] as in the transition residual. In
    the turbulent H* relation of M. Drela and M. B. Giles (1987), eq. (18),
    the coefficient of the branch below H0 changes sign at low Re_theta.
    This is a diagnostic only. It sets no limit on the trip or the solve.
    """
    if result.state is None or result.ue is None or min(setup.xtr) >= 1.0:
        return None
    st = result.state
    trips = []
    for side, nodes in enumerate(_sides(setup, st)):
        j, w = _forced_interval(setup, side, nodes)
        if j is None or j != st.itr[side] or j + 1 >= len(nodes):
            continue
        a, b = nodes[j:j + 2]
        theta = st.x[a, 0] + w * (st.x[b, 0] - st.x[a, 0])
        ue = result.ue[a] + w * (result.ue[b] - result.ue[a])
        rt = ue * theta * setup.re_l
        if 0 < rt and 0.165 * np.sqrt(rt) <= 1.6:
            name = ("upper", "lower")[side]
            trips.append(f"{name} side at x/c = {setup.xtr[side]:g} (Re_theta = {rt:.3g})")
    if not trips:
        return None
    return (f"The last iterate has low Re_theta at forced transition on the {' and '.join(trips)}. "
            "The turbulent H* closure can prevent convergence here. Try a trip farther downstream")


def _third_turbulent(setup: CaseSetup, st: CaseState):
    """Return the stations whose third variable is sqrt(Ctau) (turbulent and wake)."""
    up, lo = _sides(setup, st)
    idx = [np.arange(setup.n, setup.n_st)]
    for side, nodes_idx in enumerate((up, lo)):
        idx.append(nodes_idx[st.itr[side] + 1:])
    return np.concatenate(idx).astype(int)


# ---------------------------------------------------------------------------
# Residuals and Jacobians (batched over cases)
# ---------------------------------------------------------------------------


@dataclass
class _Lists:
    """Index lists of all equations of a batch (host numpy arrays)."""

    kinds: dict
    sim: dict
    te: dict
    drop: dict
    #: Flat arrays of the compiled equations (see :func:`ventorum.panel2d.viscous_numba.flat_lists`), built when needed.
    flat: tuple | None = None
    #: Device and device index tensors of the Jacobian entries (see :func:`_evaluate_device`), built when needed.
    coo: tuple | None = None


def _case_lists(su, st):
    """Build flat equations once. Keep views for the numpy and batch paths."""
    sides = _sides(su, st)
    up, lo = sides
    s = su.sys.s
    trips = [_forced_interval(su, side, nodes) for side, nodes in enumerate(sides)]
    forced = tuple(-1 if j is None else j for j, _ in trips)
    weights = tuple(float(w) for _, w in trips)
    ends, interval = _vnb._case_intervals(sides, s, su.sys.wake_len, tuple(st.itr), forced, weights,
                                          st._onset, su.ncrit)
    keys = ("b", "g0", "g1", "g2", "dxi", "dxi0", "wf", "nc", "onset")
    kinds = {}
    start = 0
    for k, end in enumerate(ends):
        # The reference converts each empty list to float64.
        kinds[k] = {key: col[start:end] if end > start else np.empty(0) for key, col in zip(keys, interval[1:])}
        start = end
    g = np.array([up[0], lo[0]])
    if st.drop >= 0:
        lengths = np.array([s[st.drop] - s[up[0]], s[lo[0]] - s[st.drop]])
        sim = dict(b=np.zeros(2, int), g=g, gu=g, gl=g, cu=np.array([1., 0.]), cl=np.array([0., 1.]), ds=lengths)
        drop = dict(b=np.array([0]), g=np.array([st.drop]))
    else:
        lengths = np.full(2, s[st.i_s + 1] - s[st.i_s])
        sim = dict(b=np.zeros(2, int), g=g, gu=np.full(2, up[0]), gl=np.full(2, lo[0]),
                   cu=np.ones(2), cl=np.ones(2), ds=lengths)
        drop = dict(b=np.empty(0, int), g=np.empty(0, int))
    te = dict(b=np.array([0]), gu=up[-1:], gl=lo[-1:], gw=np.array([su.n]), gap=np.array([su.sys.te_gap]),
              tu=np.array([st.itr[0] < len(up) - 1]), tl=np.array([st.itr[1] < len(lo) - 1]))
    return _Lists(kinds, sim, te, drop, flat=(interval, tuple(sim.values()), tuple(te.values())))


def _build_lists(setups, states):
    """Return the equation index lists of a batch.

    With ``_FAST`` the lists of each case are kept per structure (stagnation
    node, dropped node and transition intervals) in its setup and joined;
    the result is the same as a new build (:func:`_build_lists_reference`).
    """
    if not (_FAST and _vnb.HAVE_NUMBA):
        return _build_lists_reference(setups, states)
    parts = []
    for su, st in zip(setups, states):
        cache = su.__dict__.setdefault("_lists_cache", {})
        key = (st.i_s, st.drop, tuple(int(v) for v in st.itr), st._onset)
        if key not in cache:
            cache[key] = _case_lists(su, st)
        parts.append(cache[key])
    if len(parts) == 1:
        return parts[0]

    def join(dicts):
        # Empty parts are left out, so the dtypes are those of a new build (an empty list gives float64).
        out = {}
        for k in dicts[0]:
            arrs = [np.full(d[k].size, b, dtype=d[k].dtype) if k == "b" else d[k]
                    for b, d in enumerate(dicts) if d[k].size]
            out[k] = np.concatenate(arrs) if arrs else dicts[0][k]
        return out

    kinds = {kind: join([p.kinds[kind] for p in parts]) for kind in parts[0].kinds}
    return _Lists(kinds, join([p.sim for p in parts]), join([p.te for p in parts]), join([p.drop for p in parts]))


def _build_lists_reference(setups, states):
    """Return the equation index lists of a batch (numpy reference code)."""
    kinds = {k: {"b": [], "g0": [], "g1": [], "g2": [], "dxi": [], "dxi0": [], "wf": [], "nc": [], "onset": []}
             for k in (eq.LAMINAR, eq.TURBULENT, eq.WAKE, eq.TRANSITION, eq.POST)}
    sim = {"b": [], "g": [], "gu": [], "gl": [], "cu": [], "cl": [], "ds": []}
    te = {"b": [], "gu": [], "gl": [], "gw": [], "gap": [], "tu": [], "tl": []}
    drop = {"b": [], "g": []}
    for b, (su, st) in enumerate(zip(setups, states)):
        up, lo = _sides(su, st)
        s = su.sys.s
        n = su.n
        if st.drop >= 0:
            d = st.drop
            rows = [(up[0], up[0], up[0], 1.0, 0.0, s[d] - s[up[0]]),
                    (lo[0], lo[0], lo[0], 0.0, 1.0, s[lo[0]] - s[d])]
            drop["b"].append(b)
            drop["g"].append(d)
        else:
            dsg = s[st.i_s + 1] - s[st.i_s]
            rows = [(up[0], up[0], lo[0], 1.0, 1.0, dsg), (lo[0], up[0], lo[0], 1.0, 1.0, dsg)]
        for g, gu, gl, cu, cl_, dd in rows:
            for key, val in zip(("b", "g", "gu", "gl", "cu", "cl", "ds"), (b, g, gu, gl, cu, cl_, dd)):
                sim[key].append(val)
        turb_te = []
        for side, nodes_idx in enumerate((up, lo)):
            dxi, _ = _side_geometry(su, nodes_idx)
            itr = st.itr[side]
            jf, wfv = _forced_interval(su, side, nodes_idx)
            for j in range(len(nodes_idx) - 1):
                if j < itr:
                    k = eq.LAMINAR
                elif j == itr:
                    k = eq.TRANSITION
                elif j == itr + 1:
                    k = eq.POST
                else:
                    k = eq.TURBULENT
                lst = kinds[k]
                jw = itr if k == eq.POST else j
                lst["b"].append(b)
                lst["g0"].append(nodes_idx[max(j - 1, 0)])
                lst["g1"].append(nodes_idx[j])
                lst["g2"].append(nodes_idx[j + 1])
                lst["dxi"].append(dxi[j])
                lst["dxi0"].append(dxi[max(j - 1, 0)])
                lst["wf"].append(wfv if (jf is not None and jf == jw) else 2.0)
                lst["nc"].append(su.ncrit)
                lst["onset"].append(st._onset[side])
            turb_te.append(itr < len(nodes_idx) - 1)
        for key, val in zip(("b", "gu", "gl", "gw", "gap", "tu", "tl"),
                            (b, up[-1], lo[-1], n, su.sys.te_gap, turb_te[0], turb_te[1])):
            te[key].append(val)
        for j in range(su.nw - 1):
            lst = kinds[eq.WAKE]
            lst["b"].append(b)
            lst["g0"].append(n + j)
            lst["g1"].append(n + j)
            lst["g2"].append(n + j + 1)
            lst["dxi"].append(su.sys.wake_len[j])
            lst["dxi0"].append(su.sys.wake_len[j])
            lst["wf"].append(2.0)
            lst["nc"].append(su.ncrit)
            lst["onset"].append(False)
    conv = {k: {key: np.asarray(v) for key, v in lst.items()} for k, lst in kinds.items()}
    return _Lists(conv, {k: np.asarray(v) for k, v in sim.items()},
                  {k: np.asarray(v) for k, v in te.items()}, {k: np.asarray(v, dtype=int) for k, v in drop.items()})


def linalg_errors(xp=np) -> tuple:
    """Return the exception types of a singular linear system (numpy, and torch for the torch backend).

    Parameters
    ----------
    xp : module
        numpy or torch.

    Returns
    -------
    tuple of type
        numpy.linalg.LinAlgError, and torch.linalg.LinAlgError when ``xp``
        is torch.
    """
    if xp is np:
        return (np.linalg.LinAlgError,)
    return (np.linalg.LinAlgError, xp.linalg.LinAlgError)


def _station_steps(be, jac, rhs, split, wall, reduction=None):
    """Solve for the mixed second variables and recover the other two.

    Parameters
    ----------
    be : _Backend
        Host backend for the reduced solve.
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals or defects [-],
        shapes (B, 3 n, 3 n) and (B, 3 n).
    split : np.ndarray
        Upper node index of each stagnation panel, shape (B,).
    wall : int
        Number of surface nodes per case.
    reduction : tuple, optional
        The reduction of the same matrices from an earlier call, as returned
        (the refinement step). Only the right sides are reduced again
        (:func:`ventorum.panel2d._elimination.reduce_right_side`): the result
        is the same as that of a new reduction.

    Returns
    -------
    tuple
        Station increments ([m], [m], [-]), shape (B, 3 n), a mask of
        failed cases, shape (B,), and the reduction (a, b, bad, pivot rows,
        factors). A failed case needs the full solve.
    """
    if reduction is None:
        a, b, bad, pivots, scale = _elimination.reduce_stations_steps(jac, rhs, split, wall)
    else:
        a, b0, bad0, pivots, scale = reduction
        b = _elimination.reduce_right_side(jac, rhs, split, wall, b0, bad0, pivots, scale)
        bad = bad0.copy()
    reduced = (a, b, bad.copy(), pivots, scale)
    mass, singular = _newton_steps(be, be.arr(a[2]), be.arr(-b[2]))
    bad |= singular
    return _elimination.recover(rhs, a, b, mass, bad), bad, reduced


def _newton_steps(be, J, R, split=None, wall=None):
    """Return the Newton steps of a batch and the mask of the cases with a singular matrix.

    The batch is solved at once. When that solve fails with a singular
    matrix, the cases are solved one at a time; a case whose matrix is
    singular gets a zero step and a True entry in the mask.

    Parameters
    ----------
    be : _Backend
        Array backend.
    J : array
        Jacobians, shape (B, 3 n_st, 3 n_st).
    R : array
        Residuals, shape (B, 3 n_st).
    split : np.ndarray, optional
        Indices of the upper nodes of the stagnation panels. Without the
        structure, use the full solve.
    wall : int, optional
        Number of surface nodes per case.

    Returns
    -------
    tuple
        Host steps, shape (B, 3 n_st), and a boolean mask of shape (B,).
    """
    if split is not None and _FAST and _vnb.HAVE_NUMBA and _host_float64(be):
        # M. Drela (1989), section 3.3. Only the second station variable
        # has dense columns. Keep the original system for the damping step.
        jac, rhs = be.host(J), -be.host(R)
        out, bad, reduced = _station_steps(be, jac, rhs, split, wall)
        check = _elimination.check_parallel if _panel2d_parallel_rows() else _elimination.check_serial
        ok = check(jac, rhs, out)
        # Local pivots do not bound growth along a side. Try one step of
        # iterative refinement before full LU (Golub and Van Loan, 2013).
        # The matrix is the same: reduce only the right side again.
        for k in np.flatnonzero(~ok & ~bad):
            row = slice(k, k + 1)
            defect = rhs[row] - (jac[row] @ out[row, :, None])[..., 0]
            a, b, bad0, pivots, scale = reduced
            case = (a[:, row], b[:, row], bad0[row], pivots[row], scale[row])
            delta, failed, _ = _station_steps(be, jac[row], defect, split[row], wall, case)
            out[row] += delta
            bad[row] = failed | ~check(jac[row], rhs[row], out[row])
        if bad.any():
            # A failed local elimination need not mean a singular Newton
            # matrix. Retry just these cases with the full pivot search.
            idx = np.flatnonzero(bad)
            out[idx], bad[idx] = _newton_steps(be, J[idx], R[idx])
        return out, bad
    nb = int(R.shape[0])
    try:
        return be.host(be.solve(J, -R)), np.zeros(nb, dtype=bool)
    except be.singular_errors:
        pass
    out = np.zeros((nb, int(R.shape[1])))
    bad = np.zeros(nb, dtype=bool)
    for k in range(nb):
        try:
            out[k] = be.host(be.solve(J[k:k + 1], -R[k:k + 1]))[0]
        except be.singular_errors:
            bad[k] = True
    return out, bad


def _torch_module():
    """Return the torch module, or None when it cannot be imported."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency
        return None
    return torch


_TORCH = _torch_module()
#: Smallest matrix size of a host solve that uses the LU factorization of torch (see :func:`_host_solve`).
HOST_TORCH_MIN = 64
#: Batches of fewer matrices than this are solved one matrix at a time in :func:`_host_solve`.
HOST_LOOP_MAX = 8


def _host_solve(A, b):
    """Solve batched linear systems A x = b of host float64 arrays (b of shape (B, n)).

    With ``_FAST``, a matrix of at least HOST_TORCH_MIN unknowns uses the
    LU factorization of torch on the CPU (Intel MKL in the usual builds,
    with the threads of torch): for the Newton matrix (3 times the station
    count, about 570 unknowns) it was 3 to 4 times faster than
    numpy.linalg.solve with one OpenBLAS thread on a 12-core machine. Both
    are LU factorizations with partial pivoting, so the results agree to
    round-off. A singular matrix raises numpy.linalg.LinAlgError in both
    cases.
    """
    if _TORCH is None or not _FAST or A.shape[-1] < HOST_TORCH_MIN:
        return np.linalg.solve(A, b[..., None])[..., 0]
    At = _TORCH.from_numpy(np.ascontiguousarray(A))
    bt = _TORCH.from_numpy(np.ascontiguousarray(b))[..., None]
    try:
        if A.ndim == 3 and 1 < A.shape[0] < HOST_LOOP_MAX:
            # A small batch: one solve per matrix (each with the threads of torch) was faster than the
            # batched solve (2 matrices of 573 unknowns: 3.2 ms against 5.4 ms, measured).
            return np.stack([_TORCH.linalg.solve(At[k], bt[k])[..., 0].numpy() for k in range(A.shape[0])])
        return _TORCH.linalg.solve(At, bt)[..., 0].numpy()
    except _TORCH.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(str(exc)) from exc


class _Backend:
    """Array-module helper (numpy or torch)."""

    def __init__(self, xp, device=None, dtype=None):
        self.xp = xp
        self.torch = xp is not np
        self.device = device
        self.dtype = dtype if dtype is not None else (np.float64 if xp is np else xp.float64)
        #: Exceptions of a singular linear system on this backend.
        self.singular_errors = linalg_errors(xp)

    def arr(self, a, integer=False):
        """Return a host array as an array of this backend."""
        if not self.torch:
            return np.asarray(a, dtype=int if integer else np.float64)
        import torch

        if integer:
            return torch.as_tensor(np.asarray(a, dtype=np.int64), device=self.device)
        return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=self.dtype, device=self.device)

    def bool(self, a):
        """Return a host boolean array on this backend."""
        if not self.torch:
            return np.asarray(a, dtype=bool)
        import torch

        return torch.as_tensor(np.asarray(a, dtype=bool), device=self.device)

    def zeros(self, shape):
        """Return zeros."""
        if not self.torch:
            return np.zeros(shape)
        return self.xp.zeros(shape, dtype=self.dtype, device=self.device)

    def add_at(self, a, idx, vals):
        """Add values at an index tuple (accumulating)."""
        if not self.torch:
            np.add.at(a, idx, vals)
        else:
            a.index_put_(idx, vals, accumulate=True)

    def solve(self, A, b):
        """Solve batched linear systems A x = b (b of shape (B, n)); numpy arrays use :func:`_host_solve`."""
        if not self.torch:
            return _host_solve(A, b)
        from ventorum.gpu import linalg

        return linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)

    def solve_mat(self, A, b):
        """Solve batched linear systems A X = B (B of shape (B, n, k))."""
        if not self.torch:
            return np.linalg.solve(A, b)
        from ventorum.gpu import linalg

        return linalg.solve(A, b)

    def stack(self, arrays):
        """Stack arrays of this backend along a new first axis."""
        if not self.torch:
            return np.stack(arrays)
        return self.xp.stack(arrays)

    def host(self, a):
        """Return a host numpy array (float64)."""
        if not self.torch:
            return a
        return a.detach().cpu().numpy().astype(np.float64, copy=False)

    def host_fields(self, *fields):
        """Copy fields of one device evaluation to the host in one transfer."""
        if _host_float64(self):
            return tuple(self.host(a) for a in fields)
        flat = self.host(self.xp.cat([a.reshape(-1) for a in fields]))
        result = []
        offset = 0
        for a in fields:
            end = offset + a.numel()
            result.append(flat[offset:end].reshape(a.shape))
            offset = end
        return tuple(result)


class _HostBackend(_Backend):
    """numpy backend of the single-case host functions (host_edge, _shape_and_edge): plain numpy solves."""

    def solve(self, A, b):
        """Solve batched linear systems A x = b (b of shape (B, n)) with numpy."""
        return np.linalg.solve(A, b[..., None])[..., 0]


_NUMPY_BE = _HostBackend(np)
_buffers = threading.local()


def _jacobian_buffers(nbat: int, nst: int):
    """Return zeroed Jacobian arrays J (B, 3 n, 3 n) and Ju (B, 3 n, n), reused within a thread.

    The Jacobian of one evaluation is used until the next evaluation with
    the Jacobian of the same thread (the Newton step, the Levenberg-Marquardt
    fallback); no caller keeps it longer. Reusing the memory avoids the
    page faults of a new allocation of several megabytes at each Newton
    iteration (about 0.9 ms of 1.4 ms per evaluation, 161 nodes, measured).
    """
    key = (nbat, nst)
    if getattr(_buffers, "key", None) != key:
        _buffers.key = key
        _buffers.J = np.zeros((nbat, 3 * nst, 3 * nst))
        _buffers.Ju = np.zeros((nbat, 3 * nst, nst))
    else:
        _buffers.J.fill(0.0)
        _buffers.Ju.fill(0.0)
    return _buffers.J, _buffers.Ju


def _host_float64(be: _Backend) -> bool:
    """Return True when the arrays of a backend are host float64 arrays (numpy, or torch on the CPU)."""
    if not be.torch:
        return True
    # The device can be given as a string ("cpu") or as a torch.device.
    return be.device is not None and be.xp.device(be.device).type == "cpu" and be.dtype == be.xp.float64


def _trial_residuals(flat, Xd, UE, re_b, R):
    """Fill the residuals. Refuse only the trials that divide by zero."""
    try:
        _vnb.evaluate_residuals(*flat, Xd, UE, re_b, R)
    except ZeroDivisionError:
        # A float32 trial can round delta_star / theta to exactly one.
        # The line search and the damping step both refuse infinite norms.
        if len(R) == 1:
            R.fill(np.inf)
            return
        # Only on failure, evaluate each case separately. Keep the batch
        # indices in the interval, similarity and trailing-edge equations.
        for i, row in enumerate(R):
            row.fill(0.0)
            equations = [tuple(column[group[b] == i] for column in group)
                         for group, b in zip(flat, (1, 0, 0))]
            try:
                _vnb.evaluate_residuals(*equations, Xd, UE, re_b, R)
            except ZeroDivisionError:
                row.fill(np.inf)


def _evaluate(be: _Backend, lists: _Lists, Xd, UE, re_b, need_jac: bool):
    """Return the residuals (B, 3n) and the Jacobians in the (theta, delta_star, c, ue) variables.

    J (B, 3n, 3n) holds the derivatives with respect to the station values
    (theta, delta_star, c) at fixed ue; Ju (B, 3n, n) the derivatives with
    respect to the station edge velocities. With ``_FAST`` the compiled
    equations of :mod:`ventorum.panel2d.viscous_numba` are used: directly
    for host float64 arrays, through :func:`_evaluate_device` for torch
    arrays on a device or in float32. Otherwise the reference code
    :func:`_evaluate_reference` runs.
    """
    if not (_FAST and _vnb.HAVE_NUMBA) or variables is not _SEED_VARIABLES:
        # A replaced seed function (an instrumented run) also selects the reference code, which calls it.
        return _evaluate_reference(be, lists, Xd, UE, re_b, need_jac)
    if lists.flat is None:
        lists.flat = _vnb.flat_lists(lists)
    if not _host_float64(be):
        return _evaluate_device(be, lists, Xd, UE, re_b, need_jac)
    if be.torch:
        Xn = np.ascontiguousarray(Xd.detach().numpy())
        Un = np.ascontiguousarray(UE.detach().numpy())
        rn = np.ascontiguousarray(re_b.detach().numpy())
    else:
        Xn, Un, rn = np.ascontiguousarray(Xd), np.ascontiguousarray(UE), np.ascontiguousarray(re_b, dtype=np.float64)
    nbat, nst, _ = Xn.shape
    R = np.zeros((nbat, 3 * nst))
    if need_jac:
        J, Ju = _jacobian_buffers(nbat, nst)
        _vnb.evaluate(*lists.flat, Xn, Un, rn, R, J, Ju, True)
    else:
        J = Ju = None
        _trial_residuals(lists.flat, Xn, Un, rn, R)
    if be.torch:
        return tuple(None if a is None else be.xp.from_numpy(a) for a in (R, J, Ju))
    return R, J, Ju


def _evaluate_device(be: _Backend, lists: _Lists, Xd, UE, re_b, need_jac: bool):
    """Return the residuals and Jacobians of :func:`_evaluate` for torch arrays on a device or in float32.

    The equations run in the compiled kernels on the host in float64 (the
    station values are copied to the host). The residuals are copied back
    to the device; the Jacobians are copied as their nonzero entries (12 per
    equation row, :func:`ventorum.panel2d.viscous_numba.evaluate_coo`) and
    scattered into the dense device arrays. In float32 the values are
    rounded to float32. Pack each direction into one transfer. Only
    changes of the equation lists require a new scatter index array.
    """
    Xn, Un, rn = be.host_fields(Xd, UE, re_b)
    nbat, nst, _ = Xn.shape
    n3 = 3 * nst
    if not need_jac:
        R = np.zeros((nbat, n3))
        _trial_residuals(lists.flat, Xn, Un, rn, R)
        return be.arr(R), None, None
    key = str(be.device)
    if lists.coo is None or lists.coo[0] != key:
        offsets = _vnb._coo_offsets(lists.flat, nst)
        cut = 9 * (offsets.size // 12)
        index = be.arr(offsets, integer=True)
        lists.coo = (key, index[:cut], index[cut:])
    _, j, u = lists.coo
    nr = nbat * n3
    cut = nr + j.numel()
    values = np.empty(cut + u.numel())
    R = values[:nr].reshape(nbat, n3)
    R.fill(0.0)
    _vnb.evaluate_coo(*lists.flat, Xn, Un, rn, R, values[nr:cut].reshape(-1, 9), values[cut:].reshape(-1, 3))
    data = be.arr(values)
    J = be.zeros((nbat, n3, n3))
    Ju = be.zeros((nbat, n3, nst))
    J.view(-1).index_add_(0, j, data[nr:cut])
    Ju.view(-1).index_add_(0, u, data[cut:])
    return data[:nr].view(nbat, n3), J, Ju


def _evaluate_reference(be: _Backend, lists: _Lists, Xd, UE, re_b, need_jac: bool):
    """Return the residuals (B, 3n) and the Jacobians in the (theta, delta_star, c, ue) variables.

    J (B, 3n, 3n) holds the derivatives with respect to the station values
    (theta, delta_star, c) at fixed ue; Ju (B, 3n, n) the derivatives with
    respect to the station edge velocities.
    """
    xp = be.xp
    nb, nst, _ = Xd.shape
    R = be.zeros((nb, 3 * nst))
    J = be.zeros((nb, 3 * nst, 3 * nst)) if need_jac else None
    Ju = be.zeros((nb, 3 * nst, nst)) if need_jac else None
    for kind, lst in lists.kinds.items():
        if lst["b"].size == 0:
            continue
        bi = be.arr(lst["b"], True)
        g1 = be.arr(lst["g1"], True)
        g2 = be.arr(lst["g2"], True)
        dxi = be.arr(lst["dxi"])
        v = variables([Xd[bi, g1, 0], Xd[bi, g1, 1], Xd[bi, g1, 2], UE[bi, g1],
                       Xd[bi, g2, 0], Xd[bi, g2, 1], Xd[bi, g2, 2], UE[bi, g2]], xp=xp, derivatives=need_jac)
        re = re_b[bi]
        if kind in (eq.POST, eq.TRANSITION):
            nc, wf, onset = be.arr(lst["nc"]), be.arr(lst["wf"]), be.bool(lst["onset"])
        if kind == eq.POST:
            g0 = be.arr(lst["g0"], True)
            v = variables([Xd[bi, g1, 0], Xd[bi, g1, 1], Xd[bi, g1, 2], UE[bi, g1],
                           Xd[bi, g2, 0], Xd[bi, g2, 1], Xd[bi, g2, 2], UE[bi, g2],
                           Xd[bi, g0, 0], Xd[bi, g0, 1], Xd[bi, g0, 2], UE[bi, g0]], xp=xp, derivatives=need_jac)
            w = eq._coupled_fraction(tuple(v[8:]), v[3], be.arr(lst["dxi0"]), re, nc, wf, onset)
            r1, r2, r3 = eq._post_residuals(tuple(v[:4]), tuple(v[4:8]), dxi, re, w)
        elif kind == eq.TRANSITION:
            w = eq._coupled_fraction(tuple(v[:4]), v[7], dxi, re, nc, wf, onset)
            r1, r2, r3, _ = eq._transition_parts(tuple(v[:4]), tuple(v[4:]), dxi, re, nc, w)
        else:
            r1, r2, r3 = eq.interval_residuals(kind, tuple(v[:4]), tuple(v[4:]), dxi, re)
        cols = ((0, g1, 0), (1, g1, 1), (2, g1, 2), (4, g2, 0), (5, g2, 1), (6, g2, 2))
        if kind == eq.POST:
            cols = cols + ((8, g0, 0), (9, g0, 1), (10, g0, 2))
        for k, r in enumerate((r1, r2, r3)):
            row = 3 * g2 + k
            R[bi, row] = r.val
            if need_jac:
                for j, gc, jc in cols:
                    be.add_at(J, (bi, row, 3 * gc + jc), r.der[..., j])
                be.add_at(Ju, (bi, row, g1), r.der[..., 3])
                be.add_at(Ju, (bi, row, g2), r.der[..., 7])
                if kind == eq.POST:
                    be.add_at(Ju, (bi, row, g0), r.der[..., 11])
    sm = lists.sim
    if sm["b"].size:
        bi = be.arr(sm["b"], True)
        g = be.arr(sm["g"], True)
        gu = be.arr(sm["gu"], True)
        gl = be.arr(sm["gl"], True)
        v = variables([Xd[bi, g, 0], Xd[bi, g, 1], Xd[bi, g, 2], UE[bi, gu], UE[bi, gl]], xp=xp, derivatives=need_jac)
        a = (be.arr(sm["cu"]) * v[3] + be.arr(sm["cl"]) * v[4]) / be.arr(sm["ds"])
        for k, r in enumerate(eq.similarity_residuals(v[0], v[1], v[2], a, re_b[bi])):
            row = 3 * g + k
            R[bi, row] = r.val
            if need_jac:
                for j in range(3):
                    be.add_at(J, (bi, row, 3 * g + j), r.der[..., j])
                be.add_at(Ju, (bi, row, gu), r.der[..., 3])
                be.add_at(Ju, (bi, row, gl), r.der[..., 4])
    te = lists.te
    if te["b"].size:
        bi = be.arr(te["b"], True)
        gu = be.arr(te["gu"], True)
        gl = be.arr(te["gl"], True)
        gw = be.arr(te["gw"], True)
        v = variables([Xd[bi, gu, 0], Xd[bi, gu, 1], Xd[bi, gu, 2], UE[bi, gu],
                       Xd[bi, gl, 0], Xd[bi, gl, 1], Xd[bi, gl, 2], UE[bi, gl],
                       Xd[bi, gw, 0], Xd[bi, gw, 1], Xd[bi, gw, 2]], xp=xp,
                      derivatives=need_jac)
        res = eq.trailing_edge_residuals(tuple(v[0:4]), tuple(v[4:8]), tuple(v[8:11]), be.arr(te["gap"]),
                                         re_b[bi], be.bool(te["tu"]), be.bool(te["tl"]))
        cols = ((0, gu, 0), (1, gu, 1), (2, gu, 2), (4, gl, 0), (5, gl, 1), (6, gl, 2),
                (8, gw, 0), (9, gw, 1), (10, gw, 2))
        for k, r in enumerate(res):
            row = 3 * gw + k
            R[bi, row] = r.val
            if need_jac:
                for j, gc, jc in cols:
                    be.add_at(J, (bi, row, 3 * gc + jc), r.der[..., j])
                be.add_at(Ju, (bi, row, gu), r.der[..., 3])
                be.add_at(Ju, (bi, row, gl), r.der[..., 7])
    return R, J, Ju


def _rank2_solver(be: _Backend, D, S, x2):
    """Return a function that solves (I - D diag(S x2)) y = b for a batch.

    S (B, n) marks the two delta_star stations of each case (the first
    station of each side, see :func:`_dstar_mask`), so the matrix is the
    identity minus a rank-2 update: I - U E^T with U = D[:, k] x2[k] (n x 2)
    and E the two unit columns of the stations k. The Sherman-Morrison-
    Woodbury formula gives the solution
    y = b + U (I_2 - E^T U)^-1 E^T b with one 2 x 2 solve per case
    instead of an LU factorization of the n x n matrix (W. W. Hager,
    "Updating the inverse of a matrix", SIAM Review 31(2), 1989, pp.
    221-239). The 2 x 2 matrix is singular exactly when the n x n matrix
    is singular (the determinant identity), and its solve raises the same
    linear-algebra error. The result agrees with the LU solve to round-off.

    The returned function takes b of shape (B, n) or (B, n, m).
    """
    xp = be.xp
    nbat, n = x2.shape
    if be.torch:
        k = xp.stack([S.argmax(-1), (n - 1) - S.flip(-1).argmax(-1)], -1)
        U = xp.gather(D, 2, k[:, None, :].expand(nbat, n, 2)) * xp.gather(x2, 1, k)[:, None, :]
        C = xp.eye(2, dtype=U.dtype, device=U.device)[None] - xp.gather(U, 1, k[:, :, None].expand(nbat, 2, 2))

        def rows(Y):
            return xp.gather(Y, 1, k[:, :, None].expand(nbat, 2, Y.shape[-1]))
    else:
        k = np.stack([S.argmax(-1), (n - 1) - S[..., ::-1].argmax(-1)], -1)
        ar = np.arange(nbat)[:, None]
        U = np.swapaxes(D[ar, :, k], 1, 2) * x2[ar, k][:, None, :]
        C = np.eye(2)[None] - U[ar, k, :]

        def rows(Y):
            return Y[ar, k]

    def apply(b):
        if b.ndim == 2:
            Y = b[..., None]
            return (Y + U @ be.solve(C, rows(Y)[..., 0])[..., None])[..., 0]
        return b + U @ be.solve_mat(C, rows(b))

    return apply


def _edge(be: _Backend, ue_inv, D, X, S):
    """Return the station edge velocities and a solver of the matrix A of the mixed variables.

    A = I - D diag(S x2). The solver takes right-hand sides of shape (B, n)
    or (B, n, m). With ``_FAST`` it uses the rank-2 form of A (see
    :func:`_rank2_solver`); otherwise the LU solve of A.
    """
    x2 = X[:, :, 1]
    rhs = ue_inv + (D @ ((1.0 - S) * x2)[:, :, None])[:, :, 0]
    if _FAST:
        solver = _rank2_solver(be, D, S, x2)
        return solver(rhs), solver
    n = x2.shape[-1]
    eye = be.zeros((n, n))
    idx = be.arr(np.arange(n), True)
    eye[idx, idx] = 1.0
    A = eye[None] - D * (S * x2)[:, None, :]
    return be.solve(A, rhs), (lambda b: be.solve_mat(A, b) if b.ndim == 3 else be.solve(A, b))


#: The edge solve that the Newton loop hands to the next :func:`_residual_m` call of the same thread (see
#: :func:`_held_edge`).
_edge_hand = threading.local()


def _same_values(be: _Backend, a, b) -> bool:
    """Return True when two arrays of a backend have the same shape and the same values (NaN never matches)."""
    if a.shape != b.shape:
        return False
    if be.torch:
        return bool(be.xp.equal(a, b))
    return bool(np.array_equal(a, b))


def _held_edge(be: _Backend, ue_inv, D, X, S):
    """Return the result of :func:`_edge`, or the result that the Newton loop holds for the same inputs.

    Before the structure update of an iteration the Newton loop solves the
    edge velocities of the current state. When the update changes nothing,
    the residual evaluation that follows has the same inputs: the same
    ue_inv, D and S objects (the loop keeps them while the structure and
    omega do not change) and the same station values. The held result is
    then the same as a new solve. The hand-over is used once.
    """
    held = getattr(_edge_hand, "held", None)
    if held is not None:
        _edge_hand.held = None
        ui0, D0, S0, X0, result = held
        if ui0 is ue_inv and D0 is D and S0 is S and _same_values(be, X0, X):
            return result
    return _edge(be, ue_inv, D, X, S)


def _residual_m(be: _Backend, lists: _Lists, X, ue_inv, D, re_b, S, drop_b, drop_g, need_jac: bool):
    """Return R, the Jacobian in the station variables and ue.

    The second variable is m (mass defect) or, where S is 1, delta_star.
    ue solves (I - D diag(S delta_star)) ue = ue_inv + D ((1 - S) m) and
    delta_star = m / ue at the mass-defect stations. The rows of a dropped
    stagnation node hold the identity (its variables do not change).
    The edge solve comes from :func:`_held_edge`.
    """
    x2 = X[:, :, 1]
    UE, a_solve = _held_edge(be, ue_inv, D, X, S)
    safe = UE * 1.0
    if drop_b.size:
        db = be.arr(drop_b, True)
        dg = be.arr(drop_g, True)
        safe[db, dg] = 1.0
    Xd = X * 1.0
    Xd[:, :, 1] = S * x2 + (1.0 - S) * x2 / safe
    if drop_b.size:
        Xd[db, dg, 1] = 2.0 * X[db, dg, 0]
    R, J, Ju = _evaluate(be, lists, Xd, UE, re_b, need_jac)
    if not need_jac:
        return R, None, UE
    coef = S * UE + (1.0 - S)
    M = a_solve(D * coef[:, None, :])
    dd_dx = S + (1.0 - S) / safe
    dd_du = -(1.0 - S) * x2 / (safe * safe)
    Jm = None
    if _FAST and _host_float64(be) and (_ktn.is_enabled() or _vnb.HAVE_NUMBA):
        # The same terms, with the product by M over the nonzero entries of each row only (see
        # ventorum.panel2d.viscous_numba.newton_matrix); J is changed in place and returned.
        h = [a.numpy() if be.torch else a for a in (J, Ju, dd_dx, dd_du, M)]
        if _ktn.is_enabled() and h[0].flags.c_contiguous:
            _ktn.newton_matrix_inplace(h[0], h[1], h[2], h[3], h[4])
            Jm = J
        elif _vnb.HAVE_NUMBA:
            _vnb.newton_matrix(h[0], h[1], *(np.ascontiguousarray(a) for a in h[2:]))
            Jm = J
    if Jm is None:
        Jd = J[:, :, 1::3]
        Jm = J * 1.0
        Jm[:, :, 1::3] = Jd * dd_dx[:, None, :] + (Ju + Jd * dd_du[:, None, :]) @ M
    if drop_b.size:
        for k in range(3):
            Jm[db, 3 * dg + k, :] = 0.0
            Jm[db, 3 * dg + k, 3 * dg + k] = 1.0
    return R, Jm, UE


# ---------------------------------------------------------------------------
# First estimate by a direct march
# ---------------------------------------------------------------------------


def _law(coupling, g):
    """Return the local interaction law (a, d) of station g, or None (direct mode).

    ue_g = a + d ue_g delta_star_g, with the mass defects of the other
    stations held at their current values.
    """
    if coupling is None:
        return None
    ui, D, mm = coupling
    a = ui[g] + D[g] @ mm - D[g, g] * mm[g]
    return np.array([a]), np.array([D[g, g]])


def _march_side(setup: CaseSetup, nodes_idx, ue, a, side: int, coupling=None):
    """March one side for the first estimate (see :func:`_march_side_reference`).

    With ``_FAST`` the march runs in :func:`ventorum.panel2d.viscous_numba.march_side`
    (the same equations and steps, compiled); otherwise in the reference
    code. The arguments and the results are those of
    :func:`_march_side_reference`.
    """
    if not (_FAST and _vnb.HAVE_NUMBA):
        return _march_side_reference(setup, nodes_idx, ue, a, side, coupling)
    hs = mr.stagnation_shape_factor()
    f0 = float(cl.laminar_cf_factor(hs)[0])
    dxi, _ = _side_geometry(setup, nodes_idx)
    jf, wfv = _forced_interval(setup, side, nodes_idx)
    ue = np.array(ue, dtype=float)
    if coupling is None:
        empty = np.zeros(1)
        ui, D, mm = empty, np.zeros((1, 1)), empty
    else:
        ui, D, mm = coupling
    out, itr = _vnb.march_side(np.ascontiguousarray(nodes_idx, dtype=np.int64), ue, float(a), float(setup.re_l),
                               float(hs), f0, np.ascontiguousarray(dxi, dtype=np.float64), float(setup.ncrit),
                               -1 if jf is None else int(jf), float(wfv), coupling is not None,
                               np.ascontiguousarray(ui, dtype=np.float64), np.ascontiguousarray(D, dtype=np.float64),
                               mm)
    return out, int(itr), ue


def _march_side_reference(setup: CaseSetup, nodes_idx, ue, a, side: int, coupling=None):
    """March one side for the first estimate (numpy reference code).

    Returns the station values (theta, delta_star, c), the position of the
    last laminar station and the edge velocities of the march. In direct
    mode (``coupling`` None) the edge velocity is ``ue``. With ``coupling``
    = (ue_inv, D, m) each station follows the local interaction law of a
    quasi-simultaneous method (Veldman 2009): its edge velocity is
    ue_inv + D m with the mass defects of the other stations held at their
    current values (``m`` is updated in place as the march proceeds). The
    local law removes the singularity of the direct mode at separation.
    Past a separation point (or a failed station) the march continues with
    H frozen; this is a first estimate only.
    """
    re = setup.re_l
    m = len(nodes_idx)
    ue = np.array(ue, dtype=float)
    out = np.zeros((m, 3))
    hs = mr.stagnation_shape_factor()
    f0 = float(cl.laminar_cf_factor(hs)[0])
    th0 = np.sqrt(f0 / ((2.0 + hs) * re * a))
    out[0] = (th0, hs * th0, 0.0)
    if coupling is not None:
        g0 = nodes_idx[0]
        _march_edge(coupling, _law(coupling, g0), ue, 0, g0, hs * th0)
    dxi, _ = _side_geometry(setup, nodes_idx)
    jf, wfv = _forced_interval(setup, side, nodes_idx)
    turb = False
    itr = m - 1
    h_frozen = None
    one = np.array([re])
    # A rejected trial step of the station Newton gives non-finite values
    # (log or sqrt of a negative value, overflow). The march tests them with
    # the ok flag, so numpy must not warn about them.
    with np.errstate(all="ignore"):
        for j in range(m - 1):
            g = nodes_idx[j + 1]
            law = _law(coupling, g)
            st1 = tuple(np.array([v]) for v in (out[j, 0], out[j, 1], out[j, 2], ue[j]))
            u2 = np.array([ue[j + 1]])
            dx = np.array([dxi[j]])
            if not turb:
                r1 = float(_laminar_rate(setup, out[j, 0], out[j, 1], ue[j]))
                forced = jf is not None and jf == j
                if out[j, 2] + dxi[j] * r1 >= setup.ncrit or forced:
                    g_c = _ctau_start(setup, out[j, 0], out[j, 1], ue[j])
                    t, d, c, ok, _ = mr.station_newton(eq.TRANSITION, st1, u2, dx, one, (st1[0], st1[1], g_c),
                                                       ncrit=np.array([setup.ncrit]),
                                                       w_forced=np.array([wfv if forced else 2.0]), law=law)
                    turb = True
                    itr = j
                    h_frozen = None
                    if not (ok[0] and d[0] / t[0] < 4.0):
                        h_frozen = min(out[j, 1] / out[j, 0], 2.5)
                        st1t = (st1[0], st1[1], g_c, st1[3])
                        t, d, c, ok, _ = mr.station_newton(eq.TURBULENT, st1t, u2, dx, one, (st1[0], st1[1], g_c),
                                                           h_fix=np.array([h_frozen]), law=law)
                    out[j + 1] = (t[0], d[0], c[0]) if ok[0] else (out[j, 0], out[j, 1], g_c[0])
                    _march_edge(coupling, law, ue, j + 1, g, out[j + 1, 1])
                    continue
                kind = eq.LAMINAR
            else:
                kind = eq.TURBULENT
            hf = None if h_frozen is None else np.array([h_frozen])
            t, d, c, ok, _ = mr.station_newton(kind, st1, u2, dx, one, (st1[0], st1[1], st1[2]), h_fix=hf, law=law)
            u_new = ue[j + 1] if law is None else law[0][0] / max(1.0 - law[1][0] * d[0], 0.1)
            hsep = 4.0 if kind == eq.LAMINAR else float(cl.separation_shape_factor(u_new * t[0] * re)[0])
            if hf is None and not (ok[0] and d[0] / t[0] < hsep):
                h_frozen = min(out[j, 1] / out[j, 0], hsep - 0.2)
                t, d, c, ok, _ = mr.station_newton(kind, st1, u2, dx, one, (st1[0], st1[1], st1[2]),
                                                   h_fix=np.array([h_frozen]), law=law)
            out[j + 1] = (t[0], d[0], c[0]) if ok[0] else (out[j, 0] * 1.01, out[j, 1] * 1.01, out[j, 2])
            _march_edge(coupling, law, ue, j + 1, g, out[j + 1, 1])
    return out, itr, ue


def _march_edge(coupling, law, ue, k, g, ds):
    """Set the edge velocity and the mass defect of a marched station (interaction law only)."""
    if coupling is None:
        return
    den = 1.0 - law[1][0] * ds
    if law[0][0] > 0.0 and den > 0.1:
        ue[k] = law[0][0] / den
    coupling[2][g] = ue[k] * ds


def initial_state(setup: CaseSetup, sweeps: int = 0, relax: float | None = None, *,
                  extend: bool = True) -> CaseState:
    """Return the first estimate of a case from marches on the inviscid edge velocity.

    Parameters
    ----------
    setup : CaseSetup
        Case data.
    sweeps : int
        0: direct marches on the inviscid edge velocity. k > 0: up to k
        sweeps of quasi-simultaneous marches (see :func:`_march_side`)
        over both sides and the wake; the edge velocities then include the
        displacement effect and the march passes separation points. Each
        sweep after the first uses the mass defects of the previous sweep,
        under-relaxed by QS_RELAX: m = m_prev + QS_RELAX (m_sweep -
        m_prev). The start is the sweep whose state has the smallest
        largest absolute residual of the coupled equations at omega = 1
        (see :func:`start_residual`); the sweeps can oscillate, so the last
        sweep is not always the best one. While no sweep gives a finite
        residual, up to QS_EXTRA_SWEEPS more sweeps run (the same
        sequence) when ``extend`` is true: a sweep set with no finite
        residual is not a usable start.
    relax : float, optional
        Under-relaxation factor of the mass defects between the sweeps [-]
        (QS_RELAX when None). 1 gives the plain sweeps.
    extend : bool, optional
        Extend an unusable sweep set (default True). The angle probe keeps
        the extension: it is the only first estimate without another
        attempt of its own. The cold start and the restart pass False:
        they have other attempts as fallback, and an extra sweep there
        changed the work counters of a case that converges (see the parity
        test of the closed NACA 4412 at 4 deg).

    Returns
    -------
    CaseState
        Station variables (theta, m, c) and structure.
    """
    s = setup.sys
    panel = _find_stagnation(s.gamma_inv, None)
    i_s, drop = _canonical(panel, _drop_node(s.gamma_inv, panel, s.s))
    st = CaseState(np.zeros((setup.n_st, 3)), i_s, drop, [0, 0], panel)
    ue_inv, D = _coupling_matrices(setup, st)
    up, lo = _sides(setup, st)
    if st.drop >= 0:
        a_u = ue_inv[up[0]] / (s.s[st.drop] - s.s[up[0]])
        a_l = ue_inv[lo[0]] / (s.s[lo[0]] - s.s[st.drop])
    else:
        a_u = a_l = (ue_inv[up[0]] + ue_inv[lo[0]]) / (s.s[st.i_s + 1] - s.s[st.i_s])
    n = setup.n
    mm = np.zeros(setup.n_st)
    coupling = None if sweeps <= 0 else (ue_inv, D, mm)
    one = np.array([setup.re_l])
    beta = QS_RELAX if relax is None else float(relax)
    best = None
    limit = max(sweeps, 1)
    extra = QS_EXTRA_SWEEPS if sweeps > 0 and extend else 0
    extending = extra == 0
    for k_sweep in range(limit + extra):
        if not extending and k_sweep == limit:
            # The requested sweeps gave a usable start: no extra sweep.
            extending = best is None or not np.isfinite(best[0])
            if not extending:
                break
        m_prev = mm.copy()
        xu, itr_u, uu = _march_side(setup, up, ue_inv[up], a_u, 0, coupling)
        xl, itr_l, ul = _march_side(setup, lo, ue_inv[lo], a_l, 1, coupling)
        xd = np.zeros((setup.n_st, 3))
        ue_all = ue_inv.copy()
        xd[up] = xu
        xd[lo] = xl
        ue_all[up] = uu
        ue_all[lo] = ul
        st.itr = [itr_u, itr_l]
        if st.drop >= 0:
            xd[st.drop] = xu[0]
        tu, tl = xu[-1], xl[-1]

        def ctau(x, ue_, turb):
            return x[2] ** 2 if turb else float(_ctau_start(setup, x[0], x[1], ue_)[0]) ** 2

        cu = ctau(tu, uu[-1], itr_u < len(up) - 1)
        cl_ = ctau(tl, ul[-1], itr_l < len(lo) - 1)
        thw = tu[0] + tl[0]
        # First wake station as in eq.trailing_edge_residuals.
        # Drela (1989), eq. (29), weights Ctau by momentum thickness.
        xd[n] = (thw, tu[1] + tl[1] + s.te_gap, np.sqrt((tu[0] * cu + tl[0] * cl_) / thw))
        if coupling is not None:
            _march_edge(coupling, _law(coupling, n), ue_all, n, n, xd[n, 1])
        compiled = _FAST and _vnb.HAVE_NUMBA
        if compiled:
            ui_c, D_c, mm_c = coupling if coupling is not None else (np.zeros(1), np.zeros((1, 1)), np.zeros(1))
            _vnb.march_wake(xd, ue_all, n, np.ascontiguousarray(s.wake_len[:setup.nw - 1], dtype=np.float64),
                            float(setup.re_l), coupling is not None, ui_c, D_c, mm_c)
        with np.errstate(all="ignore"):  # Rejected trial steps, see _march_side.
            for j in range(0 if compiled else setup.nw - 1):
                g1, g2 = n + j, n + j + 1
                law = _law(coupling, g2)
                st1 = (np.array([xd[g1, 0]]), np.array([xd[g1, 1]]), np.array([xd[g1, 2]]), np.array([ue_all[g1]]))
                t, d, c, ok, _ = mr.station_newton(eq.WAKE, st1, np.array([ue_all[g2]]), np.array([s.wake_len[j]]),
                                                   one, st1[:3], law=law)
                xd[g2] = (t[0], d[0], c[0]) if ok[0] else xd[g1]
                _march_edge(coupling, law, ue_all, g2, g2, xd[g2, 1])
        if coupling is None:
            break
        if k_sweep > 0:
            mm[:] = m_prev + beta * (mm - m_prev)
        trial = st.copy()
        to_mixed(setup, trial, xd, ue_all)
        r = start_residual(setup, trial)
        if best is None or r < best[0]:
            best = (r, xd.copy(), ue_all.copy(), list(st.itr))
    if best is not None:
        _, xd, ue_all, st.itr = best
    to_mixed(setup, st, xd, ue_all)
    return st


def start_residual(setup: CaseSetup, st: CaseState) -> float:
    """Return the largest absolute residual of a first estimate at omega = 1 [-].

    As at the start of :func:`newton_solve`, a state whose residual is not
    finite (or whose edge velocity is not positive at a station) gets one
    update of the stagnation structure first, on a copy. The value is inf
    when the residual is still not finite, when an edge velocity is not
    positive or when a linear system is singular.

    Parameters
    ----------
    setup : CaseSetup
        Case data.
    st : CaseState
        First estimate (not changed).

    Returns
    -------
    float
        Largest absolute residual [-], or inf.
    """
    r = _residual_at_one(setup, st)
    if np.isfinite(r):
        return r
    trial = st.copy()
    try:
        _update_structure(setup, trial, 1.0, transition=False)
    except np.linalg.LinAlgError:
        return float("inf")
    return _residual_at_one(setup, trial)


def _residual_at_one(setup: CaseSetup, st: CaseState) -> float:
    """Return the largest absolute residual of a state at omega = 1 (inf: not finite, ue <= 0, singular)."""
    try:
        ue_inv, D = _coupling_matrices(setup, st)
        S = _dstar_mask(setup, st).astype(float)
        lists = _build_lists([setup], [st])
        drop_b = np.array([0] if st.drop >= 0 else [], dtype=int)
        drop_g = np.array([st.drop] if st.drop >= 0 else [], dtype=int)
        with np.errstate(all="ignore"):
            R, _, UE = _residual_m(_Backend(np), lists, st.x[None], ue_inv[None], D[None],
                                   np.array([setup.re_l]), S[None], drop_b, drop_g, False)
    except np.linalg.LinAlgError:
        return float("inf")
    R = np.asarray(R)
    UE = np.asarray(UE)
    if not (np.all(np.isfinite(R)) and np.all(UE[0][_station_mask(setup, st)] > 0.0)):
        return float("inf")
    return float(np.max(np.abs(R)))


# ---------------------------------------------------------------------------
# Structure updates
# ---------------------------------------------------------------------------


def _find_stagnation(gamma, i_old):
    """Return the stagnation panel index i: gamma[i] > 0 >= gamma[i + 1]."""
    cand = np.nonzero((gamma[:-1] > 0.0) & (gamma[1:] <= 0.0))[0]
    if cand.size == 0:
        return int(np.argmin(np.abs(gamma[:-1])))
    ref = 0.5 * len(gamma) if i_old is None else i_old
    return int(cand[np.argmin(np.abs(cand - ref))])


def _canonical(i_s, drop):
    """Return the stagnation panel index in canonical form (i_s = drop - 1 when a node is dropped)."""
    return (drop - 1, drop) if drop >= 0 else (i_s, drop)


def _stagnation_distance(gamma, i_s, s):
    """Return the nearer interior node and its distance in units of the next interval [-].

    Interpolate the zero of the signed edge speed ratio on the panel
    (Fidkowski 2022, sec. IV.C). Use arc lengths s [m] on each side.
    """
    w = gamma[i_s] / (gamma[i_s] - gamma[i_s + 1])
    ds = s[i_s + 1] - s[i_s]
    upper = w * ds / (s[i_s] - s[i_s - 1]) if i_s >= 1 else np.inf
    lower = (1.0 - w) * ds / (s[i_s + 2] - s[i_s + 1]) if i_s + 2 < len(s) else np.inf
    return (int(i_s), upper) if upper <= lower else (int(i_s + 1), lower)


def _drop_node(gamma, i_s, s):
    """Return the node that is too close to the stagnation point to be a station, or -1.

    The stagnation point divides the panel (i_s, i_s + 1) at the fraction
    w = gamma[i_s] / (gamma[i_s] - gamma[i_s + 1]). A first station closer
    to the stagnation point than STAGNATION_DROP times its next interval
    would make the logarithmic differences of the next interval
    ill-conditioned (ue nearly zero); that node is then not a station (its
    mass defect is zero) and the side starts at the next node.
    """
    node, distance = _stagnation_distance(gamma, i_s, s)
    return node if distance <= STAGNATION_DROP + STAGNATION_TIE else -1


def _gamma_total(setup: CaseSetup, st: CaseState, omega: float = 1.0):
    """Return the total nodal gamma of the current state."""
    _, _, m = host_edge(setup, st, omega)
    return _gamma_from_mass(setup, st, omega, m)


def _gamma_from_mass(setup, st, omega, m):
    """Return the nodal gamma [-] from the station mass defects [m]."""
    sigma = _source_matrix(setup, st) @ m
    return setup.sys.gamma_inv + omega * (setup.sys.gamma_src @ sigma)


def _n_increase(setup, xa, xb, dsa, dsb, ua, ub, dxi):
    """Return the laminar increase of N between two station states (values)."""
    va = variables([np.array([xa[0]]), np.array([dsa]), np.array([xa[2]]), np.array([ua])])
    vb = variables([np.array([xb[0]]), np.array([dsb]), np.array([0.0]), np.array([ub])])
    nb = eq.laminar_n_prediction(tuple(va), tuple(vb), np.array([dxi]), setup.re_l)
    return float(nb.val[0]) - xa[2]


def to_mixed(setup: CaseSetup, st: CaseState, xd, ue_est):
    """Set the station variables of a state from (theta, delta_star, c) values.

    The second variable is delta_star at the first station of each side and
    the mass defect delta_star * ue_est elsewhere (zero at a dropped node).
    """
    S = _dstar_mask(setup, st)
    mask = _station_mask(setup, st)
    x = np.array(xd, dtype=float)
    x[:, 1] = np.where(S, xd[:, 1], np.where(mask, xd[:, 1] * np.abs(ue_est), 0.0))
    st.x = x


def _update_structure(setup: CaseSetup, st: CaseState, omega: float = 1.0, transition: bool = True,
                      pre=None, *, fixed_drop=None, provisional=False, predict=True) -> bool:
    """Update the stagnation point and (when asked) the transition intervals; return True on a change.

    ``pre`` holds (ue, delta_star, gamma) of the state when the caller has
    them (the batched solver computes them on its device). Only the
    comparison of two station sets specifies a fixed node choice. A
    provisional update can keep an omission until the convergence test.
    With predict=False keep the upstream estimate until a side needs
    the local laminar prediction. Always recheck an active prediction.
    """
    changed = False
    if pre is None:
        ue, ds, mass = host_edge(setup, st, omega)
        gam = _gamma_from_mass(setup, st, omega, mass)
    else:
        ue, ds, gam = pre
    panel = _find_stagnation(gam, st.panel)
    # A change on the same panel also invalidates the Newton equations.
    # Use the same transfer of the boundary layer for a drop and a restoration.
    drop = _drop_node(gam, panel, setup.sys.s)
    if fixed_drop in (-1, panel, panel + 1):
        drop = fixed_drop
    elif provisional and st.drop >= 0 and panel == st.panel:
        # Avoid repeated switches during the iteration. The final check
        # uses the converged zero and can restore this node.
        drop = st.drop
    st.panel = panel
    i_new, d_new = _canonical(panel, drop)
    if i_new != st.i_s or d_new != st.drop:
        xd = st.x.copy()
        xd[:, 1] = ds
        old_up, old_lo = _sides(setup, st)
        st.i_s, st.drop = i_new, d_new
        up, lo = _sides(setup, st)
        for side, (new, old) in enumerate(((up, old_up), (lo, old_lo))):
            moved = new[~np.isin(new, old)]
            if moved.size:
                stay = new[np.isin(new, old)]
                ref = stay[0] if stay.size else new[0]
                xd[moved] = xd[ref]
                xd[moved, 2] = 0.0
            st.itr[side] = int(np.clip(st.itr[side] + moved.size - np.sum(~np.isin(old, new)), 0, len(new) - 1))
        if st.drop >= 0:
            xd[st.drop] = xd[up[0]]
        # Edge-velocity estimate for the new structure: |gamma| at the nodes
        # (continuous when a node changes side), the old values in the wake.
        ue_est = np.concatenate([np.abs(gam), ue[setup.n:]])
        to_mixed(setup, st, xd, ue_est)
        ue, ds, _ = host_edge(setup, st, omega)
        changed = True
    up, lo = _sides(setup, st)
    onset = list(st._onset)
    for side, nodes_idx in enumerate((up, lo)):
        if not transition:
            continue
        m = len(nodes_idx)
        itr = st.itr[side]
        dxi, _ = _side_geometry(setup, nodes_idx)
        xs = st.x[nodes_idx]
        us = ue[nodes_idx]
        stop = min(itr + 1, m - 1)
        check = predict or onset[side]
        onset[side] = False
        if _FAST and _vnb.HAVE_NUMBA:
            # The same values in one compiled loop (the closures agree with numpy to round-off).
            rate, possible = _vnb.transition_rates(xs, ds[nodes_idx], us, stop, float(setup.re_l), float(setup.ncrit),
                                                   dxi)
        else:
            with np.errstate(all="ignore"):  # A station out of the closure range gives NaN: no transition there.
                th = xs[:stop, 0]
                h = ds[nodes_idx[:stop]] / th
                growth = tr.amplification_rate(h)[0] * tr.growth_factor(h)[0] / th
                active = us[:stop] * th * setup.re_l > tr.critical_re_theta(h)[0]
                rate = np.where(active, growth, 0.0)
                possible = ~active & (growth > 0.0) & (xs[:stop, 2] + dxi[:stop] * growth >= setup.ncrit)
        jf, _ = _forced_interval(setup, side, nodes_idx)
        new = m - 1
        first = 0
        if _FAST and _vnb.HAVE_NUMBA:
            first = _vnb._first_transition(xs, dxi, rate, possible, itr, setup.ncrit, EPS_W,
                                           -1 if jf is None else jf, check)
        for j in range(first, stop):
            # The band EPS_W keeps the current interval at a tie (see EPS_W).
            band = (-EPS_W if j == itr else EPS_W) * dxi[j] * rate[j]
            if check and possible[j] and xs[j, 2] < setup.ncrit:
                with np.errstate(all="ignore"):
                    w = _onset_fraction(setup, xs[j], ds[nodes_idx[j]], us[j], us[j + 1], dxi[j])
                if w <= (1.0 + EPS_W if j == itr else 1.0 - EPS_W):
                    onset[side] = True
                    new = j
                    break
            if xs[j, 2] + dxi[j] * rate[j] >= setup.ncrit + band or (jf is not None and j == jf):
                new = j
                break
        if new == m - 1 and itr < m - 1:
            # The transition point left its interval downstream. The new
            # interval is estimated with the growth rate of the last laminar
            # station held constant (the stations downstream are turbulent,
            # so their laminar rate is not known); the N of the stations that
            # become laminar follow the same estimate.
            need = setup.ncrit - xs[itr, 2]
            xi = np.concatenate([[0.0], np.cumsum(dxi[itr:])])
            if rate[itr] > 0.0:
                reach = np.nonzero(xi[1:] * rate[itr] >= need)[0]
                new = itr + 1 + (int(reach[0]) - 1 if reach.size else m)
                new = int(min(max(new, itr + 1), m - 1))
            else:
                new = itr + 1
            for k in range(itr + 1, new + 1):
                st.x[nodes_idx[k], 2] = (min(xs[itr, 2] + rate[itr] * xi[k - itr], setup.ncrit - 1e-9)
                                         if rate[itr] > 0.0 else xs[itr, 2])
        if new != itr:
            if new < itr:
                g = nodes_idx[new + 1:itr + 1]
                with np.errstate(all="ignore"):
                    st.x[g, 2] = _ctau_start(setup, st.x[g, 0], ds[g], ue[g])
            st.itr[side] = new
            changed = True
    if tuple(onset) != st._onset:
        st._onset = tuple(onset)
        changed = True
    return changed


# ---------------------------------------------------------------------------
# Newton iteration
# ---------------------------------------------------------------------------


def _shape_and_edge(x, ui, D, S, mask):
    """Return the edge velocities and shape factors of station values (numpy).

    With ``_FAST`` the compiled kernel
    :func:`ventorum.panel2d.viscous_numba.shape_and_edge` computes the same
    formulas (the sums run in a different order: round-off only).
    """
    if _FAST and _vnb.HAVE_NUMBA:
        u, h, singular = _vnb.shape_and_edge(x, ui, D, S, mask)
        if singular:
            raise np.linalg.LinAlgError("Singular matrix")
        return u, h
    rhs = ui + D @ ((1.0 - S) * x[:, 1])
    if _FAST:
        u = _rank2_solver(_NUMPY_BE, D[None], S[None], x[None, :, 1])(rhs[None])[0]
    else:
        A = np.eye(len(x)) - D * (S * x[:, 1])[None, :]
        u = np.linalg.solve(A, rhs)
    us = np.where(mask, u, 1.0)
    return u, (S * x[:, 1] + (1.0 - S) * x[:, 1] / us) / x[:, 0]


def _limit_step(setup, st, x0, d, ui, D, S, mask):
    """Return the step factor of a Newton or Levenberg-Marquardt step.

    theta, m (or delta_star) and sqrt(Ctau) fall by at most 50 % and rise
    by at most 200 %, H - 1 falls by at most 50 % and ue stays positive.
    With ``_FAST`` the whole backtracking loop runs in the compiled kernel
    :func:`ventorum.panel2d.viscous_numba.limit_step` (the same rule; the
    edge velocities agree to round-off). A singular edge system raises
    numpy.linalg.LinAlgError, as the numpy code.
    """
    if _FAST and _vnb.HAVE_NUMBA:
        lam, singular = _vnb.limit_step(x0, d, ui, D, S, mask, _third_turbulent(setup, st))
        if singular:
            raise np.linalg.LinAlgError("Singular matrix")
        return float(lam)
    if not np.all(np.isfinite(d)):
        return 0.0
    third = _third_turbulent(setup, st)
    rel = np.concatenate([d[mask, 0] / x0[mask, 0], d[mask, 1] / x0[mask, 1], d[third, 2] / x0[third, 2]])
    dec = np.max(-rel, initial=0.0)
    inc = np.max(rel, initial=0.0)
    lam = min(1.0, 0.5 / dec if dec > 0.0 else 1.0, 2.0 / inc if inc > 0.0 else 1.0)
    _, h0 = _shape_and_edge(x0, ui, D, S, mask)
    for _ in range(60):
        xt = x0 + lam * d
        if np.all(xt[mask, :2] > 0.0):
            ut, ht = _shape_and_edge(xt, ui, D, S, mask)
            if np.all(ut[mask] > 0.0) and np.all(ht[mask] > 1.0 + 0.5 * (h0[mask] - 1.0)):
                return lam
        lam *= 0.5
    return 0.0


def _lm_step(be, setup, st, x0, J, R, r0, ui, D, S, mask, mu, trials=LM_TRIALS):
    """Return a Levenberg-Marquardt step that decreases the residual, and the new damping.

    Solves (J^T J + mu diag(J^T J)) dx = -J^T R (Levenberg 1944; Marquardt
    1963) and raises mu by 10 until the 2-norm of the residual decreases,
    with at most ``trials`` values of mu (one linear solve each). Returns
    (None, mu) when no step decreases it. The third value is the number of
    linear solves.
    """
    with blas_single_thread():
        G = J.T @ J
        g = J.T @ R
        dg = np.diag(G).copy()
        dg = np.where(dg > 0.0, dg, 1.0)
        lists = _build_lists([setup], [st])
        drop_b = np.array([0] if st.drop >= 0 else [], dtype=int)
        drop_g = np.array([st.drop] if st.drop >= 0 else [], dtype=int)
        one = be.arr(np.array([setup.re_l]))
        n_solves = 0
        # G + mu diag(dg) without a dense diagonal matrix: the off-diagonal entries are G + 0 (this
        # also gives +0 for -0, as the dense sum), the diagonal entries G_ii + mu dg_i. The matrix
        # and the solution are the same floats as those of the dense sum.
        base = G + 0.0
        diag = np.arange(G.shape[0])
        A = np.empty_like(base)
        rhs = -g
        for _ in range(int(trials)):
            n_solves += 1
            np.copyto(A, base)
            A[diag, diag] += mu * dg
            try:
                d = np.linalg.solve(A, rhs).reshape(-1, 3)
            except np.linalg.LinAlgError:
                mu *= 10.0
                continue
            lam = _limit_step(setup, st, x0, d, ui, D, S, mask)
            if lam > 0.0:
                xt = x0 + lam * d
                # A rejected trial can give non-finite values; the test below refuses them.
                with np.errstate(all="ignore"):
                    Rt, _, UEt = _residual_m(be, lists, be.arr(xt[None]), be.arr(ui[None]), be.arr(D[None]), one,
                                             be.arr(S[None]), drop_b, drop_g, False)
                rt_h, uet_h = be.host_fields(Rt, UEt)
                rn = float(np.sqrt(np.sum(rt_h ** 2)))
                ue_t = uet_h[0]
                if np.isfinite(rn) and rn < r0 and np.all(ue_t[mask] > 0.0):
                    return xt, max(mu * 0.1, 1e-12), n_solves
            mu *= 10.0
        return None, 1e-3, n_solves


class _EarlyStop(NamedTuple):
    """Stop status, reason and whether only the residual window caused it."""

    status: str
    reason: str
    window: bool = False


def _early_stop(res, level_min, smallest, no_step, at_one, stall_window, stall_factor, divergence_factor,
                floor=0.0, *, window_stop=True):
    """Return the status and cause of an early stop, or None.

    Parameters
    ----------
    res : float
        Largest absolute residual of the current iterate [-].
    level_min : list of float
        Running minimum of the residual since the last change of omega (or,
        at omega = 1, of the structure), the current evaluation last [-].
    smallest : float
        Smallest residual of the earlier evaluations at omega = 1 [-]
        (inf when there is none).
    no_step : int
        Consecutive iterations without a step (the line search and the
        Levenberg-Marquardt fallback both failed) on the same structure.
    at_one : bool
        True when omega = 1.
    stall_window : int
        Window of the stagnation rule [iterations] (0: both stagnation
        rules off).
    stall_factor : float
        Factor by which the smallest residual must fall in the window [-].
    divergence_factor : float
        Growth over the smallest earlier residual at omega = 1 that is
        divergence [-] (0: off).
    floor : float
        The stagnation rules apply only while the smallest residual of the
        window is above this value [-]. Near the tolerance the residual can
        stall at the round-off level (float32) and still reach it.
    window_stop : bool
        Apply the residual-window rule. False keeps the failed-step and
        divergence rules but disables the window for a retry.

    Returns
    -------
    _EarlyStop or None
        Status, reason and whether the residual-window rule caused the stop.
    """
    stall = stall_window > 0 and level_min[-1] > floor
    if stall and at_one and no_step >= 2:
        # Two failed steps on the same state and structure: the next
        # iterations repeat the last one exactly (fixed point of the loop).
        return _EarlyStop("stagnation", (f"stagnation: neither the Newton line search nor the Levenberg-Marquardt fallback "
                                        f"reduces the residual (largest residual {res:.3e})"))
    if divergence_factor > 0.0 and at_one and res > divergence_factor * smallest:
        return _EarlyStop("divergence", (f"divergence: the residual grew to more than {divergence_factor:g} times its "
                                        f"smallest value (largest residual {res:.3e})"))
    if (window_stop and stall and len(level_min) > stall_window
            and level_min[-1] > stall_factor * level_min[-1 - stall_window]):
        where = "on the same structure" if at_one else "at a coupling factor omega below 1"
        return _EarlyStop("stagnation", (f"stagnation: the smallest residual did not fall by the factor {stall_factor:g} in "
                                        f"{stall_window} Newton iterations {where} (largest residual {res:.3e})"), True)
    return None


def _output_change(setup, state, ue, previous, memo=None):
    """Estimate the output changes of one full Newton step on a fixed structure.

    P. C. Bavitz (1975, NASA TN D-7718, pp. 10-11) checks lift between
    viscous-inviscid iterations. Apply the NPARC Alliance guidance on
    iterative convergence to all five outputs of interest here.

    A damped or Levenberg-Marquardt step applies only a part of the
    Newton correction. Its output change is multiplied by the ratio of
    the Newton correction to the applied step (linear extrapolation to
    the full correction). A short step then cannot confirm convergence.

    Parameters
    ----------
    setup : CaseSetup
        Case data.
    state : CaseState
        State after the step.
    ue : np.ndarray
        Current edge speeds divided by the free-stream speed [-].
    previous : tuple or None
        Previous station variables ([m], [m], [-]), edge speed ratios [-]
        and the step scale [-], at least 1 (1 for a full Newton step).
        None means that no accepted step at full coupling is available.
    memo : dict, optional
        Outputs of the last state of this case in this solve (changed in
        place). The outputs before a step are those after the step before
        when the structure, the station variables and the edge speeds are
        the same bit for bit; the memo then gives them without a new
        evaluation. Only the solve of one case may use a memo.

    Returns
    -------
    float
        Largest absolute change in Cl, Cd, Cm and both transition positions
        x/c [-], multiplied by the step scale. Return infinity if the
        comparison is unavailable.
    """
    if previous is None:
        return np.inf
    x0, ue0, scale = previous
    with np.errstate(all="ignore"):
        prior = replace(state, x=x0)
        prior._onset = state._onset
        before = _memo_outputs(setup, prior, ue0, memo)
        after = _memo_outputs(setup, state, ue, memo)
        changes = [after[key] - before[key] for key in ("Cl", "Cd", "Cm")]
        changes.extend(np.subtract(after["xtr"], before["xtr"]))
        largest = scale * np.max(np.abs(changes))
    return float(largest) if np.isfinite(largest) else np.inf


def _memo_outputs(setup, st, ue, memo):
    """Return :func:`case_outputs` of a state; reuse the entry of ``memo`` for the same state and edge speeds.

    The key holds the structure (stagnation panel, dropped node, transition
    intervals and onset flags) and the bytes of the station variables and
    edge speeds. The memo keeps the last entry only.
    """
    if memo is None:
        return case_outputs(setup, st, ue)
    x = np.ascontiguousarray(st.x)
    u = np.ascontiguousarray(ue)
    key = (st.i_s, st.drop, tuple(int(v) for v in st.itr), st._onset, x.shape, x.dtype.str, x.tobytes(), u.shape,
           u.dtype.str, u.tobytes())
    out = memo.get(key)
    if out is None:
        out = case_outputs(setup, st, ue)
        memo.clear()
        memo[key] = out
    return out


def _is_float32(dtype) -> bool:
    """Return True for a float32 array dtype of numpy or torch (the scalar type too)."""
    if dtype is None:
        return False
    if dtype is np.float32:
        return True
    try:
        return np.dtype(dtype) == np.dtype(np.float32)
    except TypeError:
        pass
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency
        return False
    return dtype is torch.float32


def _tol_with_floor(tol, dtype):
    """Return (effective tolerance, floor applied) of the Newton stop tests [-].

    In float32 the residual of the coupled state cannot fall below its
    round-off floor. A requested tolerance below :data:`FLOAT32_TOL_FLOOR`
    would make convergence depend on the host arithmetic, so the stop tests
    use the floor there, and the caller adds a note to the result reason.
    Any other dtype (float64, None) keeps the requested tolerance.
    """
    tol = float(tol)
    if _is_float32(dtype) and tol < FLOAT32_TOL_FLOOR:
        return FLOAT32_TOL_FLOOR, True
    return tol, False


def newton_solve(setups, states, *, tol=1e-6, max_iter=50, xp=np, device=None, dtype=None, verbose=False,
                 omega0=None, stall_window=STALL_WINDOW, stall_factor=STALL_FACTOR,
                 divergence_factor=DIVERGENCE_FACTOR, lm_trials=LM_RETRY_TRIALS, retry_window=False):
    """Solve a batch of coupled cases by the global Newton method.

    Parameters
    ----------
    setups : list of CaseSetup
        Case data (same node and wake counts in a batch).
    states : list of CaseState
        First estimates (changed in place).
    tol : float
        Limit on the largest absolute residual and the absolute changes in
        Cl, Cd, Cm and both transition positions x/c [-]. In float32 the
        limit is at least :data:`FLOAT32_TOL_FLOOR` (the measured round-off
        floor of the float32 residual), and the result reason says when
        the floor applies.
    max_iter : int
        Largest number of Newton iterations.
    xp : module
        numpy or torch.
    device, dtype : optional
        Torch device and dtype. The dtype selects the float32 tolerance
        floor on every backend: a numpy caller with ``np.float32`` gets
        the floor too.
    verbose : bool
        Print the residual history.
    omega0 : list of float, optional
        Start value of the coupling factor per case: 1/64 for a first
        estimate from a direct march (cold start), 1 for a converged
        neighbouring solution (warm start). Default: 1/64 for all.
    stall_window : int
        Stagnation stop: a case stops with status "stagnation" when its
        smallest residual has not fallen by the factor ``stall_factor`` in
        the last ``stall_window`` iterations [-]. The window starts again
        when omega changes and, at omega = 1, when the structure changes. 0
        switches the stagnation stops off.
    stall_factor : float
        Factor of the stagnation stop [-], in (0, 1). The stagnation stops
        apply only while the smallest residual is above STALL_FLOOR times
        ``tol``.
    divergence_factor : float
        Divergence stop: a case stops with status "divergence" when, at
        omega = 1, the residual exceeds this factor times its smallest
        earlier value [-]. 0 switches the rule off.
    lm_trials : int
        Largest number of damping values (one linear solve each) of a
        Levenberg-Marquardt fallback step after a fallback step of the same
        solve found no decrease of the residual while the residual was above
        STALL_FLOOR times ``tol`` [-], at least 1. The fallback steps before
        that try LM_TRIALS values. Near the tolerance (the round-off level of
        float32) a failed fallback step does not set the cap.
    retry_window : bool
        Permit one retry after a residual-window stop. Only the caller
        of the quasi-simultaneous first estimate of a cold start enables
        this option. Other stages keep the residual-window stop.

    Returns
    -------
    list of NewtonResult
        One result per case, in input order.

    Notes
    -----
    A case also stops with status "stagnation" when the line search and
    the Levenberg-Marquardt fallback both fail twice in a row on the same
    structure: the following iterations would repeat the last one exactly.
    With ``retry_window``, a residual-window stop retries once from that state
    with only the window rule off. It retains the coupling factor,
    damping and structure. The retry uses the remaining iterations
    of this stage, within ``max_iter``. Other stops do not start a retry.
    The reason names the first stop and the outcome of the retry.

    A singular Newton matrix (a linear-algebra error of its solve) gives
    no Newton step: the Levenberg-Marquardt fallback is tried instead. When
    the fallback also fails at omega = 1, the case stops at once with status
    "singular" (the next iterations would repeat the last one exactly; this
    stop does not depend on the stop rules). Below omega = 1 it counts as a
    failed step. A singular linear system at another place of the solve
    stops the cases that are not finished with status "singular". A
    singular matrix never raises an exception.

    At a sharp trailing edge the solver also checks the normal velocity
    jump in the wake before it accepts a solution. An excessive jump
    stops that attempt with status "stagnation", and the result has
    ``_rejected`` set. The status stays "stagnation" because the retry
    logic of :mod:`ventorum.panel2d.viscous` reads it as a stop.
    Near the stagnation cutoff the solver checks the other station set
    with the remaining iterations. The counts include this work.
    """
    if int(lm_trials) != lm_trials or lm_trials < 1:
        raise ValueError(f"lm_trials must be an integer >= 1, got {lm_trials}.")
    tol_eff, floor = _tol_with_floor(tol, dtype)
    controls = dict(tol=tol_eff, xp=xp, device=device, dtype=dtype, verbose=verbose, stall_window=stall_window,
                    stall_factor=stall_factor, divergence_factor=divergence_factor, lm_trials=lm_trials)
    results = _newton_iterations(setups, states, max_iter=max_iter, omega0=omega0, retry_window=retry_window, **controls)
    for setup, res in zip(setups, results):
        if res.converged:
            _check_stations(setup, res, max_iter - res.iterations, controls)
        if floor and "Float32 tolerance floor:" not in res.reason:
            note = (f"Float32 tolerance floor: the requested tol = {tol:g} is below the measured float32 "
                    f"residual floor {FLOAT32_TOL_FLOOR:g}; the stop tests use the floor")
            res.reason += (" " if res.reason.endswith(".") else ". ") + note
    return results


def _check_stations(setup, res, remaining, controls):
    """Check the returned state with the same total gamma as the loads.

    A change in the station set changes the sources and thus the zero
    of gamma. Near the cutoff both discrete solutions can pass their own
    distance test. Prefer omission in that case. Compare only solutions
    that pass the residual, output and transition tests. The same-mesh
    gap measures sensitivity to the station choice. A grid convergence
    index would require mesh refinement (Roache 1998).
    """
    st = res.state
    gamma = _gamma_total(setup, st)
    panel = _find_stagnation(gamma, st.panel)
    node, distance = _stagnation_distance(gamma, panel, setup.sys.s)
    expected = _drop_node(gamma, panel, setup.sys.s)
    valid = (st.i_s, st.drop) == _canonical(panel, expected)
    if valid and abs(distance - STAGNATION_DROP) > STAGNATION_CHECK:
        return

    other = expected
    if valid:
        other = -1 if st.drop >= 0 else node
    trial = None
    status, detail = "max_iter", "iteration limit"
    if remaining > 0:
        start = st.copy()
        try:
            _update_structure(setup, start, fixed_drop=other)
        except np.linalg.LinAlgError:
            status, detail = "singular", "singular edge system for the other station set"
        else:
            trial = _newton_iterations([setup], [start], max_iter=remaining, omega0=[1.0], retry_window=False,
                                       fixed_drop=other, **controls)[0]
            res.iterations += trial.iterations
            res.linear_solves += trial.linear_solves
            res._station_solves = 1
            status, detail = trial.status, trial.reason
            if trial.converged and trial.state.drop != other:
                status, detail = "stagnation", "the stagnation point left the comparison panel"

    if status != "converged":
        # A set that passes its own distance test stays a valid result. The
        # other set can fail only because too few iterations remain. Refuse
        # the result only when its own set breaks the rule.
        if not valid:
            res.converged = False
            res.status = status
            res.reason = "no convergence of the stagnation station check"
        res.reason += f". Station gap unavailable ({detail})"
        return

    compared = sorted((st.drop, other))
    a = case_outputs(setup, st, res.ue)
    b = case_outputs(setup, trial.state, trial.ue)
    panel = _find_stagnation(b["gamma"], trial.state.panel)
    drop = _drop_node(b["gamma"], panel, setup.sys.s)
    other_valid = _canonical(panel, drop) == (trial.state.i_s, other)
    if other_valid and (not valid or other >= 0):
        # Keep the first-pass state as a start value for the next angle. A
        # start value need not pass the station rule: every result is checked.
        res._seed = st.copy()
        # Preserve the identity of the input state. The Newton solver updates it in place.
        st.x, st.i_s, st.drop = trial.state.x, trial.state.i_s, other
        st.panel, st.itr = trial.state.panel, trial.state.itr
        st._onset = trial.state._onset
        res.ue, res.residual = trial.ue, trial.residual
    elif not valid:
        res.converged = False
        res.status = "stagnation"
        res.reason = "no fixed point of the stagnation station rule"
    res._station_gap = {k: abs(a[k] - b[k]) for k in ("Cl", "Cd", "Cm")}
    gaps = ", ".join(f"|d{k}| = {gap:.6g}" for k, gap in res._station_gap.items())
    choice = "both sets pass the distance test" if valid and other_valid else "constrained comparison"
    sets = " and ".join("all nodes" if d < 0 else f"node {d} omitted" for d in compared)
    res.reason += f". Local station discretization uncertainty for {sets} ({choice}, {gaps}). Refine the mesh."


def _sharp_branch_reason(setup, state, ue):
    """Reject an excessive jump in normal velocity across a sharp-edge wake.

    In the transpiration model (M. J. Lighthill, 1958, M. Drela, 1989)
    the derivative of the mass defect [m] along the wake [m] gives the
    source strength [-]. This is the jump in normal velocity relative
    to the free stream. If its magnitude exceeds twice the larger end
    speed, at least one normal speed exceeds both tangential speeds.
    This violates the thin-layer assumption. This bound is a Ventorum
    check. It is independent of the Newton residual.
    """
    if not setup.sys.layout.sharp[0]:
        return None
    wake = ue[setup.n:]
    sigma = np.diff(state.x[setup.n:, 1]) / setup.sys.wake_len
    bad = np.flatnonzero(abs(sigma) > 2.0 * np.maximum(wake[:-1], wake[1:]))
    if bad.size:
        j = bad[0]
        return (f"sharp trailing edge: wake source {j + 1} has strength {sigma[j]:.4g}. "
                "The normal velocity jump exceeds twice the larger edge speed")
    return None


def _alternating(history):
    """Return True if the last four pairs of transition intervals alternate."""
    return len(history) >= 4 and history[-4:-2] == history[-2:] and history[-1] != history[-2]


def _newton_iterations(setups, states, *, tol, max_iter, xp, device, dtype, verbose, omega0, stall_window,
                       stall_factor, divergence_factor, lm_trials, retry_window, fixed_drop=None):
    """Run the Newton iteration. Only the companion solve specifies a node choice."""
    update = partial(_update_structure, fixed_drop=fixed_drop, provisional=True)
    be = _Backend(xp, device, dtype)
    nb = len(setups)
    results = [None] * nb
    omega = np.full(nb, 1.0 / 64.0) if omega0 is None else np.asarray(omega0, dtype=float).copy()
    last_res = np.full(nb, np.inf)
    changed_prev = np.ones(nb, dtype=bool)
    previous = [None] * nb
    active = list(range(nb))
    mats = {}
    best_res = np.full(nb, np.inf)
    best_it = np.zeros(nb, dtype=int)
    lm_mu = np.full(nb, 1e-3)
    lm_failed = np.zeros(nb, dtype=bool)
    level_min = [[] for _ in range(nb)]
    level_omega = np.full(nb, np.nan)
    smallest = np.full(nb, np.inf)
    no_step = np.zeros(nb, dtype=int)
    n_lin = np.zeros(nb, dtype=int)
    first_stop = [""] * nb
    intervals = [[] for _ in states]
    # The outputs of the last state of each case (see _output_change).
    output_memo = [{} for _ in range(nb)]
    predict = np.zeros(nb, dtype=bool)

    sens = {}
    lists_cache = {}
    assembled = {}

    def lists_for(idx):
        # The equation lists depend on the structure only (stagnation node,
        # dropped node and transition intervals): build them again only when
        # it changes.
        key = tuple((i, states[i].i_s, states[i].drop, tuple(int(v) for v in states[i].itr), states[i]._onset) for i in idx)
        if lists_cache.get("key") != key:
            lists_cache["key"] = key
            lists_cache["lists"] = _build_lists([setups[i] for i in idx], [states[i] for i in idx])
        return lists_cache["lists"]

    def assemble(idx):
        for i in idx:
            if i not in sens:
                sens[i] = (be.arr(setups[i].sens), be.arr(setups[i].base))
            # A structure update can move stagnation even on the last
            # pass of the omega loop. Check the actual indices each time.
            key = (states[i].i_s, states[i].drop)
            if not _FAST or i not in mats or mats[i][2] != key:
                mats[i] = (*_p_and_b(setups[i], states[i]), key)
        X = be.arr(np.stack([states[i].x for i in idx]))
        geometry = tuple((i, mats[i][2]) for i in idx)
        factors = tuple(float(omega[i]) for i in idx)
        if _FAST and assembled.get("geometry") == geometry:
            if assembled["factors"] != factors:
                # Always scale the original product, even after a rejected
                # change of omega. Do not accumulate rounding errors.
                assembled["om"] = be.arr(factors)
                assembled["D"] = assembled["product"] * assembled["om"][:, None, None]
                assembled["factors"] = factors
                assembled.pop("host", None)
            return assembled["ui"], assembled["D"], X, *assembled["other"]
        P = be.arr(np.stack([mats[i][0] for i in idx]))
        B = be.arr(np.stack([mats[i][1] for i in idx]))
        sens_b = be.stack([sens[i][0] for i in idx])
        base_b = be.stack([sens[i][1] for i in idx])
        om = be.arr(factors)
        ue_inv = (P @ base_b[:, :, None])[:, :, 0]
        product = P @ (sens_b @ B)
        D = product * om[:, None, None]
        re_b = be.arr(np.array([setups[i].re_l for i in idx]))
        masks = np.stack([_station_mask(setups[i], states[i]) for i in idx])
        drop_b = np.array([k for k, i in enumerate(idx) if states[i].drop >= 0], dtype=int)
        drop_g = np.array([states[i].drop for i in idx if states[i].drop >= 0], dtype=int)
        S = be.arr(np.stack([_dstar_mask(setups[i], states[i]) for i in idx]).astype(float))
        assembled.clear()
        assembled.update(geometry=geometry, factors=factors, structure=(B, sens_b, base_b),
                         om=om, ui=ue_inv, product=product, D=D, other=(re_b, masks, drop_b, drop_g, S))
        return ue_inv, D, X, re_b, masks, drop_b, drop_g, S

    def edge(ue_inv, D, X, S):
        return _edge(be, ue_inv, D, X, S)[0]

    def edge_ok(ue_h, masks):
        return np.array([bool(np.all(u[m] > 0.0) and np.all(np.isfinite(u))) for u, m in zip(ue_h, masks)])

    it = 0
    try:
        # The companion solve of the station check starts from a converged
        # state that can hold an obsolete omission. Set its station before
        # recording the initial residual for the divergence test. Other
        # starts keep their station set: a cold or warm start that changed
        # it here lost converged angles (the final check corrects the set).
        for i in active:
            if fixed_drop is not None and omega[i] == 1.0 and states[i].drop >= 0:
                _update_structure(setups[i], states[i], transition=False, fixed_drop=fixed_drop)
        # Start: every edge velocity must be positive. A negative edge velocity
        # next to the stagnation point means that the coupling moves the
        # stagnation point: the structure is updated first; omega is halved only
        # when that does not help.
        for _ in range(20):
            ue_inv, D, X, re_b, masks, _, _, S = assemble(active)
            ok = edge_ok(be.host(edge(ue_inv, D, X, S)), masks)
            if np.all(ok):
                break
            for k, i in enumerate(active):
                if not ok[k] and not update(setups[i], states[i], omega[i], transition=False):
                    omega[i] *= 0.5
        for it in range(max_iter + 1):
            if not active:
                break
            if it > 0 and np.any(omega[active] < 1.0):
                keep = omega.copy()
                for i in active:
                    # A cold start can stall at small omega where the boundary layer
                    # separates: the nearly direct problem has no solution there
                    # (Goldstein singularity). The coupling then grows anyway.
                    if last_res[i] < OMEGA_STEP_RESIDUAL or it - best_it[i] > OMEGA_STALL:
                        omega[i] = min(1.0, 2.0 * omega[i])
                        best_it[i] = it
                        best_res[i] = np.inf
                for _ in range(3):
                    ue_inv, D, X, re_b, masks, _, _, S = assemble(active)
                    ok = edge_ok(be.host(edge(ue_inv, D, X, S)), masks)
                    moved = False
                    for k, i in enumerate(active):
                        if not ok[k] and omega[i] != keep[i]:
                            moved = update(setups[i], states[i], omega[i], transition=False) or moved
                    if not moved:
                        break
                for k, i in enumerate(active):
                    if not ok[k]:
                        omega[i] = keep[i]
                    if keep[i] < 1.0:
                        # omega or the structure can change here: the failed-step count starts again.
                        no_step[i] = 0
            changed = np.zeros(len(active), dtype=bool)
            edge0 = None
            if it > 0:
                ue_inv, D, X, re_b, masks, _, _, S = assemble(active)
                UE0, solve0 = _edge(be, ue_inv, D, X, S)
                # Hand this solve to the residual evaluation below (it applies when nothing changes).
                edge0 = (ue_inv, D, S, X, (UE0, solve0))
                x2 = X[:, :, 1]
                # A dropped stagnation node has no edge velocity (zero) and no
                # mass defect: divide by 1 there, as host_edge does.
                mk = be.arr(masks.astype(float))
                ds0 = S * x2 + (1.0 - S) * x2 / (UE0 * mk + (1.0 - mk))
                mfull = S * UE0 * x2 + (1.0 - S) * x2
                Bm, sens_b, base_b = assembled["structure"]
                om = assembled["om"]
                nn = setups[active[0]].n
                gam0 = base_b[:, :nn] + om[:, None] * (sens_b[:, :nn] @ (Bm @ mfull[:, :, None]))[:, :, 0]
                pre_ue, pre_ds, pre_gam = be.host_fields(UE0, ds0, gam0)
                for k, i in enumerate(active):
                    # The transition intervals follow the iterate. Do not
                    # freeze either interval when it alternates.
                    stalled = it - best_it[i] > STALL_ITERATIONS
                    allow = TRANSITION_EVERY_ITERATION or last_res[i] < STRUCTURE_RESIDUAL or stalled
                    # A trial far from the solution can put N above the
                    # threshold at many stations. Resolve onset when the
                    # structure is nearly settled or an interval repeats
                    # a two-cycle. Keep the choice fixed in the line search.
                    history = intervals[i]
                    history.append(tuple(states[i].itr))
                    cycle = _alternating(history)
                    if omega[i] == 1.0 and (last_res[i] < max(STRUCTURE_RESIDUAL, tol) or cycle):
                        predict[i] = True
                    changed[k] = update(setups[i], states[i], omega[i], transition=allow,
                                        pre=(pre_ue[k], pre_ds[k], pre_gam[k]), predict=predict[i])
                    if changed[k]:
                        best_it[i] = it
                        best_res[i] = np.inf
            ue_inv, D, X, re_b, masks, drop_b, drop_g, S = assemble(active)
            lists = lists_for(active)
            # After a structure change the iterate can leave the range of a
            # closure (non-finite values). The test below handles a non-finite
            # residual, so numpy must not warn about it.
            with np.errstate(all="ignore"):
                _edge_hand.held = edge0
                try:
                    R, J, UE = _residual_m(be, lists, X, ue_inv, D, re_b, S, drop_b, drop_g, True)
                finally:
                    _edge_hand.held = None
            R_h, ue_h = be.host_fields(R, UE)
            res = np.max(np.abs(R_h), axis=1)
            res = np.where(np.isfinite(res), res, np.inf)
            if verbose:
                for k, i in enumerate(active):
                    arg = int(np.argmax(np.abs(np.where(np.isfinite(R_h[k]), R_h[k], 1e300))))
                    print(f"it {it} case {i} res {res[k]:.3e} at station {arg // 3} eq {arg % 3} "
                          f"omega {omega[i]:g} i_s {states[i].i_s} drop {states[i].drop} itr {states[i].itr} "
                          f"changed {bool(changed[k])}")
            done = []
            for k, i in enumerate(active):
                last_res[i] = res[k]
                if res[k] < 0.5 * best_res[i]:
                    best_res[i] = res[k]
                    best_it[i] = it
                # Stop-rule bookkeeping: the stagnation window starts again when
                # omega changes, and at omega = 1 also when the structure changes
                # (a different discrete problem). Below omega = 1 the transition
                # intervals can alternate without end, so a structure change does not
                # restart the window there.
                if omega[i] != level_omega[i] or (changed[k] and omega[i] == 1.0):
                    level_min[i] = []
                    level_omega[i] = omega[i]
                    no_step[i] = 0
                lm = level_min[i]
                lm.append(min(float(res[k]), lm[-1]) if lm else float(res[k]))
                at_one = omega[i] == 1.0
                stop = _early_stop(float(res[k]), lm, smallest[i], int(no_step[i]), at_one, stall_window, stall_factor,
                                   divergence_factor, STALL_FLOOR * tol, window_stop=not first_stop[i])
                if (retry_window and stop is not None and getattr(stop, "window", False) and not first_stop[i]
                        and np.isfinite(res[k]) and it < max_iter):
                    # Resume this state in place. No step, damping value, history
                    # or iteration allowance is reset at the retry boundary.
                    first_stop[i] = stop[1]
                    stop = None
                if at_one:
                    smallest[i] = min(smallest[i], float(res[k]))
                candidate = at_one and res[k] < tol and not changed[k] and not changed_prev[i]
                if candidate and not predict[i]:
                    # One step can cross both residual thresholds. Check
                    # onset before accepting it. Keep the current Jacobian
                    # and state consistent if another step is necessary.
                    predict[i] = True
                    candidate = not update(setups[i], states[i].copy(), pre=(pre_ue[k], pre_ds[k], pre_gam[k]))
                change = (_output_change(setups[i], states[i], ue_h[k], previous[i], memo=output_memo[i]) if candidate
                          else np.inf)
                if change < tol:
                    reason = _sharp_branch_reason(setups[i], states[i], ue_h[k])
                    results[i] = NewtonResult(states[i], ue_h[k], reason is None, it, float(res[k]),
                                              reason or "converged", int(n_lin[i]),
                                              "stagnation" if reason else "converged")
                    results[i]._rejected = reason is not None
                    done.append(k)
                elif not np.isfinite(res[k]):
                    results[i] = NewtonResult(states[i], ue_h[k], False, it, float(res[k]),
                                              "the residual is not finite (a closure left its range)", int(n_lin[i]),
                                              "not_finite")
                    done.append(k)
                elif stop is not None and it < max_iter:
                    results[i] = NewtonResult(states[i], ue_h[k], False, it, float(res[k]), stop[1], int(n_lin[i]),
                                              stop[0])
                    results[i]._window_stop = getattr(stop, "window", False)
                    done.append(k)
                elif it == max_iter:
                    reason = (f"no convergence to tol={tol:g} in {max_iter} Newton iterations "
                              f"(largest residual {res[k]:.3e})")
                    if candidate:
                        reason += (f". Largest output change {change:.3e}" if np.isfinite(change)
                                   else ". No valid output comparison across an accepted step")
                    results[i] = NewtonResult(states[i], ue_h[k], False, it, float(res[k]), reason,
                                              int(n_lin[i]), "max_iter")
                    # A two-cycle resets the residual window at each switch.
                    # A fixed structure can stall below the early-stop floor.
                    # Identify the limiting equation only after the full solve.
                    if at_one and res[k] >= tol and setups[i].sys.layout.sharp[0]:
                        flat = (stall_window > 0 and len(lm) > stall_window
                                and lm[-1] > stall_factor * lm[-1 - stall_window])
                        if flat or _alternating(intervals[i]):
                            node, eqn = divmod(int(np.argmax(abs(R_h[k]))), 3)
                            n = setups[i].n
                            if eqn == 1 and (node < 3 or n - 3 <= node < n):
                                results[i]._edge_stall = int(node >= n - 3)
                    done.append(k)
                changed_prev[i] = changed[k]
            keep = [k for k in range(len(active)) if k not in done]
            if not keep:
                break
            if len(keep) < len(active):
                kk = be.arr(np.array(keep), True)
                R, J = R[kk], J[kk]
                R_h = R_h[keep]
                active = [active[k] for k in keep]
                ue_inv, D, X, re_b, masks, drop_b, drop_g, S = assemble(active)
                lists = lists_for(active)
            split = None
            if all(setups[i].re > _FULL_LU_RE for i in active):
                split = np.array([states[i].i_s for i in active])
            dx_h, singular = _newton_steps(be, J, R, split, setups[active[0]].n)
            dx_h = dx_h.reshape(len(active), -1, 3)
            res_k = res[keep]
            ue_k = ue_h[keep]
            X_h = be.host(X)
            # The dense influence matrix need only cross the device boundary
            # when the structure, active set or coupling strength changes.
            if "host" not in assembled:
                assembled["host"] = be.host_fields(ue_inv, D, S)
            ui_h, D_h, S_h = assembled["host"]
            lam = np.ones(len(active))
            for k, i in enumerate(active):
                # A singular Newton matrix gives no direction (zero step, no line search).
                lam[k] = 0.0 if singular[k] else _limit_step(setups[i], states[i], X_h[k], dx_h[k], ui_h[k], D_h[k],
                                                             S_h[k], masks[k])
            r0 = np.sqrt(np.sum(R_h ** 2, axis=1))
            accept = np.zeros(len(active), dtype=bool)
            for _ in range(20):
                if np.all(accept):
                    break
                Xt = be.arr(X_h + lam[:, None, None] * dx_h)
                # A rejected trial step can give non-finite values (log or sqrt of a
                # negative value, overflow); the test below refuses them.
                with np.errstate(all="ignore"):
                    Rt, _, UEt = _residual_m(be, lists, Xt, ue_inv, D, re_b, S, drop_b, drop_g, False)
                    rt_h, uet_h = be.host_fields(Rt, UEt)
                    rn = np.sqrt(np.sum(rt_h ** 2, axis=1))
                ok = np.isfinite(rn) & (rn <= (1.0 - 1e-4 * lam) * r0) & edge_ok(uet_h, masks)
                for k in range(len(active)):
                    if not accept[k]:
                        if ok[k]:
                            accept[k] = True
                        else:
                            lam[k] *= 0.5
            for k, i in enumerate(active):
                n_lin[i] += 1
                # The update replaces x. Keep its old array and edge speeds
                # by case index when the active batch shrinks. Only evaluate
                # the outputs once the residual and structure tests pass.
                # A damped or Levenberg-Marquardt step moves the outputs by
                # a part of the Newton correction. Scale its output change
                # to the full correction (see _output_change).
                previous[i] = None
                if accept[k] and lam[k] >= LM_SWITCH and not singular[k]:
                    if omega[i] == 1.0:
                        previous[i] = (states[i].x, ue_k[k], 1.0 / lam[k])
                    states[i].x = X_h[k] + lam[k] * dx_h[k]
                    lm_mu[i] = max(lm_mu[i] * 0.1, 1e-12)
                    no_step[i] = 0
                else:
                    # The Newton direction makes little progress (a near-singular
                    # Jacobian): Levenberg-Marquardt steps instead.
                    xn, lm_mu[i], n_lm = _lm_step(be, setups[i], states[i], X_h[k], be.host(J[k]), R_h[k], r0[k], ui_h[k],
                                                  D_h[k], S_h[k], masks[k], lm_mu[i],
                                                  lm_trials if lm_failed[i] else LM_TRIALS)
                    n_lin[i] += n_lm
                    # Near the tolerance (round-off level of float32) a failed step does not set the cap.
                    lm_failed[i] = lm_failed[i] or (xn is None and res_k[k] > STALL_FLOOR * tol)
                    if xn is not None:
                        applied = float(np.linalg.norm(xn - X_h[k]))
                        if omega[i] == 1.0 and not singular[k] and applied > 0.0:
                            ratio = float(np.linalg.norm(dx_h[k])) / applied
                            previous[i] = (states[i].x, ue_k[k], max(1.0, ratio))
                        states[i].x = xn
                        no_step[i] = 0
                    elif accept[k] and lam[k] > 0.0 and not singular[k]:
                        if omega[i] == 1.0:
                            previous[i] = (states[i].x, ue_k[k], 1.0 / lam[k])
                        states[i].x = X_h[k] + lam[k] * dx_h[k]
                        no_step[i] = 0
                    else:
                        no_step[i] += 1
                        if singular[k] and omega[i] == 1.0:
                            # No Newton step exists and the fallback fails: the
                            # next iterations would repeat this one exactly.
                            results[i] = NewtonResult(
                                states[i], ue_k[k], False, it, float(res_k[k]),
                                f"singular: the Newton matrix is singular and the Levenberg-Marquardt fallback does "
                                f"not reduce the residual (largest residual {res_k[k]:.3e})", int(n_lin[i]), "singular")
                if verbose:
                    print(f"   case {i} step {lam[k]:.3e} accepted {bool(accept[k])} mu {lm_mu[i]:.1e}")
            active = [i for i in active if results[i] is None]
    except be.singular_errors as exc:
        # A singular linear system outside the Newton step (edge velocities,
        # structure update): the cases that are not finished stop here.
        for i in active:
            if results[i] is None:
                results[i] = NewtonResult(states[i], np.zeros(setups[i].n_st), False, it, float(last_res[i]),
                                          f"singular: a linear system of the solve is singular ({exc})",
                                          int(n_lin[i]), "singular")
    for i in range(nb):
        if results[i] is None:
            results[i] = NewtonResult(states[i], np.zeros(setups[i].n_st), False, max_iter, float(last_res[i]),
                                      "no convergence", int(n_lin[i]), "max_iter")
        if first_stop[i]:
            res = results[i]
            res._first_stop = first_stop[i]
            outcome = "converged" if res.converged else f"failed ({res.reason})"
            res.reason = (f"{outcome} after one retry without the residual-window stagnation stop "
                          f"(first stop: {first_stop[i]})")
    return results


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _base_drag(gap, chord, cd_wake):
    """Return the blunt-edge pressure loss as a drag coefficient [-].

    S. F. Hoerner (1965, chapter III), as applied to airfoil polars by
    F. Grasso (2014, AIAA 2014-0168, eq. 1). Use the gap normal to the
    bisector [m], the reference chord [m] and the uncorrected wake drag
    coefficient [-]. The wake momentum thickness excludes this loss.
    """
    if gap == 0.0:
        return 0.0
    h = gap / chord
    return 0.135 * h ** (4.0 / 3.0) / np.cbrt(cd_wake)


def case_outputs(setup: CaseSetup, st: CaseState, ue: np.ndarray, x_ref=None) -> dict:
    """Return the loads and the distributions of a solved case.

    Parameters
    ----------
    setup : CaseSetup
        Case data.
    st : CaseState
        Final state.
    ue : np.ndarray
        Station edge velocities [-].
    x_ref : tuple of float, optional
        Moment reference point in the body frame [m]. Default: the
        quarter-chord point of the reference chord (``setup.sys.x_ref``).

    Returns
    -------
    dict
        Cl (surface pressure), Cl_pressure, Cl_circulation, Cd (Squire-Young
        at the wake end; plus the base drag when ``setup.base_drag`` is
        True), Cd_friction, Cd_pressure (wall pressure; plus the base drag
        when ``setup.base_drag`` is True), Cm, transition x/c per side, the transition fraction
        per side (``transition_fraction``: the unclipped position of the
        transition point in its interval, 0 at the upstream station and 1 at
        the downstream one; NaN when the side has no transition), separation
        flags (Cf < 0 at a station of the side) and node and wake
        distributions.
    """
    from ventorum.panel2d.solver import _loads, reference_point

    s = setup.sys
    n = setup.n
    c = s.chord_ref
    re = setup.re_l
    if x_ref is None:
        x_ref = s.x_ref
    _, ds_all, mass = host_edge(setup, st)
    gam = _gamma_from_mass(setup, st, 1.0, mass)
    alpha = None if s.ground else np.array([np.radians(s.alpha)])
    cl_, clp, cdp, cm, _, cp = _loads(np, gam[None, :], s.nodes, s.nodes_ref, s.layout, c, x_ref, alpha, s.ground)
    up, lo = _sides(setup, st)
    mask = _station_mask(setup, st)
    th = st.x[:n, 0].copy()
    th[~mask[:n]] = np.nan
    ds = np.where(mask[:n], ds_all[:n], np.nan)
    H = ds / th
    cf = np.full(n, np.nan)
    ctau = np.full(n, np.nan)
    amp = np.full(n, np.nan)
    xtr = [1.0, 1.0]
    wtr = [np.nan, np.nan]
    sep = [False, False]
    cdf = 0.0
    if st.drop >= 0:
        p0 = s.nodes[st.drop]
    else:
        w0 = gam[st.i_s] / (gam[st.i_s] - gam[st.i_s + 1])
        p0 = s.nodes[st.i_s] + w0 * (s.nodes[st.i_s + 1] - s.nodes[st.i_s])
    for side, g in enumerate((up, lo)):
        itr = st.itr[side]
        m = len(g)
        lam = np.arange(m) <= itr
        rt = ue[g] * th[g] * re
        cfl = 2.0 * cl.laminar_cf_factor(H[g])[0] / rt
        # The turbulent closure is evaluated also at the laminar stations, and
        # np.where below does not use these values; they can overflow.
        with np.errstate(all="ignore"):
            cft = cl.turbulent_cf(H[g], np.maximum(rt, 1.5))[0]
        cf[g] = np.where(lam, cfl, cft)
        ctau[g] = np.where(lam, np.nan, st.x[g, 2] ** 2)
        amp[g] = np.where(lam, st.x[g, 2], np.nan)
        sep[side] = bool(np.any(cf[g] < 0.0))
        if itr < m - 1:
            dxi, xoc = _side_geometry(setup, g)
            r1 = float(_laminar_rate(setup, th[g[itr]], ds[g[itr]], ue[g[itr]]))
            if r1 > 0.0:
                w = (setup.ncrit - st.x[g[itr], 2]) / (dxi[itr] * r1)
            elif st._onset[side]:
                i = g[itr]
                w = _onset_fraction(setup, st.x[i], ds[i], ue[i], ue[g[itr + 1]], dxi[itr])
            else:
                w = 2.0
            jf, wfv = _forced_interval(setup, side, g)
            if jf is not None and jf == itr:
                w = min(w, wfv)
            wtr[side] = float(w)
            w = min(max(w, 0.0), 1.0)
            xtr[side] = float(xoc[itr] + w * (xoc[itr + 1] - xoc[itr]))
        tau = cf[g] * ue[g] ** 2
        pts = s.nodes[g]
        seg = pts[1:] - pts[:-1]
        cdf += float(np.sum(0.5 * (tau[1:] + tau[:-1]) * (seg @ s.e_drag))) / c
        cdf += float(0.5 * tau[0] * ((pts[0] - p0) @ s.e_drag)) / c
    wk = slice(n, setup.n_st)
    thw = st.x[wk, 0]
    uew = ue[wk]
    hw = st.x[wk, 1] / (uew * thw)
    cd_sy = float(2.0 * thw[-1] * uew[-1] ** (0.5 * (hw[-1] + 5.0)) / c)
    cd = cd_sy
    cd_p = float(cdp[0])
    moment = float(cm[0])
    if setup.base_drag and s.te_gap > 0.0:
        # The polar correction changes drag only. Keep the pressure
        # moment at the section quarter chord. Transfer the full force
        # to other points in the body frame, also in ground effect.
        base = _base_drag(s.te_gap, c, cd_sy)
        cd = float(cd_sy + base)
        cd_p = float(cdp[0] + base)
        qx, qy = reference_point(s.nodes_ref)
        a = np.radians(s.alpha)
        moment += base * ((x_ref[0] - qx) * np.sin(a) - (x_ref[1] - qy) * np.cos(a)) / c
    return {
        "Cl": float(clp[0]),
        "Cl_circulation": float(cl_[0]),
        "Cl_pressure": float(clp[0]),
        "Cd": cd,
        "Cd_friction": cdf,
        "Cd_pressure": cd_p,
        "Cm": float(moment),
        "xtr": (xtr[0], xtr[1]),
        "transition_fraction": (wtr[0], wtr[1]),
        "separated": (sep[0], sep[1]),
        "Cp": cp[0],
        "H": H,
        "theta": th,
        "delta_star": ds,
        "Cf": cf,
        "Ctau": ctau,
        "N": amp,
        "ue": np.abs(gam),
        "gamma": gam,
        "wake_x": s.wake_nodes,
        "wake_theta": thw,
        "wake_H": hw,
        "wake_ue": uew,
        "near_wake": near_wake_oscillation(thw, uew, st.x[wk, 1], setup.sys.wake_len),
    }


#: Number of near-wake stations of the oscillation diagnostic (see :func:`near_wake_oscillation`) [-].
WAKE_A4_STATIONS = 10


def a4_oscillation(values) -> float:
    """Return the A4 measure of a repeated alternation in a station sequence [-].

    Form the successive differences of the values. In every run of four
    nonzero differences with alternating signs, take the smallest absolute
    difference. A4 is the largest such minimum, or zero when no run
    qualifies. An isolated turn has no run of four. A small numerical
    fluctuation can still qualify, so check the amplitude before reading a
    count.
    """
    d = np.diff(np.asarray(values, dtype=float))
    best = 0.0
    for i in range(max(len(d) - 3, 0)):
        run = d[i:i + 4]
        if run[0] * run[1] < 0.0 and run[1] * run[2] < 0.0 and run[2] * run[3] < 0.0:
            best = max(best, float(np.min(np.abs(run))))
    return best


def _a4_relative(a4: float, join: float) -> float:
    """Return A4 divided by the join value, or NaN when the join value is not usable."""
    return float(a4 / join) if np.isfinite(join) and join != 0.0 else float("nan")


def near_wake_oscillation(theta, ue, mass, wake_len) -> dict:
    """Return the near-wake source-oscillation diagnostic of the first wake stations.

    The measure of the near-wake study (see the theory manual): at the wake
    join the source sheet of a panel method can alternate from station to
    station. A4 is the size of a run of four alternating differences (see
    :func:`a4_oscillation`). Use it in a mesh review with the station
    traces: it is not an automatic rejection and it carries no trust
    penalty.

    Parameters
    ----------
    theta : np.ndarray
        Wake station momentum thickness [m].
    ue : np.ndarray
        Wake station edge velocity [-].
    mass : np.ndarray
        Wake station mass defect [m].
    wake_len : np.ndarray
        Wake panel lengths [m].

    Returns
    -------
    dict
        ``source``, ``theta`` and ``ue``: the first
        :data:`WAKE_A4_STATIONS` values of each trace (the sources are
        the first nine panel values) [-, m, -]. ``source_A4``,
        ``theta_A4`` and ``ue_A4``: A4 of each trace; theta and ue are
        divided by their join value [-] (the source is not).
    """
    k = int(min(WAKE_A4_STATIONS, len(theta), len(ue), len(mass) + 1))
    th = np.asarray(theta, dtype=float)[:k]
    u = np.asarray(ue, dtype=float)[:k]
    m = np.asarray(mass, dtype=float)[:k]
    lengths = np.asarray(wake_len, dtype=float)[:max(k - 1, 0)]
    src = np.diff(m) / lengths if lengths.size else np.empty(0)
    a_src, a_th, a_ue = a4_oscillation(src), a4_oscillation(th), a4_oscillation(u)
    return {
        "source": src,
        "source_A4": a_src,
        "theta": th,
        "theta_A4": _a4_relative(a_th, th[0] if th.size else np.nan),
        "ue": u,
        "ue_A4": _a4_relative(a_ue, u[0] if u.size else np.nan),
    }
