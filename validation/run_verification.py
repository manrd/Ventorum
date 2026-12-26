# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Verification report for Ventorum.

Verification checks that the code solves its equations correctly, against
closed forms and independent solutions of the same theories. It also measures
the known limits of each method. It is not validation against experiment:
see ``validation/experimental/README.md``.

Every number in the report is computed when this script runs. There are no
hard-coded results.

Usage:
    python validation/run_verification.py [output.md]

The script writes the report in all cases. Its exit code is 0 when every
check of the report passes and 1 when one or more table rows show "FAIL".
"""

from __future__ import annotations

import datetime
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import ventorum as vt
from ventorum.aero.system import build_sources, make_ground_plane, make_unknown_map
from ventorum.aero.vortex import induced_velocity
from ventorum.geometry.lattice import build_lattice
from ventorum.reference import (
    REFERENCES,
    circular_wing_cl_alpha,
    elliptic_ground_drag_ratio,
    elliptic_wing_cl_alpha,
    glauert_monoplane,
    helmbold_cl_alpha,
    wing_sections_elliptic,
)
from ventorum.solvers.lattice_base import assemble_system_matrix
from ventorum.solvers.linear import LLTSettings

warnings.simplefilter("ignore", RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
# Small angle: the references are linear theories. (The default wake follows
# the free stream, which adds a small nonlinearity; see case V3.)
ALPHA = np.radians(0.5)


# ── helpers ──────────────────────────────────────────────────────────────────

def pct(x: float) -> str:
    # Round first, then add 0.0: a value that rounds to zero prints as
    # "+0.000 %" on every platform, not as "-0.000 %".
    return f"{round(100.0 * x, 3) + 0.0:+.3f} %"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def elliptic(AR: float, straight: str = "quarter_chord", a0: float | None = None) -> vt.Aircraft:
    c0 = 4.0 / (np.pi * AR)
    secs = wing_sections_elliptic(c0, straight_line=straight)
    if a0 is not None:
        for s in secs:
            s.airfoil = vt.LinearAirfoil(a0=a0)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=0.5, sections=secs)])
    ac.compute_reference_values()
    return ac


def tapered(AR: float, taper: float, straight_qc: bool, sweep_deg: float = 0.0) -> vt.Aircraft:
    c_r = 2.0 / (AR * (1.0 + taper))
    c_t = taper * c_r
    if straight_qc:
        secs = [vt.WingSection(0.0, c_r, x_le=-0.25 * c_r), vt.WingSection(1.0, c_t, x_le=-0.25 * c_t)]
    else:
        secs = [vt.WingSection(0.0, c_r), vt.WingSection(1.0, c_t)]
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=0.5, sections=secs, sweep_le=np.radians(sweep_deg))])
    ac.compute_reference_values()
    return ac


def ar_of(ac: vt.Aircraft) -> float:
    return ac.b_ref ** 2 / ac.S_ref


def run(ac, solver, n=40, section_point=None, **kw):
    if solver in ("linear", "nonlinear") and section_point is not None:
        sett = LLTSettings(solver_type=solver, n_panels=n, section_point=section_point, **kw)
    else:
        sett = vt.SolverSettings(solver_type=solver, n_panels=n, **kw)
    return vt.analyze(ac, settings=sett, condition=vt.FlightCondition(alpha=ALPHA)).totals


def lift_slope(t, solver: str) -> float:
    # The lattice solvers are linear in sin(alpha); the Fourier solver in alpha.
    return t.CL / (ALPHA if solver == "fourier" else np.sin(ALPHA))


# ── cases ────────────────────────────────────────────────────────────────────

def case_elliptic() -> str:
    rows = []
    worst = 0.0
    for AR in (4.0, 8.0, 16.0):
        for a0f in (1.0, 0.9):
            ac = elliptic(AR, a0=a0f * 2 * np.pi)
            ref = elliptic_wing_cl_alpha(ar_of(ac), a0f * 2 * np.pi)
            for solver in ("fourier", "linear", "nonlinear"):
                t = run(ac, solver, section_point="quarter_chord")
                err = lift_slope(t, solver) / ref - 1.0
                worst = max(worst, abs(err), abs(t.e - 1.0))
                rows.append([f"{AR:g}", f"{a0f:g}", solver, f"{ref:.4f}", f"{lift_slope(t, solver):.4f}",
                             pct(err), f"{t.e:.5f}"])
    s = ["## V1. Elliptic wing (Lanchester–Prandtl lifting-line theory)", "",
         f"Reference: {REFERENCES['prandtl_elliptic']}", "",
         "Elliptic planform with a straight quarter-chord line (301 sections, tip chord 1e-3 of the root), "
         "alpha = 0.5 deg, 40 panels per semi-span, default spacing. a0 is the section lift slope as a "
         "fraction of 2 pi.", "",
         table(["AR", "a0/2pi", "solver", "CL_alpha theory", "CL_alpha", "error", "e"], rows), "",
         f"Largest error in CL_alpha or e: {100 * worst:.3f} %.", ""]
    return "\n".join(s)


def case_glauert() -> str:
    rows = []
    worst = {"fourier": 0.0, "linear": 0.0}
    for AR in (4.0, 6.0, 8.0, 10.0):
        for taper in (1.0, 0.5, 0.25):
            cla_ref, e_ref = glauert_monoplane(AR, taper)
            ac = tapered(AR, taper, straight_qc=True)
            for solver, n in (("fourier", 60), ("linear", 40)):
                t = run(ac, solver, n=n, section_point="quarter_chord")
                ecl = lift_slope(t, solver) / cla_ref - 1.0
                ee = t.e / e_ref - 1.0
                worst[solver] = max(worst[solver], abs(ecl), abs(ee))
                rows.append([f"{AR:g}", f"{taper:g}", solver, f"{cla_ref:.4f}", pct(ecl), f"{e_ref:.4f}", pct(ee)])
    s = ["## V2. Rectangular and tapered wings (Glauert's monoplane equation)", "",
         f"Reference: {REFERENCES['glauert_monoplane']} Solved independently in "
         "`ventorum.reference.glauert_monoplane` (400 odd terms).", "",
         "Straight quarter-chord line, alpha = 0.5 deg, a0 = 2 pi.", "",
         table(["AR", "taper", "solver", "CL_alpha ref", "CL_alpha error", "e ref", "e error"], rows), "",
         f"Largest error: Fourier {100 * worst['fourier']:.3f} %, lifting line {100 * worst['linear']:.3f} %.", ""]
    return "\n".join(s)


def case_lifting_surface() -> str:
    b = 1.0
    secs = wing_sections_elliptic(b, straight_line="mid_chord", n_sections=401)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=b / 2.0, sections=secs)])
    rows_c = []
    for n, nc in ((20, 8), (30, 16), (40, 24)):
        t = run(ac, "vlm", n=n, n_chord=nc)
        cla = lift_slope(t, "vlm")
        rows_c.append([str(n), str(nc), f"{cla:.4f}", pct(cla / circular_wing_cl_alpha() - 1.0)])
    rows_w = []
    for a_deg in (0.5, 2.0, 4.0, 8.0):
        r = []
        for wake in ("body", "freestream"):
            t = vt.analyze(ac, settings=vt.SolverSettings(solver_type="vlm", n_panels=30, n_chord=16, wake_alignment=wake),
                            condition=vt.FlightCondition(alpha=np.radians(a_deg))).totals
            r.append(f"{t.CL / np.sin(np.radians(a_deg)):.4f}")
        rows_w.append([f"{a_deg:g}"] + r)
    rows_h = []
    for AR in (1.0, 2.0, 4.0, 6.0, 10.0, 20.0):
        ac = elliptic(AR)
        t = run(ac, "vlm", n=30, n_chord=8)
        cla = lift_slope(t, "vlm")
        ar = ar_of(ac)
        rows_h.append([f"{AR:g}", f"{cla:.4f}", f"{helmbold_cl_alpha(ar):.4f}", pct(cla / helmbold_cl_alpha(ar) - 1.0),
                       f"{elliptic_wing_cl_alpha(ar):.4f}", f"{t.e:.4f}"])
    s = ["## V3. Lifting-surface checks of the vortex-lattice method", "",
         f"Circular wing. Reference: {REFERENCES['kinner_circular']}", "",
         table(["panels/semi-span", "chordwise", "CL_alpha", "vs 1.790"], rows_c), "",
         "Effect of the wake model on the circular wing, CL / sin(alpha). With the wake along the body "
         "x-axis (as in AVL) the wake does not move with alpha; CL / sin(alpha) changes only through the "
         "local velocity in the force. With the wake along the free stream the trailing vortices leave "
         "the trailing edge at the angle of attack, which lowers their downwash on the wing and adds "
         "lift that grows with alpha:", "",
         table(["alpha [deg]", "body-axis wake", "free-stream wake (default)"], rows_w), "",
         f"Elliptic wings (straight quarter-chord line). Helmbold: {REFERENCES['helmbold']} "
         "Helmbold's formula is an approximation, so the deviation is information, not an error.", "",
         table(["AR", "VLM CL_alpha", "Helmbold", "VLM vs Helmbold", "lifting line", "VLM e"], rows_h), ""]
    return "\n".join(s)


def section_point_step() -> str:
    """Give the change across the automatic switch for the user manual."""
    rows = []
    for ar in (6, 10, 16):
        low, high = (run(tapered(ar, 1.0, False, angle), "linear", section_point="auto")
                     for angle in (0.99, 1.01))
        lift = high.CL / low.CL
        drag_factor = (high.CDi / high.CL**2) / (low.CDi / low.CL**2)
        rows.append([str(ar), pct(lift - 1), pct(drag_factor - 1)])
    return (
        "The table shows the relative change from 0.99 to 1.01 deg of sweep with "
        f'`section_point="auto"`. The linear solver uses rectangular wings at {np.degrees(ALPHA):g} deg '
        "incidence and 40 strips per semi-span. The change includes the switch to Weissinger points.\n\n"
        + table(["Aspect ratio", "Change in CL", "Change in CDi/CL²"], rows)
    )


def case_sweep() -> str:
    def hd(A, lam_half):
        return 2 * np.pi * A / (2 + np.sqrt(A * A * (1 + np.tan(lam_half) ** 2) + 4))
    rows = []
    base = {}
    for sweep in (0.0, 5.0, 15.0, 30.0, 45.0):
        w = vt.LiftingSurface(semi_span=2.5, sweep_le=np.radians(sweep),
                               sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
        cl = {}
        for solver in ("vlm", "linear"):
            options = {"n_chord": 1} if solver == "vlm" else {"section_point": "auto"}
            cl[solver] = [run(w, solver, n=n, **options).CL / np.sin(ALPHA) for n in (10, 40, 160)]
        if sweep == 0.0:
            base = {k: v[-1] for k, v in cl.items()}
        ratio = cl["vlm"][-1] / base["vlm"]
        ratio_ref = hd(5.0, np.radians(sweep)) / hd(5.0, 0.0)
        rows.append([f"{sweep:g}",
                     " / ".join(f"{v:.4f}" for v in cl["vlm"]),
                     f"{ratio:.4f} ({pct(ratio / ratio_ref - 1.0)} vs Helmbold-Diederich)",
                     " / ".join(f"{v:.4f}" for v in cl["linear"]),
                     pct(cl["linear"][-1] / cl["linear"][0] - 1.0)])
    s = ["## V4. Swept wings: grid convergence", "",
         "Rectangular wing of aspect ratio 5, sweep at the leading edge = sweep of the quarter-chord line. "
         "CL_alpha with 10 / 40 / 160 panels per semi-span (VLM with one chordwise panel).", "",
         table(["sweep [deg]", "VLM CL_alpha", "VLM swept/straight", "lifting line CL_alpha", "lifting line change 10 to 160"], rows), "",
         'The VLM and the corrected lifting line converge with sweep in these cases. With `section_point="auto"`, '
         "the straight wing uses the quarter chord. Each swept wing in the table uses the Weissinger "
         "three-quarter-chord point. The two rules give different limits at zero sweep.", "",
         "<!-- section-point:start -->", "", section_point_step(), "", "<!-- section-point:end -->", ""]
    return "\n".join(s)


def case_tapered_straight_le() -> str:
    rows = []
    for AR in (4.0, 8.0):
        for taper in (0.5, 0.25):
            cla_ref, e_ref = glauert_monoplane(AR, taper)
            ac = tapered(AR, taper, straight_qc=False)
            dl_sweep = np.degrees(np.arctan(abs(0.25 * (taper - 1.0) * 2.0 / (AR * (1.0 + taper))) / 0.5))
            t = run(ac, "linear", n=40, section_point="auto")
            v = run(ac, "vlm", n=40)
            rows.append([f"{AR:g}", f"{taper:g}", f"{dl_sweep:.1f}",
                         pct(lift_slope(t, 'linear') / cla_ref - 1.0), pct(t.e / e_ref - 1.0), t.trust.rating,
                         pct(lift_slope(v, 'vlm') / cla_ref - 1.0)])
    s = ["## V5. Tapered wings with a straight leading edge (lifting-line limit)", "",
         "A straight leading edge with taper gives a forward-swept quarter chord. Its sweep magnitude "
         'exceeds 1 deg in every row. The `section_point="auto"` rule selects Weissinger points. '
         "The table gives errors relative to the straight quarter-chord solution of Glauert "
         "(40 panels per semi-span, default spacing).", "",
         table(["AR", "taper", "quarter-chord sweep [deg]", "lifting line CL_alpha", "lifting line e",
                "lifting line trust", "VLM CL_alpha (lifting-surface effect)"], rows), ""]
    return "\n".join(s)


def case_convergence() -> str:
    w = vt.LiftingSurface(semi_span=4.0, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
    rows = []
    for solver in ("vlm", "linear"):
        for spacing in ("auto", "cosine", "uniform"):
            vals = []
            for n in (10, 20, 40, 80, 160):
                t = run(w, solver, n=n, spacing=spacing)
                vals.append((lift_slope(t, solver), t.e))
            A = assemble_system_matrix(w, vt.FlightCondition(alpha=ALPHA),
                                       vt.SolverSettings(solver_type=solver, n_panels=160, spacing=spacing))
            rows.append([solver, spacing, " / ".join(f"{c:.4f}" for c, _ in vals),
                         " / ".join(f"{e:.4f}" for _, e in vals), f"{np.linalg.cond(A):.1e}"])
    s = ["## V6. Mesh convergence and conditioning", "",
         f"Rectangular wing, aspect ratio 8, alpha = {np.degrees(ALPHA):g} deg; 10 / 20 / 40 / 80 / 160 panels per semi-span. "
         "The condition number is for 160 panels. (The previous solver had condition numbers up to 1e16 "
         "here, from trailing legs that left the bound vortex along the free stream.)", "",
         table(["solver", "spacing", "CL_alpha", "e", "cond(A)"], rows), "",
         "Uniform spacing converges slowly (control points at the strip centres); cosine-type spacing "
         "with control points at the mid parameter converges within 10 to 20 panels.", ""]
    return "\n".join(s)


def case_ground() -> str:
    # 1. Image boundary condition on a tilted, banked ground.
    w = vt.LiftingSurface(semi_span=2.0, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 0.7)])
    ac = vt.Aircraft(surfaces=[w])
    lat = build_lattice(ac, vt.SolverSettings(n_panels=10), collocation="vlm", n_chord=3)
    alpha, phi = np.radians(5.0), np.radians(3.0)
    gp = make_ground_plane(lat, 0.4, alpha, 0.0, phi, height_ref="min")
    src = build_sources(lat, vt.freestream_direction(alpha, 0.0), make_unknown_map(lat, False), gp)
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.5, -2.5, -1.0], [2.0, 2.5, 1.0], size=(200, 3))
    pts = 0.5 * (pts + gp.reflect_points(pts))
    v = induced_velocity(pts, src, rng.normal(size=lat.n_panels))
    resid = float(np.max(np.abs(v @ gp.normal)) / np.max(np.abs(v)))

    # 2. Far from the ground the free-air result returns.
    rect = vt.LiftingSurface(semi_span=3.0, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
    sett = vt.SolverSettings(n_panels=16, n_chord=4)
    free = vt.analyze(rect, settings=sett, alpha_deg=4.0).totals
    far = vt.analyze_ground_effect(rect, h=1e4, alpha_deg=4.0, settings=sett, compute_strike_limit=False)

    # 3. Chordwise convergence of the VLM near the ground.
    rows_nc = []
    for hc in (1.0, 0.3, 0.1, 0.05):
        cls = []
        for nc in (4, 8, 16, 32):
            r = vt.analyze_ground_effect(rect, h=hc, alpha_deg=4.0, height_ref="min",
                                          settings=vt.SolverSettings(n_panels=16, n_chord=nc), compute_strike_limit=False)
            cls.append(r.CL)
        rows_nc.append([f"{hc:g}", " / ".join(f"{c:.4f}" for c in cls)])

    # 4. Lifting line against the VLM (lift increment over free air).
    rows_ll = []
    for AR in (4.0, 8.0):
        wg = vt.LiftingSurface(semi_span=AR / 2, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
        st = vt.SolverSettings(n_panels=24)
        oge = {s: vt.analyze(wg, settings=vt.SolverSettings(solver_type=s, n_panels=24), alpha_deg=4.0).totals.CL
               for s in ("vlm", "linear")}
        for hc in (2.0, 1.25, 0.5):
            out = {}
            for s in ("vlm", "linear"):
                lat_s = build_lattice(vt.Aircraft(surfaces=[wg]), st, collocation="vlm", n_chord=1)
                gp_s = make_ground_plane(lat_s, hc, np.radians(4.0), height_ref="min")
                sol = vt.VortexLatticeSolver() if s == "vlm" else vt.LinearLLTSolver()
                try:
                    r = sol.solve(wg, vt.FlightCondition(alpha=np.radians(4.0)),
                                  vt.SolverSettings(solver_type=s, n_panels=24), ground=gp_s)
                    out[s] = r.totals.CL / oge[s] - 1.0
                except ValueError:
                    out[s] = float("nan")
            ll = "refused" if np.isnan(out["linear"]) else pct(out["linear"])
            rows_ll.append([f"{AR:g}", f"{hc:g}", pct(out["vlm"]), ll])

    # 5. Induced drag against the image Trefftz-plane theory of an elliptic loading.
    rows_ge = []
    for AR in (10.0, 6.0):
        c0 = 4.0 / (np.pi * AR)
        secs = wing_sections_elliptic(c0)
        for sec in secs:
            sec.airfoil = vt.LinearAirfoil(alpha_L0=np.radians(-1.0))
        ell = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=0.5, sections=secs)])
        ell.compute_reference_values()
        st = vt.SolverSettings(solver_type="vlm", n_panels=40, n_chord=6)
        fr = vt.analyze(ell, settings=st, alpha_deg=0.0).totals
        k_free = fr.CDi / fr.CL ** 2
        for hb in (0.5, 0.3, 0.2, 0.1, 0.05):
            g = vt.analyze_ground_effect(ell, h=hb, alpha_deg=0.0, height_ref="qc", settings=st,
                                         compute_strike_limit=False)
            ratio = g.CDi / g.CL ** 2 / k_free
            ref = elliptic_ground_drag_ratio(hb)
            rows_ge.append([f"{AR:g}", f"{hb:g}", f"{ratio:.5f}", f"{ref:.5f}", pct(ratio / ref - 1.0)])

    s = ["## V7. Ground effect (image method)", "",
         f"* Velocity normal to a ground plane tilted by alpha = 5 deg and banked by 3 deg, at 200 points on "
         f"the plane, random circulation: largest |v.n| / |v| = {resid:.1e}.",
         f"* h = 1e4 chords: CL {pct(far.CL / free.CL - 1.0)} and CDi {pct(far.CDi / free.CDi - 1.0)} against free air.",
         "",
         "VLM chordwise convergence (rectangular wing AR 6, alpha 4 deg, h = smallest clearance), CL with 4 / 8 / 16 / 32 chordwise panels:", "",
         table(["h_min/c", "CL"], rows_nc), "",
         "Lift increment over free air, lifting line against VLM (rectangular wings, alpha 4 deg). The "
         "lifting line is refused below h_min/c = 1:", "",
         table(["AR", "h_min/c", "VLM", "lifting line"], rows_ll), "",
         "Induced-drag ratio k_GE / k_free (k = CDi / CL^2) of planar elliptic wings parallel to the ground "
         "(alpha = 0, alpha_L0 = -1 deg, 40 x 6 panels), against the Trefftz-plane image theory of an "
         "elliptic loading (C. Wieselsberger, NACA TM 77, 1922; exact evaluation in "
         "`ventorum.reference.ground_effect`). The reference keeps the loading elliptic; the VLM loading "
         "departs from elliptic near the ground, so the difference grows below h/b = 0.2:", "",
         table(["AR", "h/b", "VLM", "image theory", "difference"], rows_ge), "",
         "Limits that verification cannot remove: the model is a thin, inviscid wing over a flat, "
         "rigid ground with a wake parallel to the ground. Thickness (suction under the wing), viscous "
         "effects and wake deformation are not modelled. Experimental validation is pending.", ""]
    return "\n".join(s)


def case_camber_moment() -> str:
    rows = []
    aL0, cm0 = np.radians(-4.0), -0.093
    af = vt.LinearAirfoil(a0=0.95 * 2 * np.pi, alpha_L0=aL0, Cm0=cm0)
    w = vt.LiftingSurface(semi_span=4.0, sections=[vt.WingSection(0, 1.0, airfoil=af), vt.WingSection(1, 1.0, airfoil=af)])
    for solver in ("vlm", "linear", "fourier"):
        # Zero lift of the linear section relation W . (n - alpha_L0 a_s): tan(alpha) = alpha_L0.
        a = aL0 if solver != "linear" else np.arctan(aL0)
        sett = vt.SolverSettings(solver_type=solver, n_panels=20, wake_alignment="body")
        t = vt.analyze(w, condition=vt.FlightCondition(alpha=a), settings=sett).totals
        rows.append([solver, f"{t.CL:.1e}", f"{t.Cm:.6f}", f"{abs(t.Cm - cm0):.1e}"])
    s = ["## V8. Camber and section pitching moment", "",
         f"Rectangular wing, alpha_L0 = -4 deg, Cm0 = {cm0}, at zero lift (moments about the leading edge). "
         "The pitching moment must equal Cm0.", "",
         table(["solver", "CL", "Cm", "|Cm - Cm0|"], rows), ""]
    return "\n".join(s)


def case_signs() -> str:
    def clb(dih, wake, solver="vlm"):
        w = vt.LiftingSurface(semi_span=5.0, dihedral=np.radians(dih), sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
        sett = vt.SolverSettings(solver_type=solver, n_panels=20, wake_alignment=wake)
        t = [vt.analyze(w, condition=vt.FlightCondition(alpha=np.radians(4), beta=np.radians(b)), settings=sett).totals for b in (-1, 1)]
        return (t[1].Cl - t[0].Cl) / np.radians(2)
    dihedrals = (-5.0, 0.0, 5.0)
    body = {d: clb(d, "body") for d in dihedrals}
    free = {d: clb(d, "freestream") for d in dihedrals}
    llt_body = {d: clb(d, "body", "linear") for d in dihedrals}
    rows = [[f"{d:+g}", f"{body[d]:+.5f}", f"{body[d] - body[0.0]:+.5f}", f"{free[d]:+.5f}", f"{llt_body[d]:+.5f}"]
            for d in dihedrals]

    def fin_beta_derivs():
        wing = vt.LiftingSurface(semi_span=5.0, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
        fin = vt.LiftingSurface(name="fin", semi_span=1.2, dihedral=np.radians(90.0), is_symmetric=False,
                                position=np.array([5.0, 0.0, 0.2]),
                                sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 0.6)])
        ac = vt.Aircraft(surfaces=[wing, fin])
        sett = vt.SolverSettings(solver_type="vlm", n_panels=20, wake_alignment="body")
        t = [vt.analyze(ac, condition=vt.FlightCondition(alpha=np.radians(4), beta=np.radians(b)),
                         settings=sett).totals for b in (-1, 1)]
        db = np.radians(2)
        return (t[1].CY - t[0].CY) / db, (t[1].Cn - t[0].Cn) / db

    cyb_fin, cnb_fin = fin_beta_derivs()
    s = ["## V9. Sign conventions", "",
         "Rolling moment due to sideslip of a rectangular wing (AR 10, alpha 4 deg). Standard convention: "
         "positive dihedral gives Cl_beta < 0. The dihedral term (Cl_beta minus the value of the flat "
         "wing) changes sign with the dihedral. In the vortex-lattice method the flat wing has a Cl_beta "
         "of its own: the Kutta-Joukowski force on the chordwise vortex legs that lie on the surface is "
         "not zero in sideslip. The lifting line has no chordwise extent (forces on the bound vortex "
         "only), so with the body-axis wake its flat-wing value is zero. With the free-stream wake the "
         "wake skew adds a further term.", "",
         table(["dihedral [deg]", "VLM, body-axis wake [1/rad]", "VLM dihedral term [1/rad]",
                "VLM, free-stream wake [1/rad]", "lifting line, body-axis wake [1/rad]"], rows), "",
         "Fin case: the same rectangular wing with an aft fin (vertical surface of semi-span 1.2 m, "
         "root chord 1.0 m, tip chord 0.6 m, at x = 5.0 m, z = 0.2 m), alpha 4 deg, VLM with the "
         "body-axis wake, 20 panels. The fin gives a side force away from the wind (CY_beta < 0) and "
         "weathercock stability (Cn_beta > 0).", "",
         table(["CY_beta [1/rad]", "Cn_beta [1/rad]"], [[f"{cyb_fin:+.5f}", f"{cnb_fin:+.5f}"]]), ""]
    return "\n".join(s)


def case_split_surfaces() -> str:
    from ventorum.geometry import lattice as lattice_module

    n = 40
    sett = vt.SolverSettings(n_panels=n)
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(5.0))

    def surf(name, semi_span, n_panels, **kw):
        return vt.LiftingSurface(name=name, semi_span=semi_span, n_panels=n_panels, spacing="uniform",
                                  sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)], **kw)

    def ac_of(surfaces):
        return vt.Aircraft(surfaces=surfaces, S_ref=8.0, b_ref=8.0, c_ref=1.0)

    def totals(ac, force=None):
        if force is None:
            return vt.analyze(ac, condition=cond, settings=sett).totals
        original = lattice_module.core_groups
        lattice_module.core_groups = lambda surfaces: np.full(len(surfaces), force, dtype=int) if force == 0             else np.arange(len(surfaces))
        try:
            return vt.analyze(ac, condition=cond, settings=sett).totals
        finally:
            lattice_module.core_groups = original

    one = totals(ac_of([surf("one", 4.0, n)]))
    rows = []
    for gap in (0.0, 5e-5):
        inner = surf("inner", 2.0, n // 2)
        outer = surf("outer", 2.0, n // 2, is_symmetric=False, position=np.array([0.0, 2.0 + gap, 0.0]))
        t = totals(ac_of([inner, outer, outer.mirrored()]))
        rows.append([f"split wing, gap {1e3 * gap:g} mm", pct(t.CL / one.CL - 1.0), pct(t.CDi / one.CDi - 1.0)])
    pos = np.array([5.0, 0.0, 0.4])
    wing = surf("wing", 4.0, n)
    vee = surf("vtail", 1.2, 12, dihedral=np.radians(35.0), position=pos)
    half = surf("half", 1.2, 12, dihedral=np.radians(35.0), position=pos, is_symmetric=False)
    t1, t2 = totals(ac_of([wing, vee])), totals(ac_of([wing, half, half.mirrored()]))
    rows.append(["V-tail from two halves", pct(t2.CL / t1.CL - 1.0), pct(t2.CDi / t1.CDi - 1.0)])

    rows2 = []
    for inc in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
        inner = surf("inner", 2.0, n // 2)
        outer = surf("outer", 2.0, n // 2, is_symmetric=False, dihedral=np.radians(8.0),
                     position=np.array([0.0, 2.0, 0.0]), incidence=np.radians(inc))
        ac = ac_of([inner, outer, outer.mirrored()])
        lat = build_lattice(ac, sett, collocation="vlm")
        group = lat.strip_core_group
        joined = group[lat.surfaces[0].strips][0] == group[lat.surfaces[1].strips][0]
        first, second = (sf.edge_te if sf.edge_te_given is None else sf.edge_te_given for sf in lat.surfaces[:2])
        gap = float(np.linalg.norm(second[0] - first[-1]))
        width = 4.0 / n
        rows2.append([f"{inc:g}", f"{1e3 * gap:.1f}", f"{gap / width:.2f}", "yes" if joined else "no",
                      pct(totals(ac).CL / totals(ac, force=0).CL - 1.0),
                      pct(totals(ac, force=1).CL / totals(ac, force=0).CL - 1.0)])
    s = ["## V10. Split surfaces", "",
         "Surfaces that meet along an edge are one vortex sheet. The cross-surface vortex core must not act "
         "between them, so the surfaces must be in one core group even when their edges match only "
         "approximately. Wing of semi-span 4 m and chord 1 m, 40 strips, alpha = 5 deg. Differences are "
         "against the one-piece surface.", "",
         table(["configuration", "CL difference", "CDi difference"], rows), "",
         "Dihedral break of 8 deg at y = 2 m with an incidence step of the outer panel. The gap is the "
         "distance between the two trailing-edge points of the surfaces at the break, and the strip width is "
         "0.1 m. Where the surfaces join, the lattice puts the two edges on one line and closes the gap. The "
         "reference is the same geometry with the two surfaces forced into one core group. \"Separate\" "
         "is the same geometry with every surface in its own group: it shows what the cross-surface core "
         "costs at the join. The join tolerance is 0.999 times the smaller local strip width, with limits "
         "of 1e-6 times the longer edge segment and 0.1 times the shorter edge segment.", "",
         table(["incidence step [deg]", "gap [mm]", "gap / strip width", "joined by the rule",
                "CL, rule vs forced join", "CL, separate vs forced join"], rows2), ""]
    return "\n".join(s)


def verdict(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def _closed_panel_mesh(nodes: np.ndarray, panels: np.ndarray):
    from ventorum.panel3d.mesh import PanelMesh

    return PanelMesh(nodes=nodes, panels=panels, component=np.zeros(len(panels), dtype=int),
                     kind=np.full(len(panels), "surface"), wake_edges=np.empty((0, 4), dtype=int))


def _closed_body_solver(nodes: np.ndarray, panels: np.ndarray):
    # The CPU kernels that the solver family selects ("auto"): Numba when it
    # is available. They agree with the numpy reference kernels to round-off.
    from ventorum.panel3d.solver import PanelSolver
    from ventorum.solvers.panel3d import _auto_cpu_backend

    return PanelSolver(_closed_panel_mesh(nodes, panels), far_ratio=5.0, backend=_auto_cpu_backend()[0])


def case_panel3d_sphere() -> str:
    from ventorum.reference.analytic3d import sphere_cp, sphere_quad_mesh

    flows = (("across the pole axis", 0.0), ("along the pole axis", np.pi / 2.0))
    meshes = ((16, 32), (32, 64))
    max_err: dict[str, list[float]] = {name: [] for name, _ in flows}
    rows = []
    for n_lat, n_lon in meshes:
        nodes, panels = sphere_quad_mesh(1.0, n_lat, n_lon)
        solver = _closed_body_solver(nodes, panels)
        conds = [vt.FlightCondition(V_inf=1.0, alpha=a) for _, a in flows]
        for (name, _), cond, res in zip(flows, conds, solver.solve_conditions(conds)):
            err = res.cp - sphere_cp(solver.centroids, 1.0, vt.freestream_direction(float(cond.alpha), 0.0))
            e_max = float(np.max(np.abs(err)))
            e_rms = float(np.sqrt(np.sum(solver.areas * err ** 2) / np.sum(solver.areas)))
            q_inf = 0.5 * float(cond.rho) * cond.V_inf ** 2
            force = float(np.linalg.norm(np.sum(res.cp[:, None] * solver.areas[:, None] * solver.normals, axis=0)
                                         * q_inf))
            max_err[name].append(e_max)
            if n_lat == meshes[-1][0]:
                falls = e_max < max_err[name][0]
                cp_check = verdict(e_max < 0.03 and falls)
            else:
                cp_check = "-"
            rows.append([f"{n_lat} x {n_lon}", name, f"{e_max:.4f}", f"{e_rms:.5f}", cp_check,
                         "below 1e-12" if force < 1e-12 else f"{force:.1e}", verdict(force < 1e-3)])
    s = ["## V11. 3D panel method: sphere", "",
         "Reference: exact potential flow past a sphere, Cp = 1 - (9/4) sin^2(theta), with theta the angle "
         "between the surface point and the onset direction (H. Lamb, Hydrodynamics, 6th ed., 1932, "
         "article 92; Katz and Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001, section 3.12). Evaluation in "
         "`ventorum.reference.analytic3d.sphere_cp`.", "",
         "Unit sphere, latitude-longitude meshes with the poles on the z axis (triangle fans at the poles), "
         "constant source and doublet panels (`PanelSolver`, far-field ratio 5, automatic CPU kernel selection), "
         "V = 1 m/s. With the flow "
         "across the pole axis the poles sit at the points of highest speed; with the flow along the pole "
         "axis they sit at the stagnation points. The Cp error is taken at the panel centroids; the rms "
         "error is area-weighted. The net force must be zero (d'Alembert's paradox).", "",
         "Limits: largest Cp error below 0.03 at 32 x 64 and smaller than at 16 x 32; net force below "
         "1e-3 N.", "",
         table(["mesh", "flow", "largest Cp error", "rms Cp error", "Cp check", "net force [N]",
                "force check"], rows), ""]
    return "\n".join(s)


# Semi-axes [m], onset [m/s] and tip rule of the ellipsoid case. A tip panel
# is a panel where the exact surface normal turns by more than 0.1 rad
# across the panel in both panel directions (the rule of the solver tests).
_ELL_AXES = (1.0, 0.5, 0.25)
_ELL_STREAM = (10.0, 3.0, -2.0)
_ELL_TIP_TURN = 0.1


def _ellipsoid_errors(n_lat: int, n_lon: int) -> tuple[np.ndarray, np.ndarray]:
    from ventorum.reference.analytic3d import ellipsoid_quad_mesh, ellipsoid_surface_velocity

    a, b, c = _ELL_AXES
    nodes, panels = ellipsoid_quad_mesh(a, b, c, n_lat, n_lon, spacing="cosine")
    solver = _closed_body_solver(nodes, panels)
    v_stream = np.asarray(_ELL_STREAM)
    v_mag = float(np.linalg.norm(v_stream))
    res = solver.solve(vt.FlightCondition(V_inf=v_mag, alpha=float(np.arctan2(v_stream[2], v_stream[0])),
                                          beta=float(-np.arcsin(v_stream[1] / v_mag))))
    speed = np.linalg.norm(res.velocity, axis=-1)
    exact = np.linalg.norm(ellipsoid_surface_velocity(solver.centroids, a, b, c, v_stream), axis=-1)
    rel_err = np.abs(speed - exact) / exact
    grad = nodes[panels] / np.array([a ** 2, b ** 2, c ** 2])
    normal = grad / np.linalg.norm(grad, axis=-1, keepdims=True)

    def turn(i: int, j: int) -> np.ndarray:
        return np.arccos(np.clip(np.sum(normal[:, i] * normal[:, j], axis=-1), -1.0, 1.0))

    tip = np.minimum(np.maximum(turn(0, 1), turn(3, 2)), np.maximum(turn(1, 2), turn(0, 3))) > _ELL_TIP_TURN
    return rel_err, tip


def case_panel3d_ellipsoid() -> str:
    levels = (16, 24, 32)
    rows = []
    tip_err = []
    for k, n_lat in enumerate(levels):
        rel_err, tip = _ellipsoid_errors(n_lat, 2 * n_lat)
        away = float(np.max(rel_err[~tip]))
        tip_err.append(float(np.max(rel_err[tip])))
        if k == 0:
            order, order_check = "-", "-"
        else:
            p = np.log(tip_err[k - 1] / tip_err[k]) / np.log(n_lat / levels[k - 1])
            order, order_check = f"{p:.2f}", verdict(p >= 1.0)
        away_check = verdict(away < 0.02) if n_lat == levels[-1] else "-"
        rows.append([f"{n_lat} x {2 * n_lat}", f"{int(np.sum(tip))} of {tip.size}", f"{100 * away:.3f} %",
                     away_check, f"{100 * tip_err[-1]:.3f} %", order, order_check])
    s = ["## V12. 3D panel method: ellipsoid at oblique onset", "",
         "Reference: exact potential flow past a tri-axial ellipsoid (H. Lamb, Hydrodynamics, 6th ed., 1932, "
         "article 114). For a uniform stream the surface velocity is the tangential part of a scaled stream "
         "vector; evaluation in `ventorum.reference.analytic3d.ellipsoid_surface_velocity`.", "",
         "Ellipsoid with semi-axes 1, 0.5 and 0.25 m, onset velocity (10, 3, -2) m/s, latitude-longitude "
         "meshes with cosine spacing in latitude and the poles on the z axis (`PanelSolver`, far-field ratio "
         "5, automatic CPU kernel selection). The error is the relative error of the surface speed at the "
         "panel centroids. A tip panel is a "
         "panel where the exact surface normal turns by more than 0.1 rad across the panel in both panel "
         "directions. At the tips (x = +-a) the surface is curved in both directions and the flat-panel "
         "centroid lies inside the surface by about h^2 / (8 R), with h the panel size and R the radius of "
         "curvature, so these panels are checked for convergence only. The order is the observed order of "
         "the tip error against the latitude count.", "",
         "Limits: largest error away from the tips below 2 % at 32 x 64; observed order of the tip error "
         "at least 1 on each refinement step.", "",
         table(["mesh", "tip panels", "largest error away from the tips", "check", "largest tip error",
                "tip error order", "order check"], rows), ""]
    return "\n".join(s)


def case_panel3d_thin_wing() -> str:
    from ventorum.solvers.factory import make_solver

    cond = vt.FlightCondition(alpha=np.radians(4.0))

    def wing(shape):
        secs = [vt.WingSection(0.0, 1.0, shape=shape), vt.WingSection(1.0, 1.0, shape=shape)]
        ac = vt.Aircraft(surfaces=[vt.LiftingSurface(name="wing", semi_span=4.0, sections=secs)])
        ac.compute_reference_values()
        return ac

    vlm = make_solver("vlm").solve(wing(None), cond,
                                   vt.SolverSettings(solver_type="vlm", n_panels=40, n_chord=16)).totals
    sett = vt.SolverSettings(solver_type="panel3d", n_chord=40, n_panels=40, panel_kutta="morino")
    res = {}
    rows = []
    for shape in ("0006", "0012", "0018", "0024"):
        t = make_solver("panel3d").solve(wing(shape), cond, sett).totals
        res[shape] = (t.CL, t.Cm, t.CDi)
        rows.append([f"NACA {shape}", f"{t.CL:.5f}", f"{t.Cm:.5f}", f"{t.CDi:.6f}"])
    zero = [2.0 * a - b for a, b in zip(res["0006"], res["0012"])]
    rows.append(["zero thickness (from 0006 and 0012)", f"{zero[0]:.5f}", f"{zero[1]:.5f}", f"{zero[2]:.6f}"])
    rows.append(["VLM, 40 x 16", f"{vlm.CL:.5f}", f"{vlm.Cm:.5f}", f"{vlm.CDi:.6f}"])
    rows_d = []
    for name, val, ref, lim in (("CL", zero[0], vlm.CL, 0.01), ("Cm", zero[1], vlm.Cm, 0.03),
                                ("CDi", zero[2], vlm.CDi, 0.03)):
        d = val / ref - 1.0
        rows_d.append([name, pct(d), f"{100 * lim:g} %", verdict(abs(d) < lim)])
    s = ["## V13. 3D panel method: thin-wing limit", "",
         "Reference: as the thickness goes to zero, the potential flow about a thick wing goes to the "
         "lifting-surface solution of the thin wing (Katz and Plotkin, Low-Speed Aerodynamics, 2nd ed., "
         "2001, chapters 9 and 12). The vortex-lattice method of V3 gives an independent solution of the "
         "thin-wing problem. Both are discretized, so the difference also holds the discretization error "
         "of both methods.", "",
         "Rectangular wing, span 8 m, chord 1 m (AR 8), symmetric NACA sections set by the section shape, "
         "alpha = 4 deg. The 3D panel method (`make_solver(\"panel3d\")`) has 40 spanwise panels per "
         "semi-span and 40 chordwise panels with the Morino Kutta condition; CDi is the Trefftz-plane "
         "induced drag. The zero-thickness values are a linear extrapolation in the thickness from NACA "
         "0006 and 0012. The VLM has 40 spanwise panels per semi-span and 16 chordwise panels. Moments "
         "are about the leading edge.", "",
         table(["section", "CL", "Cm", "CDi"], rows), "",
         "Zero-thickness extrapolation against the VLM:", "",
         table(["coefficient", "difference", "limit", "check"], rows_d), ""]
    return "\n".join(s)


def case_panel3d_ground_images() -> str:
    from ventorum.aero.system import ground_normal
    from ventorum.airfoil import naca
    from ventorum.panel3d.kernels import _precompute_geometry, doublet_potential, influence_matrices
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.post import (
        build_surface_gradient_operator,
        compute_surface_velocity_and_cp,
        integrate_forces_and_moments,
        surface_gradient,
    )
    from ventorum.panel3d.solver import PanelSolver, _standardize_panels
    from ventorum.panel3d.wake import build_wake

    surf = vt.LiftingSurface(name="wing", semi_span=2.0,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    mesh = mesh_lifting_surface(surf, naca("0012", n_points=41, closed_te=True), n_chord=6, n_span=6,
                                half=False)
    alpha, h = np.radians(4.0), 0.5
    cond = vt.FlightCondition(V_inf=15.0, alpha=alpha, h=h)
    solver = PanelSolver(mesh, far_ratio=np.inf)
    res = solver.solve(cond)

    # Explicit mirror body in free air; its wake also follows the free stream.
    k_g = ground_normal(alpha, 0.0, 0.0)
    offset = float(np.dot(solver.ref_point, k_g) - h)
    nodes = mesh.nodes
    nodes_img = nodes - 2.0 * (np.dot(nodes, k_g) - offset)[:, None] * k_g[None, :]
    panels = _standardize_panels(mesh.panels, nodes)
    panels_img = _standardize_panels(panels[:, [0, 3, 2, 1]], nodes_img) + len(nodes)
    nodes_both = np.vstack([nodes, nodes_img])
    panels_both = np.vstack([panels, panels_img])
    n_real = len(panels)
    wake_edges = np.vstack([mesh.wake_edges,
                            mesh.wake_edges + np.array([n_real, n_real, len(nodes), len(nodes)])])
    geom = _precompute_geometry(nodes_both[panels_both])
    wake_dir = vt.freestream_direction(alpha, 0.0)
    wake = build_wake(nodes_both, panels_both, wake_edges, geom.normal, wake_length=solver.wake_length,
                      wake_dir=wake_dir)
    c_wake = doublet_potential(geom.centroid, wake.panels, far_ratio=np.inf)
    b_mat, a_mat = influence_matrices(geom.centroid, nodes_both[panels_both], far_ratio=np.inf)
    for s_i, strip in enumerate(wake.strip_panel_indices):
        cs = np.sum(c_wake[:, strip], axis=1)
        a_mat[:, wake.wake_up[s_i]] += cs
        a_mat[:, wake.wake_lo[s_i]] -= cs
    v_inf = float(cond.V_inf) * wake_dir
    mu = np.linalg.solve(a_mat, -b_mat @ (-np.sum(geom.normal * v_inf, axis=-1)))

    geom_r = _precompute_geometry(nodes[panels])
    grad_op = build_surface_gradient_operator(nodes, panels, geom_r.centroid, geom_r.normal, geom_r.area,
                                              mesh.wake_edges, kinds=mesh.kind)
    _, cp = compute_surface_velocity_and_cp(np.broadcast_to(v_inf, geom_r.centroid.shape), geom_r.normal,
                                            surface_gradient(grad_op, mu[:n_real]), float(cond.V_inf))
    f = integrate_forces_and_moments(cp=cp, areas=geom_r.area, normals=geom_r.normal, centroids=geom_r.centroid,
                                     condition=cond, S_ref=solver.S_ref, b_ref=solver.b_ref, c_ref=solver.c_ref,
                                     ref_point=solver.ref_point)
    lim = 1e-10
    rows = []
    for name, d in (("doublet strength mu", np.max(np.abs(res.mu - mu[:n_real]))),
                    ("Cp", np.max(np.abs(res.cp - cp))),
                    ("CL", abs(res.CL - f["CL"])),
                    ("Cm", abs(res.Cm - f["Cm"]))):
        rows.append([name, "below 1e-12" if d < 1e-12 else f"{d:.1e}", f"{lim:g}", verdict(d < lim)])
    s = ["## V14. 3D panel method: ground images", "",
         "Reference: the method of images. Over a flat ground the flow about the body is the free-air flow "
         "about the body and its mirror image (Katz and Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001, "
         "section 9.4). The image solve of `PanelSolver` must give the same solution as a free-air solve "
         "of the body and an explicit mirror mesh, assembled in this script from the panel influences.", "",
         "Rectangular wing of semi-span 2 m and chord 1 m, NACA 0012, 6 spanwise panels per semi-span and "
         f"6 chordwise panels on each side, mesh of the full span ({n_real} panels), alpha = 4 deg, "
         "h/c = 0.5, exact influences (no far-field expansion). In both models the wake follows the free stream. "
         "The differences are the largest absolute differences on the real body; they must be at round-off level.", "",
         table(["quantity", "largest difference", "limit", "check"], rows), ""]
    return "\n".join(s)


def case_panel2d_karman_trefftz() -> str:
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.reference.karman_trefftz import karman_trefftz_airfoil, karman_trefftz_solution

    center, tau = (-0.07, 0.04), 10.0
    alphas = (0.0, 4.0, 8.0)
    res = solve_inviscid(karman_trefftz_airfoil(center, tau, n_points=201), list(alphas))
    rows = []
    for i, a in enumerate(alphas):
        _, cl_ex = karman_trefftz_solution(center, tau, n_points=201, alpha_deg=a)
        pressure, circulation = res.Cl_pressure[i], res.Cl_circulation[i]
        e_p = pressure / cl_ex - 1.0
        e_c = circulation / cl_ex - 1.0
        e_ratio = pressure / circulation - 1.0
        rows.append([f"{a:g}", f"{cl_ex:.5f}", f"{pressure:.5f}", pct(e_p), verdict(abs(e_p) < 1e-3),
                     f"{circulation:.5f}", pct(e_c), verdict(abs(e_c) < 1e-3),
                     pct(e_ratio), verdict(abs(e_ratio) < 1e-2)])
    rows_cp = []
    errs = []
    levels = (100, 200, 400)
    for k, n in enumerate(levels):
        cp_ex, _ = karman_trefftz_solution(center, tau, n_points=n + 1, alpha_deg=4.0)
        r = solve_inviscid(karman_trefftz_airfoil(center, tau, n_points=n + 1), 4.0)
        errs.append(float(np.max(np.abs(r.Cp[1:-1] - cp_ex[1:-1]))))
        if k == 0:
            order, order_check = "-", "-"
        else:
            p = np.log(errs[k - 1] / errs[k]) / np.log(n / levels[k - 1])
            order, order_check = f"{p:.2f}", verdict(p >= 1.0)
        rows_cp.append([str(n), f"{errs[-1]:.4f}", verdict(errs[-1] < 0.03) if n == 200 else "-",
                        order, order_check])
    s = ["## V15. 2D panel method: Karman-Trefftz section", "",
         "Reference: exact potential flow about a Karman-Trefftz section by conformal mapping of the flow "
         "about a circle, with the Kutta condition at the trailing edge (L. M. Milne-Thomson, Theoretical "
         "Aerodynamics, 4th ed., 1958; Katz and Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001, section "
         "6.6). Evaluation in `ventorum.reference.karman_trefftz`.", "",
         "Circle center (-0.07, 0.04), trailing-edge angle tau = 10 deg, inviscid 2D panel solver "
         "(`ventorum.panel2d.solver.solve_inviscid`) on the exact section nodes with 200 panels. "
         "Cl_pressure comes from the surface pressure integral. Cl_circulation comes from the total "
         "circulation. Each lift must be within 0.1 % of the exact lift. The ratio of pressure lift "
         "to circulation lift must be within 1 % of unity.", "",
         table(["alpha [deg]", "Cl exact", "Cl_pressure", "pressure error", "check", "Cl_circulation",
                "circulation error", "check", "Cl_pressure / Cl_circulation - 1", "check"], rows), "",
         "Largest Cp error at the nodes, alpha = 4 deg, all nodes except the trailing-edge node. At a sharp "
         "trailing edge of angle tau the exact speed is zero, but it rises as r^(tau / (2 pi - tau)) with "
         "the distance r from the edge, so the node values next to the edge converge to it far too slowly for "
         "these meshes (the exponent is small). The order is the observed order "
         "against the panel count. Limits: error below 0.03 at 200 panels; order at least 1 on each "
         "refinement step.", "",
         table(["panels", "largest Cp error", "check", "order", "order check"], rows_cp), ""]
    return "\n".join(s)


def _unsteady_rect_wing(semi_span: float, n_panels: int, chord: float = 1.0) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=semi_span,
        n_panels=n_panels,
        sections=[vt.WingSection(0.0, chord), vt.WingSection(1.0, chord)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25 * chord, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _steady_alpha_slopes(
    ac: vt.Aircraft,
    cond: vt.FlightCondition,
    sett: vt.SolverSettings,
    d_alpha: float = 1e-5,
) -> tuple[float, float]:
    cp = vt.FlightCondition(
        V_inf=cond.V_inf, rho=cond.rho, alpha=cond.alpha + d_alpha,
        beta=cond.beta, phi=cond.phi, h=cond.h,
    )
    cm = vt.FlightCondition(
        V_inf=cond.V_inf, rho=cond.rho, alpha=cond.alpha - d_alpha,
        beta=cond.beta, phi=cond.phi, h=cond.h,
    )
    rp = vt.analyze(ac, cp, sett).totals
    rm = vt.analyze(ac, cm, sett).totals
    return float((rp.CL - rm.CL) / (2.0 * d_alpha)), float((rp.Cm - rm.Cm) / (2.0 * d_alpha))


def _fmt_complex(z: complex) -> str:
    return f"{z.real:+.5f} {z.imag:+.5f}i"


def _fmt_small(d: float, floor: float = 1e-12) -> str:
    return f"below {floor:g}" if d < floor else f"{d:.1e}"


def case_unsteady_rings() -> str:
    from scipy.special import hankel2

    from ventorum.aero import vortex_ring as VR
    from ventorum.geometry import lattice as lattice_mod
    from ventorum.geometry import lattice_cache
    from ventorum.unsteady.harmonic import _HarmonicRingSystem, _solve_harmonic_rings
    from ventorum.unsteady.rings import ground_image_rings
    from ventorum.unsteady.tail import harmonic_tail_normal_influence

    # (a) Steady limit: default settings on AR 6 rectangular wing (24 x 8).
    ac6 = _unsteady_rect_wing(3.0, n_panels=12)
    st6 = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=8)
    tol_def = 5e-3
    rows_a = []
    for h_label, h_val in (("free air", None), ("h/c = 0.5", 0.5)):
        cond = vt.FlightCondition(V_inf=30.0, rho=1.225, alpha=np.radians(4.0), h=h_val)
        res = vt.dynamic_derivatives(ac6, cond, st6, k=(0.0,))
        cla, cma = _steady_alpha_slopes(ac6, cond, st6, d_alpha=1e-5)
        rd = vt.rate_derivatives(ac6, cond, st6, step=0.01, axes="body")
        pairs = [
            ("CL_alpha", res.k0["CL_alpha"], cla),
            ("Cm_alpha", res.k0["Cm_alpha"], cma),
        ]
        if h_val is None:
            # At a loaded mean state in free air, C_q keeps the loaded-mean-state
            # wake terms that the straight-wake rate_derivatives leaves out (see
            # the time-march check below). At alpha = 0 the mean state is
            # unloaded, the two models are the same and the limits must agree.
            cond_q = vt.FlightCondition(V_inf=30.0, rho=1.225, alpha=0.0)
            res_q = vt.dynamic_derivatives(ac6, cond_q, st6, k=(0.0,))
            rd_q = vt.rate_derivatives(ac6, cond_q, st6, step=0.01, axes="body")
            pairs.extend([
                ("CL_q (alpha = 0)", res_q.k0["CL_q"], rd_q.derivatives["CL_q"]),
                ("Cm_q (alpha = 0)", res_q.k0["Cm_q"], rd_q.derivatives["Cm_q"]),
            ])
        else:
            pairs.extend([
                ("CL_q", res.k0["CL_q"], rd.derivatives["CL_q"]),
                ("Cm_q", res.k0["Cm_q"], rd.derivatives["Cm_q"]),
            ])
        if h_val is not None:
            hd = vt.height_derivatives(ac6, cond, st6, h_step=1e-4, alpha_step_deg=1e-3, axes="body")
            pairs.extend([
                ("CL_h", res.k0["CL_h"], hd.derivatives["CL_h"]),
                ("Cm_h", res.k0["Cm_h"], hd.derivatives["Cm_h"]),
            ])
        for name, val, ref in pairs:
            d = abs(val - ref) / max(abs(ref), 1.0)
            rows_a.append([
                h_label, name, f"{val:+.6f}", f"{ref:+.6f}",
                f"{d:.2e}", f"{tol_def:g}", verdict(d < tol_def),
            ])

    # (a2) Loaded pure pitch rate in free air against a small-amplitude time march.
    ac_q = _unsteady_rect_wing(3.0, n_panels=4)
    st_q = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4)
    v_q, k_q, th0 = 25.0, 0.3, np.radians(0.1)
    cond_q = vt.FlightCondition(V_inf=v_q, rho=1.225, alpha=np.radians(5.0))
    res_q = vt.dynamic_derivatives(ac_q, cond_q, st_q, k=(k_q,))
    omega = 2.0 * k_q * v_q / float(ac_q.c_ref)
    period = 2.0 * np.pi / omega
    motion_q = {
        "pitch": lambda t: th0 * np.sin(omega * t),
        "z": lambda t: v_q * th0 * (1.0 - np.cos(omega * t)) / omega,
    }
    dt_q = 0.25 / v_q
    n_q = int(round(5.0 * period / dt_q))
    kw_q = dict(n_steps=n_q, dt=dt_q, initial_wake="steady", initial_wake_length=60.0)
    tr_move = vt.time_response(ac_q, cond_q, st_q, motion=motion_q, **kw_q)
    tr_still = vt.time_response(ac_q, cond_q, st_q, **kw_q)
    t_q = np.asarray(tr_move.time)
    last = t_q >= t_q[-1] - 3.0 * period
    basis = np.column_stack([np.cos(omega * t_q[last]), np.sin(omega * t_q[last]), np.ones(int(last.sum()))])
    tol_q = 3e-3
    rows_q = []
    for name in ("CL", "Cm"):
        dy = np.asarray(getattr(tr_move, name)) - np.asarray(getattr(tr_still, name))
        ref = float(np.linalg.lstsq(basis, dy[last], rcond=None)[0][0] / (th0 * k_q))
        val = float(res_q.derivatives[f"{name}_q"][0])
        d = abs(val - ref) / abs(ref)
        rows_q.append([f"{name}_q", f"{val:+.6f}", f"{ref:+.6f}", f"{d:.2e}", f"{tol_q:g}", verdict(d < tol_q)])

    # (a3) Sideslip: steady ring-march state against the steady vortex lattice.
    d_side = 1e-3
    rows_s, rows_s_info = [], []
    tol_s = 1e-4
    for wa in ("body", "freestream"):
        st_s = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=8, wake_alignment=wa)
        vals = []
        for a_deg in (4.0 - np.degrees(d_side) / 2.0, 4.0 + np.degrees(d_side) / 2.0):
            cond_s = vt.FlightCondition(V_inf=30.0, rho=1.225, alpha=np.radians(a_deg), beta=np.radians(20.0))
            r_s = vt.analyze(ac6, cond_s, st_s)
            tr_s = vt.time_response(ac6, cond_s, st_s, n_steps=1, initial_wake="steady", initial_wake_length=200.0)
            vals.append((r_s.totals.CL, float(tr_s.CL[0]), r_s.totals.Cl, float(tr_s.Cl[0])))
        for name, i_vlm, i_ring in (("CL_alpha", 0, 1), ("Cl_alpha", 2, 3)):
            vlm = (vals[1][i_vlm] - vals[0][i_vlm]) / d_side
            ring = (vals[1][i_ring] - vals[0][i_ring]) / d_side
            d = abs(ring - vlm) / abs(vlm)
            if wa == "body":
                rows_s.append([name, f"{vlm:+.6f}", f"{ring:+.6f}", f"{d:.2e}", f"{tol_s:g}", verdict(d < tol_s)])
            else:
                rows_s_info.append([name, f"{vlm:+.6f}", f"{ring:+.6f}", f"{100.0 * (ring - vlm) / abs(vlm):+.2f} %"])

    # (b) Exact-equivalence settings (TE closure at TE, zero core) on AR 6 (24 x 8).
    rows_b = []
    old_crf = lattice_mod.CORE_RADIUS_FRACTION
    lattice_mod.CORE_RADIUS_FRACTION = 0.0
    lattice_cache.clear()
    try:
        for h_label, h_val in (("free air", None), ("h/c = 0.5", 0.5)):
            cond = vt.FlightCondition(V_inf=30.0, rho=1.225, alpha=np.radians(4.0), h=h_val)
            lat = build_lattice(ac6, st6, collocation="vlm", n_chord=8)
            gp = (
                make_ground_plane(lat, h_val, cond.alpha, cond.beta, ref_point=ac6.ref_point, height_ref="ref")
                if h_val is not None
                else None
            )
            resp = _solve_harmonic_rings(
                lat, cond, [0.0],
                S_ref=ac6.S_ref, b_ref=ac6.b_ref, c_ref=ac6.c_ref,
                ground=gp, ref_point=ac6.ref_point, te_extension_fraction=0.0, rc=0.0,
            )
            cla, cma = _steady_alpha_slopes(ac6, cond, st6, d_alpha=1e-5)
            rd = vt.rate_derivatives(ac6, cond, st6, step=0.01, axes="body")
            entries = [
                ("CL_alpha", resp.k0_pitch.CL, cla, 1e-8, 1e-9),
                ("Cm_alpha", resp.k0_pitch.Cm, cma, 1e-8, 1e-9),
                ("CL_q", resp.k0_pitch_rate.CL, rd.derivatives["CL_q"], 1e-12, 1e-12),
                ("Cm_q", resp.k0_pitch_rate.Cm, rd.derivatives["Cm_q"], 1e-12, 1e-12),
            ]
            if h_val is not None:
                hd = vt.height_derivatives(ac6, cond, st6, h_step=1e-4, alpha_step_deg=1e-3, axes="body")
                entries.extend([
                    ("CL_h", resp.k0_heave.CL, hd.derivatives["CL_h"], 1e-8, 1e-9),
                    ("Cm_h", resp.k0_heave.Cm, hd.derivatives["Cm_h"], 1e-8, 1e-9),
                ])
            for name, val, ref, lim, floor in entries:
                d = abs(val - ref) / max(abs(ref), 1.0)
                rows_b.append([
                    h_label, name, f"{val:+.6f}", f"{ref:+.6f}",
                    _fmt_small(d, floor), f"{lim:g}", verdict(d < lim),
                ])
    finally:
        lattice_mod.CORE_RADIUS_FRACTION = old_crf
        lattice_cache.clear()

    # (c) Mirror-wing parity: ground images vs explicit antiphase two-wing free-air model (8 x 4).
    ac_c = _unsteady_rect_wing(3.0, n_panels=4)
    lat_c = build_lattice(ac_c, n_chord=4, chord_spacing="uniform")
    cond_c = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=np.radians(4.0), h=0.5)
    gp_c = make_ground_plane(lat_c, 0.5, cond_c.alpha, cond_c.beta, ref_point=ac_c.ref_point, height_ref="ref")
    k_c = 0.2
    sys_ge = _HarmonicRingSystem(
        lat_c, cond_c, S_ref=ac_c.S_ref, b_ref=ac_c.b_ref, c_ref=ac_c.c_ref,
        ground=gp_c, ref_point=ac_c.ref_point, wake_chords=5.0, use_tail=True,
    )
    rhs_ge, G_ge = sys_ge.solve_circulations(k_c, solve_method="woodbury")
    rings = sys_ge.rings
    img = ground_image_rings(rings, gp_c, wake_dir=rings.wake_dir)
    n_p, n_s, te_idx = rings.n_panels, rings.n_strips, rings.te_indices
    dx_w, dt, n_rows = sys_ge.dx_w, sys_ge.dt, sys_ge.n_wake_rows
    omega_c = 2.0 * k_c * cond_c.V_inf / ac_c.c_ref
    kappa_c = omega_c / cond_c.V_inf
    cp_2 = np.concatenate([rings.cp, gp_c.reflect_points(rings.cp)], axis=0)
    n_2 = np.concatenate([rings.normal_bc, gp_c.reflect_directions(rings.normal_bc)], axis=0)
    c_2 = np.concatenate([rings.corners, img.corners], axis=0)
    rc_2 = np.concatenate([rings.rc, rings.rc], axis=0)
    rc_te_2 = np.concatenate([rings.rc[te_idx], rings.rc[te_idx]], axis=0)
    A_2 = VR.ring_normal_influence(cp_2, n_2, c_2, rc_2).astype(np.complex128)
    te_l_2 = np.concatenate([rings.te_left, img.te_left], axis=0)
    te_r_2 = np.concatenate([rings.te_right, img.te_right], axis=0)
    wd_2 = np.concatenate([rings.wake_dir, img.wake_dir], axis=0)
    te_idx_2 = np.concatenate([te_idx, te_idx + n_p])
    lags_c = np.exp(-1j * omega_c * np.arange(1, n_rows + 1, dtype=float) * dt)
    W_2 = np.zeros((2 * n_p, 2 * n_s), dtype=np.complex128)
    for m in range(n_rows):
        p0_l = te_l_2 + (m * dx_w) * wd_2
        p0_r = te_r_2 + (m * dx_w) * wd_2
        w_corners = np.stack([p0_l, p0_r, p0_r + dx_w * wd_2, p0_l + dx_w * wd_2], axis=1)
        W_2 += lags_c[m] * VR.ring_normal_influence(cp_2, n_2, w_corners, rc_te_2)
    phase0_c = np.exp(-1j * omega_c * (n_rows + 0.5) * dt)
    W_2 += phase0_c * harmonic_tail_normal_influence(
        cp_2, n_2, te_l_2 + (n_rows * dx_w) * wd_2, te_r_2 + (n_rows * dx_w) * wd_2, wd_2, kappa_c, rc_te_2,
    )
    A_2[:, te_idx_2] += W_2
    G_2 = np.linalg.solve(A_2, np.concatenate([rhs_ge, rhs_ge], axis=0))
    tol_ro = 1e-12
    rows_c = []
    for col, motion in ((0, "heave"), (1, "pitch")):
        scale = max(float(np.max(np.abs(G_ge[:, col]))), 1.0)
        g_max = float(np.max(np.abs(G_ge[:, col])))
        g_real_max = float(np.max(np.abs(G_2[:n_p, col])))
        g_img_max = float(np.max(np.abs(G_2[n_p:, col])))
        d_real = float(np.max(np.abs(G_2[:n_p, col] - G_ge[:, col]))) / scale
        d_img = float(np.max(np.abs(G_2[n_p:, col] + G_ge[:, col]))) / scale
        rows_c.append([
            f"{motion}, real wing", f"{g_max:.5f}", f"{g_real_max:.5f}",
            _fmt_small(d_real), f"{tol_ro:g}", verdict(d_real < tol_ro),
        ])
        rows_c.append([
            f"{motion}, mirror wing (antiphase)", f"{g_max:.5f}", f"{g_img_max:.5f}",
            _fmt_small(d_img), f"{tol_ro:g}", verdict(d_img < tol_ro),
        ])

    # (d) Rank-n_strips Woodbury update vs direct complex LU solve (12 x 4, h/c = 0.5).
    ac_d = _unsteady_rect_wing(3.0, n_panels=6)
    lat_d = build_lattice(ac_d, n_chord=4, chord_spacing="uniform")
    cond_d = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=np.radians(4.0), h=0.5)
    gp_d = make_ground_plane(lat_d, 0.5, cond_d.alpha, cond_d.beta, ref_point=ac_d.ref_point, height_ref="ref")
    ks_d = (0.05, 0.2, 0.5)
    sys_d = _HarmonicRingSystem(
        lat_d, cond_d, S_ref=ac_d.S_ref, b_ref=ac_d.b_ref, c_ref=ac_d.c_ref,
        ground=gp_d, ref_point=ac_d.ref_point,
    )
    r_wb = sys_d.solve(ks_d, solve_method="woodbury")
    r_dir = sys_d.solve(ks_d, solve_method="direct")
    rows_d = []
    for i, kv in enumerate(ks_d):
        for label, wb_val, dr_val in (
            ("heave CL", complex(r_wb.heave.CL[i]), complex(r_dir.heave.CL[i])),
            ("pitch CL", complex(r_wb.pitch.CL[i]), complex(r_dir.pitch.CL[i])),
            ("pitch Cm", complex(r_wb.pitch.Cm[i]), complex(r_dir.pitch.Cm[i])),
        ):
            d = abs(wb_val - dr_val) / max(abs(dr_val), 1.0)
            rows_d.append([
                f"{kv:g}", label, _fmt_complex(wb_val), _fmt_complex(dr_val),
                _fmt_small(d), f"{tol_ro:g}", verdict(d < tol_ro),
            ])

    # (e) High aspect ratio (AR 40, 40 x 8): mid-span strip heave lift vs Theodorsen C(k).
    ac_e = _unsteady_rect_wing(20.0, n_panels=20)
    lat_e = build_lattice(ac_e, n_chord=8, chord_spacing="uniform")
    cond_e = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=0.0)
    ks_e = (0.1, 0.2, 0.5)
    r_e = _solve_harmonic_rings(
        lat_e, cond_e, ks_e, S_ref=ac_e.S_ref, b_ref=ac_e.b_ref, c_ref=ac_e.c_ref,
        ref_point=ac_e.ref_point, wake_chords=10.0, use_tail=True,
    )
    mid_strip = int(np.argmin(np.abs(lat_e.qc_mid[:, 1])))
    tol_theo = 0.01
    rows_e = []
    for i, kv in enumerate(ks_e):
        h1, h0 = hankel2(1, kv), hankel2(0, kv)
        ck = complex(h1 / (h1 + 1j * h0))
        cl_theo = 2.0 * np.pi * kv * kv - 4.0j * np.pi * kv * ck
        cl_mid = complex(r_e.heave.strip_cl[i, mid_strip])
        rel = abs(cl_mid - cl_theo) / abs(cl_theo)
        rows_e.append([
            f"{kv:g}", _fmt_complex(ck), _fmt_complex(cl_mid), _fmt_complex(cl_theo),
            f"{100.0 * rel:.3f} %", f"{100.0 * tol_theo:g} %", verdict(rel < tol_theo),
        ])

    # (f) Trailing-edge load correction: chordwise order of Re(Cm_alpha_dot) at k = 0.2 (AR 6, 24 x N_c),
    # N_c = 8, 16, 32.
    ac_f = _unsteady_rect_wing(3.0, n_panels=12)
    k_f = 0.2
    rows_f = []
    for h_label, h_val in (("free air", None), ("h/c = 0.5", 0.5)):
        cond_f = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=0.0, h=h_val)
        vals = {True: [], False: []}
        for n_c in (8, 16, 32):
            lat_f = build_lattice(ac_f, n_chord=n_c, chord_spacing="uniform")
            gp_f = (
                make_ground_plane(lat_f, h_val, cond_f.alpha, cond_f.beta, ref_point=ac_f.ref_point, height_ref="ref")
                if h_val is not None
                else None
            )
            sys_f = _HarmonicRingSystem(
                lat_f, cond_f, S_ref=ac_f.S_ref, b_ref=ac_f.b_ref, c_ref=ac_f.c_ref,
                ground=gp_f, ref_point=ac_f.ref_point, wake_chords=5.0, use_tail=True,
            )
            for te_on in (True, False):
                rf = sys_f.solve([k_f], te_correction=te_on)
                cm_adot = ((rf.heave.Cm[0] - rf.k0_heave.Cm) / (-2.0j * k_f) - rf.k0_pitch.Cm) / (1j * k_f)
                vals[te_on].append(float(cm_adot.real))
        for te_on in (True, False):
            v = vals[te_on]
            p = float(np.log2(abs(v[0] - v[1]) / abs(v[1] - v[2])))
            if te_on:
                rule, ok = "p >= 1.50", p >= 1.5
            else:
                rule, ok = "abs(p - 1) <= 0.20", abs(p - 1.0) <= 0.20
            rows_f.append([
                h_label, "on" if te_on else "off", " / ".join(f"{x:+.6f}" for x in v),
                f"{p:.2f}", rule, verdict(ok),
            ])

    # (g) Far-wake tail: 5 chords + tail vs 40 chords + tail (AR 6, 16 x 4).
    ac_g = _unsteady_rect_wing(3.0, n_panels=8)
    lat_g = build_lattice(ac_g, n_chord=4, chord_spacing="uniform")
    ks_g = (0.05, 0.5)
    tol_tail = 5e-5
    rows_g = []
    for h_label, h_val in (("free air", None), ("h/c = 0.5", 0.5)):
        cond_g = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=np.radians(4.0), h=h_val)
        gp_g = (
            make_ground_plane(lat_g, h_val, cond_g.alpha, cond_g.beta, ref_point=ac_g.ref_point, height_ref="ref")
            if h_val is not None
            else None
        )
        r5 = _solve_harmonic_rings(
            lat_g, cond_g, ks_g, S_ref=ac_g.S_ref, b_ref=ac_g.b_ref, c_ref=ac_g.c_ref,
            ground=gp_g, ref_point=ac_g.ref_point, wake_chords=5.0, use_tail=True,
        )
        r40 = _solve_harmonic_rings(
            lat_g, cond_g, ks_g, S_ref=ac_g.S_ref, b_ref=ac_g.b_ref, c_ref=ac_g.c_ref,
            ground=gp_g, ref_point=ac_g.ref_point, wake_chords=40.0, use_tail=True,
        )
        for i, kv in enumerate(ks_g):
            for label, v5, v40 in (
                ("heave CL", complex(r5.heave.CL[i]), complex(r40.heave.CL[i])),
                ("pitch CL", complex(r5.pitch.CL[i]), complex(r40.pitch.CL[i])),
                ("pitch Cm", complex(r5.pitch.Cm[i]), complex(r40.pitch.Cm[i])),
            ):
                d = abs(v5 - v40) / max(abs(v40), 1.0)
                rows_g.append([
                    h_label, f"{kv:g}", label, _fmt_complex(v5), _fmt_complex(v40),
                    f"{d:.2e}", f"{tol_tail:g}", verdict(d < tol_tail),
                ])

    s = [
        "## V16. Unsteady vortex-ring lattice (harmonic)", "",
        "Reference: J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press, 2001, "
        "chapters 12 and 13 (vortex-ring lattice, unsteady Bernoulli loads and method of images); "
        "T. Theodorsen, General theory of aerodynamic instability and the mechanism of flutter, NACA Report 496, "
        "1935 (2D thin-airfoil harmonic lift); W. P. Rodden and J. P. Giesing, Journal of Aircraft 7(3), 1970, "
        "pp. 272-275 (oscillatory derivatives); M. Parenteau, PhD thesis, Polytechnique Montreal, 2021, chapter 4 "
        "(rank-n_strips Woodbury solve and loaded-mean-state terms).", "",
        "All wings below are flat rectangular wings of chord c = 1 m with the moment reference and pitch pivot at "
        "the quarter chord (x = 0.25 c), uniform chordwise spacing and default half-cosine spanwise spacing. "
        "Derivatives use body axes, rates normalised by c / (2 V), and height derivatives per unit h / c.", "",
        "### Steady limit (default settings)", "",
        "Rectangular AR 6 wing (12 panels per semi-span, 24 strips across the full span, 8 chordwise panels, "
        "192 rings), V = 30 m/s, alpha = 4 deg. `dynamic_derivatives` at k -> 0 against central-difference "
        "slopes of `analyze` (d_alpha = 1e-5 rad), `rate_derivatives` (step = 0.01) and `height_derivatives` "
        "(h_step = 1e-4 m).", "",
        table(["case", "derivative", "dynamic_derivatives", "steady reference", "difference", "limit", "check"], rows_a), "",
        "Tolerance: scaled difference |val - ref| / max(|ref|, 1) below 5e-3, because the default trailing-edge "
        "ring closure (0.25 dx_TE aft of the trailing edge) and default vortex core differ slightly from the "
        "steady horseshoe lattice. The free-air pitch-rate rows use alpha = 0 (an unloaded mean state): at a "
        "loaded mean state in free air, `dynamic_derivatives` keeps the loaded-mean-state wake terms in C_q, "
        "which the straight-wake `rate_derivatives` leaves out. The next table checks that state.", "",
        "### Loaded pure pitch rate in free air against a time march", "",
        "Rectangular AR 6 wing (4 panels per semi-span, 8 strips x 4 chordwise = 32 rings), V = 25 m/s, "
        "alpha = 5 deg, free air, k = 0.3. `dynamic_derivatives` C_q against a small-amplitude `time_response` "
        "of the pure pitch-rate motion: pitch 0.1 deg sin(omega t) with heave z = V theta0 (1 - cos(omega t)) / "
        "omega, so the incidence stays constant, from a steady start (60 m starting wake), 5 periods. The "
        "reference is the in-phase part of the load change over the last 3 periods, minus a march without "
        "motion, divided by theta0 k.", "",
        table(["derivative", "dynamic_derivatives", "time march", "rel. difference", "limit", "check"], rows_q), "",
        "Tolerance: relative difference below 3e-3, because the march has a finite starting wake and the "
        "harmonic system a finite discrete wake with a far-wake tail.", "",
        "### Sideslip: steady ring state against the steady vortex lattice", "",
        "Same AR 6 wing (24 x 8), V = 30 m/s, alpha = 4 deg, beta = 20 deg, free air. Central differences "
        "(d_alpha = 1e-3 rad) of `analyze` against the steady state of the ring lattice: step 0 of "
        "`time_response` with a steady starting wake of 200 m. With the wake along the body x axis "
        "(`wake_alignment=\"body\"`) the two lattices have the same wake, and they must agree.", "",
        table(["derivative", "steady lattice", "ring lattice", "rel. difference", "limit", "check"], rows_s), "",
        "Tolerance: relative difference below 1e-4 (the default trailing-edge ring closure and vortex core).", "",
        "With the free-stream wake (`wake_alignment=\"freestream\"`, the default) the two lattices differ in "
        "sideslip: the steady horseshoe legs leave the bound vortex along the free stream, while the ring "
        "lattice keeps its side edges along the panels and starts the wake at the trailing edge. The rolling "
        "moment due to alpha is the sensitive output. This table is information, not a check.", "",
        table(["derivative", "steady lattice", "ring lattice", "ring vs steady"], rows_s_info), "",
        "### Steady limit (exact-equivalence settings)", "",
        "Same AR 6 wing (24 x 8), V = 30 m/s, alpha = 4 deg, with trailing-edge closure at the trailing edge "
        "(`te_extension_fraction = 0`) and zero vortex core (`rc = 0`, `CORE_RADIUS_FRACTION = 0`) via "
        "`_solve_harmonic_rings`.", "",
        table(["case", "derivative", "harmonic k -> 0", "steady reference", "difference", "limit", "check"], rows_b), "",
        "Tolerance: scaled difference below 1e-12 for linear pitch-rate derivatives (round-off) and below 1e-8 "
        "for alpha and height slopes (central finite-difference truncation error of the steady references and "
        "loaded-mean-state geometry derivatives).", "",
        "### Mirror-wing parity in ground effect", "",
        "Rectangular AR 6 wing (4 panels per semi-span, 8 strips x 4 chordwise = 32 rings), V = 20 m/s, "
        "alpha = 4 deg, h/c = 0.5, k = 0.2, 5-chord discrete wake plus 3D harmonic tail. Ground-image ring "
        "circulations against an explicit 64-ring free-air two-wing model moving in antiphase.", "",
        table(["motion and wing", "ground-image max |Gamma| [m^2/s]", "two-wing max |Gamma| [m^2/s]",
               "difference", "limit", "check"], rows_c), "",
        "Tolerance: scaled circulation difference max |Gamma_img_sys - Gamma_2w| / max(|Gamma|, 1) below 1e-12, "
        "because the image operator is algebraically identical to the antiphase two-wing free-air system up to "
        "floating-point round-off.", "",
        "### Rank-n_strips Woodbury update against direct complex LU", "",
        "Rectangular AR 6 wing (6 panels per semi-span, 12 strips x 4 chordwise = 48 rings), V = 25 m/s, "
        "alpha = 4 deg, h/c = 0.5. Complex responses from the Woodbury solve against direct complex LU.", "",
        table(["k", "response", "Woodbury", "direct LU", "difference", "limit", "check"], rows_d), "",
        "Tolerance: scaled complex difference |wb - direct| / max(|direct|, 1) below 1e-12, because the "
        "rank-n_strips Woodbury update solves the same linear system as the direct complex LU factorisation up "
        "to round-off.", "",
        "### High aspect ratio against Theodorsen C(k)", "",
        "Rectangular AR 40 wing (20 panels per semi-span, 40 strips x 8 chordwise = 320 rings), V = 20 m/s, "
        "alpha = 0 deg, free air, 10-chord discrete wake plus 3D tail. Mid-span strip heave lift coefficient "
        "per unit z / c against 2D Theodorsen theory cl_2d(k) = 2 pi k^2 - 4 pi i k C(k) with "
        "C(k) = H_1^(2)(k) / (H_1^(2)(k) + i H_0^(2)(k)) from `scipy.special.hankel2` (Theodorsen, NACA "
        "Report 496, 1935).", "",
        table(["k", "C(k)", "mid-span cl (AR 40)", "Theodorsen cl_2d", "rel. difference", "limit", "check"], rows_e), "",
        "Tolerance: relative complex magnitude difference |cl - cl_2d| / |cl_2d| below 1 %, to allow for finite "
        "aspect ratio (AR 40) and 8-panel chordwise discretisation against the continuous 2D limit.", "",
        "### Trailing-edge load correction (chordwise convergence)", "",
        "Rectangular AR 6 wing (12 panels per semi-span, 24 strips x N_c chordwise with N_c = 8, 16, 32), "
        "V = 20 m/s, alpha = 0 deg, k = 0.2, 5-chord discrete wake plus 3D tail. Observed chordwise order "
        "p = log2(|v_8 - v_16| / |v_16 - v_32|) of Re(Cm_alpha_dot) with and without the trailing-edge boundary "
        "correction.", "",
        table(["case", "TE correction", "Re(Cm_alpha_dot) (8 / 16 / 32)", "order p", "requirement", "check"],
              rows_f), "",
        "Requirement: the correction must raise the order from first order to second order. Without the "
        "correction the order must be within 0.20 of 1. With the correction the order must be at least 1.5. "
        "With the correction the differences between the meshes are small (near 1e-4), so a three-mesh "
        "estimate of the order scatters around 2; the check therefore tests that the order is clearly above "
        "first order, not that it equals 2.", "",
        "### Far-wake tail accuracy", "",
        "Rectangular AR 6 wing (8 panels per semi-span, 16 strips x 4 chordwise = 64 rings), V = 20 m/s, "
        "alpha = 4 deg. Complex responses with a 5-chord discrete wake plus the 3D harmonic tail against a "
        "40-chord discrete wake plus the tail.", "",
        table(["case", "k", "response", "5 chords + tail", "40 chords + tail", "difference", "limit", "check"], rows_g), "",
        "Tolerance: scaled complex difference |v_5 - v_40| / max(|v_40|, 1) below 5e-5, which bounds the "
        "discrete-to-continuous wake transition error between 5 and 40 chords when the 3D harmonic tail closes "
        "the wake.", "",
    ]
    return "\n".join(s)


def main(out_path: str | None = None) -> Path:
    t0 = time.perf_counter()
    parts = [
        "# Ventorum verification report", "",
        f"Generated by `validation/run_verification.py` on {datetime.date.today().isoformat()} "
        f"(Python {platform.python_version()}, numpy {np.__version__}). All numbers are computed by "
        "the script; there are no hard-coded results.", "",
        "Verification checks that the solvers solve their equations correctly, against closed forms "
        "and independent solutions of the same theories, and measures the limits of each method. It "
        "is not validation against experiment. Experimental validation needs datasets with full "
        "provenance (see `validation/experimental/README.md`); none are included yet.", "",
    ]
    # The report verifies the reference (CPU) solvers, so its numbers do not
    # depend on the GPU of the machine. The GPU pipelines are checked against
    # them by tests/test_gpu_pipeline.py.
    from ventorum import gpu

    old_device = gpu.get_device()
    gpu.set_device("cpu")
    try:
        for fn in (case_elliptic, case_glauert, case_lifting_surface, case_sweep, case_tapered_straight_le,
                   case_convergence, case_ground, case_camber_moment, case_signs, case_split_surfaces,
                   case_panel3d_sphere, case_panel3d_ellipsoid, case_panel3d_thin_wing,
                   case_panel3d_ground_images, case_panel2d_karman_trefftz, case_unsteady_rings):
            parts.append(fn())
    finally:
        gpu.set_device(old_device)
    parts.append(f"Run time: {time.perf_counter() - t0:.1f} s.")
    out = Path(out_path) if out_path else ROOT / "docs" / "verification_report.md"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out


def failed_rows(text: str) -> list[str]:
    """Return the table rows of a report that show a failed check.

    Parameters
    ----------
    text : str
        Text of a verification report.

    Returns
    -------
    list of str
        The table rows with a cell that holds the verdict "FAIL", in the
        order of the report.
    """
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if verdict(False) in cells:
            rows.append(stripped)
    return rows


def cli(argv: list[str] | None = None) -> int:
    """Write the report and return the exit code of the script.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name: an optional output path.

    Returns
    -------
    int
        0 when every check passes, 1 when one or more checks fail. The
        report is written in both cases.
    """
    args = sys.argv[1:] if argv is None else argv
    out = main(args[0] if args else None)
    print(out)
    failures = failed_rows(out.read_text(encoding="utf-8"))
    if failures:
        print(f"run_verification: {len(failures)} failed checks:", file=sys.stderr)
        for row in failures:
            print(f"  {row}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
