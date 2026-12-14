"""Local onset Mach checks must preserve the time-domain aerodynamic history."""

import warnings
import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.trust import _compressibility_outcome, isa_speed_of_sound, uncertainty_bands
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.derivatives import _build_unsteady_trust
from ventorum.unsteady.timedomain import _TimeDomainStepper
from ventorum.aero.system import freestream_direction


def _inputs():
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                  vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    condition = vt.FlightCondition(V_inf=0.25 * isa_speed_of_sound(1.225), rho=1.225)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8,
                                 chord_spacing="uniform")
    return wing, condition, settings


def _run(kind="gust", peak=0.35):
    wing, condition, settings = _inputs()
    increment = (peak - 0.25) * isa_speed_of_sound(condition.rho)
    direction = freestream_direction(condition.alpha, condition.beta)
    if kind == "gust":
        def gust(points, t):
            velocity = np.zeros_like(points)
            velocity[:] = increment * min(t / 0.002, 1.0) * direction
            return velocity
        kwargs = {"gust": gust}
    else:
        kwargs = {"motion": {"x": lambda t: -increment * t}}
    return vt.time_response(wing, condition, settings, n_steps=3, dt=0.001,
                            store="strengths", **kwargs)


def _mach_warnings(caught):
    return [item for item in caught if "local onset Mach" in str(item.message)]


@pytest.mark.parametrize("kind", ["gust", "translation"])
@pytest.mark.parametrize("peak", [0.35, 0.8, 1.2])
def test_local_mach_warns_once_and_uses_steady_penalty(kind, peak):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run(kind, peak)
    assert len(_mach_warnings(caught)) == 1
    assert _mach_warnings(caught)[0].category is RuntimeWarning
    assert result.peak_local_mach == pytest.approx(peak)
    peak_time = 0.002 if kind == "gust" else result.time[np.argmax(np.abs(result.x_dot))]
    assert result.peak_local_mach_time == pytest.approx(peak_time)
    stated = vt.FlightCondition(V_inf=peak * isa_speed_of_sound(1.225), mach=peak if peak < 1.0 else None)
    penalty = _compressibility_outcome(stated)[0]
    assert result.trust.factors["compressibility"] == pytest.approx(penalty)
    assert result.trust.score < result.base.totals.trust.score
    cap = max(0.0, 1.0 - min(1.0, sum(
        v for k, v in result.trust.factors.items() if k != "error_model"
    )))
    assert result.trust.score <= cap
    assert result.trust.rating == "UNRELIABLE"
    assert result.base.totals.trust.factors["compressibility"] == 0.0
    assert (result.trust.uncertainty_CL, result.trust.uncertainty_CDi,
            result.trust.uncertainty_LD) == uncertainty_bands(
                result.base.totals.CL, result.base.totals.CDi,
                result.base.totals.CD_total, result.trust.score,
            )
    note = next(n for n in result.trust_notes if "local onset Mach" in n)
    assert f"{peak:.6g}" in note and "t = " in note and " s" in note
    assert note in result.trust.warnings and note in result.notes
    assert result.to_dict()["peak_local_mach"] == result.peak_local_mach


def test_below_limit_reports_peak_without_changing_trust():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run(peak=0.28)
    assert not _mach_warnings(caught)
    assert result.peak_local_mach == pytest.approx(0.28)
    assert result.trust.score == result.base.totals.trust.score
    assert result.trust.rating == result.base.totals.trust.rating
    assert result.trust.factors == result.base.totals.trust.factors


def test_at_limit_warns_without_inventing_a_steady_penalty():
    wing, condition, settings = _inputs()
    condition.alpha = 0.0
    condition.V_inf = 0.3 * isa_speed_of_sound(condition.rho)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vt.time_response(wing, condition, settings, n_steps=1)
    assert len(_mach_warnings(caught)) == 1
    assert result.peak_local_mach == pytest.approx(0.3)
    assert result.trust.factors["compressibility"] == result.base.totals.trust.factors["compressibility"]


def test_spatial_peak_uses_all_control_points_and_condition_sound_speed():
    wing, condition, settings = _inputs()
    condition.rho = 0.8
    sound = isa_speed_of_sound(condition.rho)
    condition.V_inf = 0.25 * sound
    direction = freestream_direction(condition.alpha, condition.beta)
    lattice = build_lattice(vt.Aircraft(surfaces=[wing]), settings, collocation="vlm", n_chord=8,
                            chord_spacing="uniform")

    def gust(points, t):
        return (0.04 * sound * np.abs(points[:, 1]))[:, None] * direction

    with pytest.warns(RuntimeWarning, match="local onset Mach"):
        result = vt.time_response(wing, condition, settings, n_steps=1)
        # No gust in the first run: the mean Mach remains below the limit.
        assert result.peak_local_mach == pytest.approx(0.25)
        result = vt.time_response(wing, condition, settings, n_steps=1, gust=gust)
    expected = 0.25 + 0.04 * np.max(np.abs(lattice.cp[:, 1]))
    assert result.peak_local_mach == pytest.approx(expected)
    assert np.array_equal(result.gust_velocity, np.zeros_like(result.gust_velocity))


@pytest.mark.parametrize("base", [None, vt.TrustScore(
    score=0.05, rating="UNRELIABLE", factors={"compressibility": 0.9},
)])
def test_history_note_without_trust_and_existing_stronger_penalty(base):
    with pytest.warns(RuntimeWarning, match="local onset Mach"):
        trust, notes = _build_unsteady_trust(
            base, n_chord=8, dx_te_ratio=np.ones(1), k_values=np.zeros(1),
            wake_chords=5.0, peak_local_mach=0.35, peak_local_mach_time=0.01,
        )
    assert len(notes) == 1
    if base is None:
        assert trust is None
    else:
        assert trust.score == base.score
        assert trust.factors == base.factors
        assert trust.rating == base.rating
        assert not base.warnings


@pytest.mark.parametrize("kind", ["gust", "translation"])
def test_check_keeps_histories_bit_identical(monkeypatch, kind):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        checked = _run(kind)
        # Disable only the diagnostic recorder, not any aerodynamic calculation.
        monkeypatch.setattr(_TimeDomainStepper, "_record_local_mach", lambda *args: None)
        unchecked = _run(kind)
    for name in ("time", "CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl",
                 "x", "y", "z", "roll", "pitch", "yaw", "x_dot", "y_dot", "z_dot",
                 "roll_dot", "pitch_dot", "yaw_dot", "gust_velocity",
                 "gamma_bound", "gamma_wake", "wake_corners"):
        assert np.array_equal(getattr(checked, name), getattr(unchecked, name)), name
    assert checked.peak_local_mach > unchecked.peak_local_mach


@pytest.mark.parametrize("kind", ["alpha", "gust"])
def test_indicial_reports_the_unnormalised_onset_peak(kind):
    wing, condition, settings = _inputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vt.indicial_response(wing, condition, settings, kind=kind,
                                      amplitude=0.8, s_end=1.0)
    assert len(_mach_warnings(caught)) == 1
    assert result.peak_local_mach == pytest.approx(0.25 * np.hypot(1.0, 0.8))
    assert result.trust.factors["compressibility"] > 0.0
    assert result.to_dict()["peak_local_mach"] == result.peak_local_mach


def test_indicial_float32_note_names_the_step_amplitude(monkeypatch):
    from ventorum.unsteady import response

    march = response._solve_time_rings

    def report_float32(*args, **kwargs):
        result = march(*args, **kwargs)
        result.precision = "float32"
        return result

    monkeypatch.setattr(response, "_solve_time_rings", report_float32)
    result = vt.indicial_response(*_inputs(), kind="alpha", amplitude=0.002, s_end=1.0)
    note = next(n for n in result.notes if "float32 round-off" in n)
    assert "0.002" in note and "default amplitude" not in note


def test_batch_warns_once_for_each_history():
    wing, condition, settings = _inputs()
    increment = 0.1 * isa_speed_of_sound(condition.rho)
    cases = [{"motion": {"x": lambda t: -increment * t}}, {}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = vt.time_response_batch(
            wing, condition, settings, cases=cases, n_steps=2, n_jobs=1,
        )
    assert len(_mach_warnings(caught)) == 1
    assert results[0].peak_local_mach == pytest.approx(0.35)
    assert results[1].peak_local_mach == pytest.approx(0.25)
    assert results[1].trust.score == results[1].base.totals.trust.score


def _run_free(kind="gust", peak=0.35):
    wing, condition, settings = _inputs()
    increment = (peak - 0.25) * isa_speed_of_sound(condition.rho)
    kwargs = {"dofs": ()}
    if kind == "gust":
        direction = freestream_direction(condition.alpha, condition.beta)

        def gust(points, t):
            return np.broadcast_to(increment * min(t / 0.002, 1.0) * direction, points.shape).copy()

        kwargs["gust"] = gust
    elif kind == "translation":
        kwargs["motion"] = {"x": lambda t: -increment * t}
    else:
        kwargs.update(dofs=("x",), initial_state={"x_dot": -increment})
    return vt.free_flight(
        wing, condition, settings, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
        gravity=0.0, n_steps=3, dt=0.001, store="strengths", **kwargs,
    )


@pytest.mark.parametrize("kind", ["gust", "translation", "free_translation"])
def test_free_flight_warns_once_and_exports_peak(kind):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run_free(kind)
    assert len(_mach_warnings(caught)) == 1
    assert _mach_warnings(caught)[0].category is RuntimeWarning
    expected = 0.35 if kind != "free_translation" else np.max(
        0.25 - result.x_dot / isa_speed_of_sound(result.rho)
    )
    assert result.peak_local_mach == pytest.approx(expected, rel=1e-9)
    assert result.peak_local_mach_time in result.time
    if kind == "gust":
        assert result.peak_local_mach_time == pytest.approx(0.002)
    stated = vt.FlightCondition(V_inf=expected * isa_speed_of_sound(result.rho), mach=expected)
    assert result.trust.factors["compressibility"] == pytest.approx(_compressibility_outcome(stated)[0])
    assert result.trust.score < result.base.totals.trust.score
    assert result.base.totals.trust.factors["compressibility"] == 0.0
    note = next(n for n in result.trust_notes if "local onset Mach" in n)
    assert f"{result.peak_local_mach:.6g}" in note
    assert f"t = {result.peak_local_mach_time:.6g} s" in note
    assert note in result.trust.warnings and note in result.notes
    packed = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert packed["peak_local_mach"] == result.peak_local_mach
    assert packed["peak_local_mach_time"] == result.peak_local_mach_time


def test_free_flight_below_limit_keeps_trust():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run_free(peak=0.28)
    assert not _mach_warnings(caught)
    assert result.peak_local_mach == pytest.approx(0.28)
    assert result.trust.score == result.base.totals.trust.score
    assert result.trust.rating == result.base.totals.trust.rating
    assert result.trust.factors == result.base.totals.trust.factors


@pytest.mark.parametrize("kind", ["gust", "translation", "free_translation"])
def test_free_flight_check_keeps_all_arrays_bit_identical(monkeypatch, kind):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        checked = _run_free(kind)
        monkeypatch.setattr(_TimeDomainStepper, "_record_local_mach", lambda *args: None)
        unchecked = _run_free(kind)
    for name, value in vars(checked).items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, getattr(unchecked, name)), name
    assert checked.peak_local_mach > unchecked.peak_local_mach


def test_free_flight_batch_caps_each_history_separately():
    wing, condition, settings = _inputs()
    increment = 0.1 * isa_speed_of_sound(condition.rho)
    cases = [{"dofs": (), "motion": {"x": lambda t: -increment * t}}, {"dofs": ()}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = vt.free_flight_batch(
            wing, condition, settings, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
            gravity=0.0, cases=cases, n_steps=2, dt=0.001, n_jobs=1,
        )
    assert len(_mach_warnings(caught)) == 1
    assert results[0].peak_local_mach == pytest.approx(0.35)
    assert results[0].trust.factors["compressibility"] > 0.0
    assert results[1].peak_local_mach == pytest.approx(0.25)
    assert results[1].trust.score == results[1].base.totals.trust.score


def test_free_flight_peak_excludes_discarded_coupling_trials(monkeypatch):
    advance = _TimeDomainStepper.advance
    discarded = []

    def with_discarded_trial(self, **kwargs):
        saved = self.save_state()
        trial = dict(kwargs, x_dot=-self._speed_of_sound)
        advance(self, **trial)
        discarded.append(self.local_mach[saved.step])
        self.restore_state(saved)
        return advance(self, **kwargs)

    monkeypatch.setattr(_TimeDomainStepper, "advance", with_discarded_trial)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run_free("free_translation", peak=0.28)
    assert discarded and min(discarded) > 1.0
    assert not _mach_warnings(caught)
    assert result.peak_local_mach == pytest.approx(0.28, rel=1e-9)


def test_free_flight_peak_excludes_ground_contact_step(monkeypatch):
    clearance = _TimeDomainStepper.min_ground_clearance
    discarded = []

    def reject_first_advanced_step(self, *args, **kwargs):
        height, point = clearance(self, *args, **kwargs)
        if self.step == 2:
            # Reject a completed load evaluation, as in the final ground check.
            self.local_mach[1] = 0.8
            discarded.append(self.local_mach[1])
            return -1e-3, point
        return height, point

    monkeypatch.setattr(_TimeDomainStepper, "min_ground_clearance", reject_first_advanced_step)
    wing, condition, settings = _inputs()
    condition.h = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vt.free_flight(
            wing, condition, settings, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
            dofs=("z",), n_steps=3, dt=0.001,
        )
    assert discarded == [0.8]
    assert result.ground_contact and result.ground_contact_step == 1
    assert result.n_steps == 0
    assert result.peak_local_mach == pytest.approx(0.25)
    assert result.peak_local_mach_time == 0.0
    assert not _mach_warnings(caught)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["gust", "translation", "free_translation"])
def test_gpu_free_flight_local_mach_matches_cpu(precision, kind):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    from ventorum import gpu

    old_device, old_precision = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_device("cpu")
        with pytest.warns(RuntimeWarning, match="local onset Mach"):
            cpu = _run_free(kind)
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        with pytest.warns(RuntimeWarning, match="local onset Mach"):
            result = _run_free(kind)
        assert result.device == "gpu"
        assert result.precision == precision
        assert result.peak_local_mach == pytest.approx(cpu.peak_local_mach, rel=1e-5)
        assert result.trust.factors["compressibility"] == pytest.approx(
            cpu.trust.factors["compressibility"], rel=1e-5,
        )
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["gust", "translation"])
def test_gpu_local_mach_matches_cpu(precision, kind):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    from ventorum import gpu

    old_device, old_precision = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_device("cpu")
        with pytest.warns(RuntimeWarning, match="local onset Mach"):
            cpu = _run(kind)
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        with pytest.warns(RuntimeWarning, match="local onset Mach"):
            result = _run(kind)
        assert result.device == "gpu"
        assert result.precision == precision
        assert result.peak_local_mach == pytest.approx(cpu.peak_local_mach, rel=1e-5)
        assert result.trust.factors["compressibility"] == pytest.approx(
            cpu.trust.factors["compressibility"], rel=1e-5,
        )
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
