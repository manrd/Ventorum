"""Regression checks for error-bar refusals and valid-case bit identity."""

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.vortex import set_kernel_backend
from ventorum.core.error_bars import COEFFICIENT_NAMES, coefficient_error_bar
from ventorum.core.input_uncertainty import _check_covariance, _propagate
from ventorum.sensitivity.kernels import get_forced_backend, set_vjp_backend


@pytest.fixture(autouse=True)
def fixed_precision_and_backends():
    """Use deterministic float64 CPU kernels and restore the previous settings."""
    precision = gpu._precision
    # Save the raw setting ("auto" when not forced): get_kernel_backend() gives the
    # resolved backend, and restoring that would force it for every later test.
    kernel = vortex._kernel_backend
    vjp = get_forced_backend()
    gpu.set_precision("float64")
    set_kernel_backend("numpy")
    set_vjp_backend("numpy")
    yield
    set_vjp_backend(vjp)
    set_kernel_backend(kernel)
    gpu.set_precision(precision)


def _case(solver="vlm"):
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ])
    return (vt.Aircraft(surfaces=[wing]),
            vt.FlightCondition(V_inf=30.0, alpha=0.2),
            vt.SolverSettings(solver_type=solver, n_panels=16, n_chord=2,
                              tolerance=1e-12))


def test_invalid_angle_correlations_with_independent_speed_are_refused():
    """An independent speed variance cannot hide an invalid angle block."""
    ac, cond, settings = _case()
    with pytest.raises(ValueError, match="not positive semi-definite"):
        vt.input_error_bars(ac, cond, settings, uncertainties={
            "alpha": 2e-11, "beta": 5e-9, "phi": 3e-8, "V_inf": 1.0,
        }, correlations={
            ("alpha", "beta"): 1.0, ("alpha", "phi"): -1.0,
            ("beta", "phi"): 1.0,
        })


def test_negative_propagated_variance_beyond_roundoff_is_refused():
    """The eigenvalue tolerance cannot authorize a negative output variance."""
    order = ["alpha", "beta", "phi"]
    sigmas = dict.fromkeys(order, 1e-10)
    corr = {(order[i], order[j]): -0.5 - 1e-13
            for i in range(3) for j in range(i + 1, 3)}
    _check_covariance(sigmas, corr)
    jacobian = {name: dict.fromkeys(order, 1.0) for name in COEFFICIENT_NAMES}
    with pytest.raises(ValueError, match="negative.*variance|variance.*negative"):
        _propagate(jacobian, order, sigmas, corr)


@pytest.mark.parametrize("part", ["flight condition", "geometry"])
def test_different_cases_are_refused(part):
    """Combination identifies the case component that differs."""
    ac, cond, settings = _case()
    numerical = vt.numerical_error_bars(ac, cond, settings)
    if part == "flight condition":
        cond.alpha = 0.01
    else:
        ac.surfaces[0].semi_span = 5.0
    inputs = vt.input_error_bars(ac, cond, settings, uncertainties={"alpha": 0.001})
    with pytest.raises(ValueError, match=part):
        vt.combine_error_bars(numerical, inputs)


@pytest.mark.parametrize("layer", ["input", "numerical"])
def test_unconverged_nonlinear_layers_are_refused(layer):
    """Neither propagation nor GCI can use an unconverged nonlinear state."""
    ac, cond, settings = _case("nonlinear")
    settings.max_iterations = 1
    with pytest.warns(RuntimeWarning, match="did not converge"):
        with pytest.raises(ValueError, match="did not converge|unconverged"):
            if layer == "input":
                vt.input_error_bars(ac, cond, settings, uncertainties={"alpha": 0.001})
            else:
                vt.numerical_error_bars(ac, cond, settings)


@pytest.mark.parametrize("failed_level", [11, 8])
def test_one_unconverged_coarser_level_is_refused(monkeypatch, failed_level):
    """A converged fine level does not authorize a failed coarser level."""
    ac, cond, settings = _case("nonlinear")
    original = vt.analyze

    def fail_one_level(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs["settings"].n_panels == failed_level:
            result.converged = False
        return result

    monkeypatch.setattr(vt, "analyze", fail_one_level)
    with pytest.raises(ValueError, match="did not converge|unconverged"):
        vt.numerical_error_bars(ac, cond, settings)


@pytest.mark.parametrize("sign", [-1, 1])
def test_unconverged_fallback_perturbation_is_refused(monkeypatch, sign):
    """The fallback must check both perturbed production results."""
    ac, cond, settings = _case("fourier")
    original = vt.analyze

    def fail_perturbation(*args, **kwargs):
        result = original(*args, **kwargs)
        if sign * (kwargs["condition"].alpha - cond.alpha) > 0:
            result.converged = False
        return result

    monkeypatch.setattr(vt, "analyze", fail_perturbation)
    with pytest.raises(ValueError, match="did not converge|unconverged"):
        vt.input_error_bars(ac, cond, settings, uncertainties={"alpha": 0.001})


@pytest.mark.parametrize("solver,correlation", [
    ("vlm", None), ("vlm", 0.5), ("nonlinear", None),
])
def test_valid_input_bars_keep_original_bits(solver, correlation):
    """Valid bars retain the original covariance arithmetic, bounds and shares."""
    ac, cond, settings = _case(solver)
    cond.beta = 0.03
    sigmas = {"alpha": 0.001, "beta": 0.002}
    corr = None if correlation is None else {("alpha", "beta"): correlation}
    result = vt.input_error_bars(ac, cond, settings, uncertainties=sigmas, correlations=corr)
    assert result.results[0].converged
    gradients = vt.gradients(ac, cond, settings, outputs=COEFFICIENT_NAMES,
                             wrt=tuple(sigmas))
    sigma = np.array(list(sigmas.values()))
    cov = np.diag(sigma ** 2)
    if correlation is not None:
        cov[0, 1] += correlation * sigma[0] * sigma[1]
        cov[1, 0] += correlation * sigma[0] * sigma[1]
    for name, bar in result.bars.items():
        grad = np.array([float(gradients.jacobian[name][key]) for key in sigmas])
        var = max(float(grad @ cov @ grad), 0.0)
        half = 2.0 * math.sqrt(var)
        value = float(gradients.values[name])
        assert bar.value.hex() == value.hex()
        assert bar.half_width.hex() == half.hex()
        assert bar.interval_low.hex() == (value - half).hex()
        assert bar.interval_high.hex() == (value + half).hex()
        shares = grad * (cov @ grad) / var if var > 0 else np.zeros(len(sigmas))
        assert [v.hex() for v in bar.input_shares.values()] == [float(v).hex() for v in shares]
        assert set(bar.gradient_methods.values()) == {"adjoint"}


def test_same_case_combination_keeps_original_bits():
    """The numerical and combined bars retain their original arithmetic."""
    ac, cond, settings = _case()
    numerical = vt.numerical_error_bars(ac, cond, settings)
    inputs = vt.input_error_bars(ac.clone(), cond.clone(), settings.clone(),
                                 uncertainties={"alpha": 0.001})
    combined = vt.combine_error_bars(numerical, inputs)
    for name, bar in combined.bars.items():
        num = numerical.bars[name]
        layer = num.layers["numerical"]
        assert num.to_dict() == coefficient_error_bar(name, layer.values, layer.levels).to_dict()
        assert bar.value.hex() == num.value.hex()
        if num.half_width is None:
            assert bar.half_width is None
            assert bar.interval_low is None and bar.interval_high is None
        else:
            half = math.sqrt(num.half_width * num.half_width
                             + inputs.bars[name].half_width * inputs.bars[name].half_width)
            assert bar.half_width.hex() == half.hex()
            assert bar.interval_low.hex() == (num.value - half).hex()
            assert bar.interval_high.hex() == (num.value + half).hex()


def test_layers_on_different_meshes_still_combine():
    """The input layer may use another mesh than the fine level of the numerical layer."""
    ac, cond, settings = _case()
    numerical = vt.numerical_error_bars(ac, cond, settings)
    coarse = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=2, tolerance=1e-12)
    inputs = vt.input_error_bars(ac, cond, coarse, uncertainties={"alpha": 0.001})
    combined = vt.combine_error_bars(numerical, inputs)
    assert combined.bars["CL"].status == "numerical_and_input"
