"""Check the tuning and GPU guidance against the settings and work estimates."""

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from ventorum import gpu
from ventorum.agent import tools
from ventorum.agent.schemas import AGENT_TOOL_DEFINITIONS
from ventorum.gpu import memory
from ventorum.hardware import profile, tuner
from ventorum.panel3d import kernels

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_TUNE = next(tool for tool in AGENT_TOOL_DEFINITIONS if tool["name"] == "ventorum_tune_machine")


def _page(name):
    return (_DOCS / f"{name}.md").read_text(encoding="utf-8")


def test_installation_explains_first_call_and_profile_reload():
    text = " ".join(_page("user/installation").lower().split())
    assert all(term in text for term in ("first call", "numba kernels", "tens of seconds"))
    assert "restart" in text and "process" in text and "re-tune" in text


def test_tuning_guidance_gives_no_fixed_duration_or_speed_ratio():
    for text in (_page("user/installation"), _page("user/parallel"), _page("agent/index"),
                 _TUNE["description"], tools.tune_machine.__doc__):
        text = " ".join(text.lower().split())
        assert "many minutes" in text and "more than ten" in text
        assert "agent server" in text and "shorter" in text
        assert "half a minute" not in text and "two minutes" not in text
    assert "under 60 s" not in tuner.__doc__ + tuner.tune_machine.__doc__
    assert "3 times faster" not in _TUNE["parameters"]["properties"]["quick"]["description"]
    assert "3 times faster" not in tools.tune_machine.__doc__


def test_float32_guidance_gives_the_test_tolerance_and_one_measured_statement(monkeypatch):
    """Ten texts give the tolerance of the GPU tests; the measured difference is in the text that a script writes."""
    from test_gpu_pipeline import TOL
    from validation import gpu_float32_difference as measurement

    assert measurement.TEST_TOLERANCE == TOL["float32"]
    limit = f"{TOL['float32']:.0e}".replace("e-0", "e-")
    monkeypatch.setattr(tuner, "tune_machine", lambda **kwargs: {"settings": {}, "tuning_seconds": 0.0})
    summary = tools.tune_machine(save=False)["executive_summary"]
    guide = _page("user/how_to_gpu")
    for text in (guide, _page("user/how_to_tune"), _page("user/parallel"),
                 _page("design/index"), _page("agent/index"), gpu.__doc__, tuner.__doc__,
                 _TUNE["description"], tools.tune_machine.__doc__, summary):
        text = " ".join(text.replace("``", "").split())
        assert "1e-7 to 1e-6" not in text
        assert f"within the parity tolerance of the GPU tests, {limit} relative" in text
    assert "<!-- float32-difference:start -->" in guide.split("## Select the precision")[1].split("\n## ")[0]
    for page in ("user/how_to_tune", "user/parallel", "design/index", "agent/index"):
        assert "how_to_gpu.md#select-the-precision" in _page(page)
    # The statement names its cases.
    block = _page_block("float32-difference")
    for words in ("vortex lattice", "nonlinear lifting line", "panels", "strips", "deg", "free air", "ground effect",
                  "CL, CDi and Cm", "validation/gpu_float32_difference.py"):
        assert words in block, words


def _page_block(section):
    """Return the text of one section that ``validation/document_numbers.py`` writes."""
    text = (_DOCS / "_measured.inc").read_text(encoding="utf-8")
    return text.split(f"<!-- {section}:start -->")[1].split(f"<!-- {section}:end -->")[0]


def test_design_describes_the_current_panel_profile():
    text = _page("design/index")
    assert f"SCHEMA_VERSION = {profile.SCHEMA_VERSION}" in text
    for key in ("settings.gpu.panel3d.<precision>", "crossover_panels", "cpu_lu", "measurements.panel3d"):
        assert key in text


def test_agent_guide_includes_all_harmonic_work_terms():
    text = _page("agent/index").split("## Work budget")[1].split("## ")[0]
    for term in (
        f"({tools._HARMONIC_LOADED_PAIRS:g} + {tools._HARMONIC_CONTROL_PAIRS:g} * n_c) * N * n_wake",
        f"({tools._HARMONIC_BOUND_PAIRS:g} + {tools._HARMONIC_BOUND_CONTROL_PAIRS:g} * n_c) * N^2",
        f"{tools._HARMONIC_GROUND_CHORD_PAIRS:g} * (1 + n_c) * N^2 * n_chord",
        f"{tools._HARMONIC_GROUND_FACTOR:g} in ground effect",
        f"(n_k + 2) * N^2 + 2 * N^3 / {3 * tools._RING_PAIR_FLOPS:g}",
        "max(1, round(wake_chords * c_ref / dx_w))",
    ):
        assert term in text


def test_panel_plane_band_uses_input_precision():
    band = kernels._PLANE_TOL_FACTOR * np.finfo(np.float32).eps
    text = _page("user/performance_limits").split("## PL-7:")[1].split("## ")[0]
    assert f"{band:.1e}".replace("e-0", "e-") in text
    assert "centroid" in text and "diameter" in text


def test_tenuon_dense_solve_documentation_matches_the_code():
    """The GPU documents state that Tenuon DenseLU runs the Newton step and large float32 direct solves.

    It does so only after a manual selection: a tuned Tenuon choice keeps the LU of PyTorch.
    """
    guide = " ".join(_page("user/how_to_gpu").split())
    tenuon_text = guide.split("What Tenuon runs:")[1].split(" Tenuon also covers")[0]
    assert "Newton step solves" in tenuon_text and "large float32 direct solves" in tenuon_text
    assert "Tenuon `DenseLU`" in tenuon_text
    assert "batched preconditioner" in tenuon_text and "stay on PyTorch" in tenuon_text
    limits = " ".join(_page("user/performance_limits").split())
    pl12 = limits.split("## PL-12:")[1].split(" ## Other macOS limits")[0]
    assert "Newton step solves" in pl12 and "large float32 direct solves" in pl12
    assert "Tenuon DenseLU" in pl12
    arch = " ".join(_page("design/performance_architecture").split())
    assert '`"dense_solve"` names the solver of the dense systems' in arch
    assert "Tenuon `DenseLU`" in arch
    results = " ".join(_page("user/results").split())
    backends = " ".join(_page("user/how_to_backends").split())
    for text in (tenuon_text, pl12, arch, results, backends):
        assert "After a manual selection of Tenuon, the Newton step solves and the large float32 direct solves use" in text
        assert "a tuned Tenuon choice keeps the LU of PyTorch" in text
        assert "With Tenuon selected, the Newton step solves" not in text


def test_tenuon_mixed_dense_solve_documentation():
    """The GPU documents state the mixed-precision panel solve and its record keys; a script gives its agreement."""
    guide = " ".join(_page("user/how_to_gpu").split())
    panel = " ".join(_page("user/how_to_panel3d").split())
    measured = (_DOCS / "_measured.inc").read_text(encoding="utf-8")
    block = measured.split("<!-- tenuon-mixed-solve:start -->")[1].split("<!-- tenuon-mixed-solve:end -->")[0]
    assert all(term in block for term in ("CL", "CDi", "Cm", "free air", "ground effect", "relative"))
    for text in (guide, panel):
        assert "tenuon_mixed" in text and "refinement_steps" in text
        assert "256" in text and "mixed" in text
        assert "<!-- tenuon-mixed-solve:start -->" in text
        # No measured agreement is typed in the pages.
        assert "2.897e-14" not in text and "4.144e-12" not in text


def test_backend_guide_states_the_path_limit_of_the_record_files(tmp_path, monkeypatch):
    """The longest configuration folder on Windows follows from the name of the temporary file of a write."""
    names = []
    real = os.replace

    def replace(src, dst):
        names.append(Path(src).name)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    # The process and the thread have at most eight hexadecimal digits each on Windows.
    monkeypatch.setattr(os, "getpid", lambda: 0xFFFFFFFF)
    monkeypatch.setattr(threading, "get_ident", lambda: 0xFFFFFFFF)
    assert profile.save_profile({}, tmp_path / profile.PROFILE_FILENAME) is not None
    # A Windows path has at most 259 characters: the folder, a backslash and the longest file name.
    longest = 259 - 1 - max(len(names[0]), len(profile.PROFILE_FILENAME))
    assert f"a path of at most {longest} characters" in _page("user/how_to_backends")


def test_gpu_guide_states_the_tolerances_of_the_tenuon_parity_check():
    from ventorum.gpu.tenuon_parity import TOLERANCES

    text = " ".join(_page("user/how_to_gpu").split())
    names = {key: f"{value:.0e}".replace("e-0", "e-") for key, value in TOLERANCES.items()}
    assert (f"relative tolerance {names['float64']} in float64, {names['float32']} in float32 and "
            f"{names['float32_output']} for float32 output of a float64 kernel") in text


def test_environment_lists_gpu_kernel_backends():
    row = next(line for line in _page("user/environment").splitlines() if "`VENTORUM_GPU_KERNELS`" in line)
    assert all(f"`{value}`" in row for value in gpu.KERNEL_BACKENDS)


def test_gpu_cache_size_in_both_precisions():
    assert "twice that in float64" not in memory.__doc__
    assert "float32 and float64" in memory.__doc__


def test_pipeline_requirements_in_performance_limits():
    text = _page("user/performance_limits").split("## PL-9:")[1].split("## ")[0]
    assert "Warp is optional" in text and "ROCm" in text


def test_cpu_device_exceptions():
    for text in (_page("user/how_to_gpu"), gpu.__doc__):
        assert 'panel_backend="gpu"' in text and "solve_viscous_batch" in text and "VENTORUM_TORCH_DEVICE" in text


def test_explicit_gpu_backends_document_the_architecture_check_limit():
    """The GPU guide states that the architecture check does not cover explicit GPU backends."""
    text = " ".join(_page("user/how_to_gpu").lower().split())
    assert "architecture check" in text
    assert "explicit" in text and 'panel_backend="gpu"' in text
    assert "solve_viscous_batch" in text and "ventorum_torch_device" in text
    assert "no kernel image is available for execution on the device" in text


def test_post_stall_cpu_restart_precision():
    text = _page("user/how_to_gpu").split("The nonlinear lifting line on the GPU")[1].split("## ")[0]
    assert "float64" in text and "float32" in text and "starting" in text


@pytest.mark.parametrize("item", ["64-character", "sysctl", "Accelerate", "efficiency cores", "2.2.2", "~/.cache"])
def test_macos_limits_are_recorded(item):
    assert item in _page("user/performance_limits")
