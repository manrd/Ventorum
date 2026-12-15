# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The theory text of the 3D panel Trefftz rule states the rule as a method choice with a measured order."""

from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs" / "theory"


def test_relaxed_wake_ring_sources_and_exit_limits():
    """Identify the ring equations and the limit on the exit drag estimate."""
    from ventorum.panel3d import relaxation

    text = (DOCS / "panel3d.md").read_text(encoding="utf-8").split("### Experimental relaxed wake")[1]
    text = " ".join(text.split("### Morino Kutta Condition")[0].split())
    for source in (text, relaxation.__doc__):
        assert "Katz" in source and "Plotkin" in source
        assert "10.4.3" in source and "10.4.6" in source
    assert "experimental sensitivity tool" in text
    assert "too sensitive for design ranking" in text


def test_panel3d_trefftz_text_does_not_claim_second_order():
    text = (DOCS / "panel3d.md").read_text(encoding="utf-8")
    assert "from second order to first order" not in text
    assert "does not claim second-order spanwise convergence" in text
    assert "panel centroids" in text and "method choice" in text
    assert "observed order" in text


def test_ventorum_3dp_trefftz_text_points_to_the_measured_order():
    text = (DOCS / "ventorum_3dp.md").read_text(encoding="utf-8")
    assert "using the spacing parameter of Multhopp 1950 and Lan 1974" not in text
    assert "measured spanwise order between 1 and 2" in text


def test_node_core_uses_the_spatial_segment():
    """The core uses the length before projection on the Trefftz plane."""
    for page in ("panel3d.md", "ventorum_3dp.md"):
        assert "3D length of the trailing-edge segment" in (DOCS / page).read_text(encoding="utf-8")


def test_panel_cache_accuracy():
    """The cache description distinguishes the direct and iterative ground solves."""
    text = (DOCS.parent / "design" / "performance_architecture.md").read_text(encoding="utf-8")
    rule = next(line for line in text.splitlines() if "test_panel3d_cache.py" in line)
    assert "direct" in rule.lower() and "same bits" in rule
    assert "GMRES" in rule and "round-off" in rule


def test_far_field_yaw_damping_values():
    """Check the far-field values from the yaw-rate test on the three square meshes."""
    text = (DOCS / "ventorum_3dp.md").read_text(encoding="utf-8")
    assert ":::{include} ../_measured.inc" in text
    assert ":start-after: <!-- yaw-damping:start -->" in text
    text = (DOCS.parent / "_measured.inc").read_text(encoding="utf-8")
    text = text.split("<!-- yaw-damping:start -->")[1].split("<!-- yaw-damping:end -->")[0]
    for count, value in ((16, -0.001962), (24, -0.001934), (32, -0.001924)):
        assert f"{value:.6f} on {count} x {count}" in text
    comment = (Path(__file__).parent / "test_panel3d_rotation_pressure.py").read_text(encoding="utf-8")
    assert "Cn_trefftz) -0.001962" in comment
    assert "(+15.2 %)" in comment and "(+20.4 %)" in comment
