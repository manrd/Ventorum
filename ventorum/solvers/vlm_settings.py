"""Options for the multi-row vortex lattice."""

from dataclasses import dataclass

from ventorum.core.datatypes import SolverSettings


@dataclass(slots=True)
class VLMSettings(SolverSettings):
    """Select the section lift slope model.

    Parameters
    ----------
    fixed_control_points : bool
        Use a linear incidence correction with three-quarter panel control
        points in multi-row VLM. False keeps the control point shift.
        The one-row lattice and the lifting lines keep their own rules.
    """

    fixed_control_points: bool = False

    def __post_init__(self):
        if not isinstance(self.fixed_control_points, bool):
            raise ValueError("fixed_control_points must be a boolean.")
