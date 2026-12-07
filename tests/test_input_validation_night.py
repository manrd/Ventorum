"""Refuse malformed geometry, flight conditions and solver settings."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent.schemas import build_aircraft_from_spec, parse_surface
from ventorum.core.datatypes import aircraft_from_json, aircraft_to_json
from ventorum.core.errors import InputError
from ventorum.solvers.factory import make_solver
from ventorum.utils import validation as V


@pytest.mark.parametrize("field", ["is_symmetric", "mirror_y", "symmetric"])
@pytest.mark.parametrize("bad", ["False", 0, None])
def test_geometry_flags_require_booleans(field, bad):
    wing = vt.LiftingSurface(is_symmetric=False)
    if field == "symmetric":
        wing.controls = [vt.ControlSurface(symmetric=bad)]
    else:
        setattr(wing, field, bad)
    with pytest.raises(InputError, match=field):
        V.validate_surface(wing)


@pytest.mark.parametrize("field", ["is_symmetric", "mirror_y", "symmetric"])
def test_decoded_geometry_flags_are_checked(field):
    wing = vt.LiftingSurface(is_symmetric=False)
    wing.controls = [vt.ControlSurface()]
    data = json.loads(aircraft_to_json(vt.Aircraft(surfaces=[wing])))
    target = data["surfaces"][0]
    if field == "symmetric":
        target = target["controls"][0]
    target[field] = "False"
    with pytest.raises(InputError, match=field):
        build_aircraft_from_spec(aircraft=aircraft_from_json(json.dumps(data)))


@pytest.mark.parametrize("position", [1.0, [1.0], [], [1.0, 2.0], [0.0] * 4])
def test_surface_position_requires_three_numbers(position):
    with pytest.raises(InputError, match="position"):
        V.validate_surface(vt.LiftingSurface(position=position))


@pytest.mark.parametrize("mach", [-0.1, np.nan, np.inf, -np.inf, "0.1", False])
def test_mutated_mach_is_checked(mach):
    condition = vt.FlightCondition()
    condition.mach = mach
    with pytest.raises(InputError, match="mach"):
        V.check_flight_condition_values(condition)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear", "fourier", "panel3d"])
def test_direct_solver_checks_mutated_mach(solver):
    condition = vt.FlightCondition()
    condition.mach = -0.1
    settings = vt.SolverSettings(solver_type=solver, n_panels=4, n_chord=2)
    with pytest.raises(InputError, match="mach"):
        make_solver(solver).solve(vt.LiftingSurface(), condition, settings)


@pytest.mark.parametrize("bad", [True, np.bool_(True)])
@pytest.mark.parametrize("field", ["V_inf", "alpha", "beta", "phi", "rho", "h", "p", "q", "r"])
def test_condition_numbers_refuse_booleans(field, bad):
    with pytest.raises(InputError, match=field):
        V.check_flight_condition_values(vt.FlightCondition(**{field: bad}))


@pytest.mark.parametrize("bad", [True, np.bool_(True)])
@pytest.mark.parametrize("field", ["semi_span", "incidence", "sweep_le", "dihedral"])
def test_surface_numbers_refuse_booleans(field, bad):
    with pytest.raises(InputError, match=field):
        V.validate_surface(vt.LiftingSurface(**{field: bad}))


@pytest.mark.parametrize("field", ["y_frac", "chord", "twist", "x_le", "z_le"])
def test_section_numbers_refuse_booleans(field):
    wing = vt.LiftingSurface()
    setattr(wing.sections[0], field, False if field == "y_frac" else True)
    if field == "z_le":
        wing.sections[1].z_le = 0.0
    with pytest.raises(InputError, match=field):
        V.validate_surface(wing)


@pytest.mark.parametrize("field", ["eta_start", "eta_end", "hinge_x_c", "deflection"])
def test_control_numbers_refuse_booleans(field):
    control = vt.ControlSurface()
    setattr(control, field, True)
    with pytest.raises(InputError, match=field):
        V.validate_surface(vt.LiftingSurface(controls=[control]))


@pytest.mark.parametrize("field", ["S_ref", "b_ref", "c_ref", "ref_point", "position"])
def test_reference_numbers_refuse_booleans(field):
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface()])
    if field == "position":
        aircraft.surfaces[0].position = [True, 0.0, 0.0]
    else:
        setattr(aircraft, field, [True, 0.0, 0.0] if field == "ref_point" else True)
    with pytest.raises(InputError, match=field):
        V.validate_aircraft(aircraft)


@pytest.mark.parametrize("field", ["a0", "alpha_L0", "Cd0", "Cm0"])
def test_airfoil_numbers_refuse_booleans(field):
    with pytest.raises(InputError, match=field):
        V.validate_airfoil(vt.LinearAirfoil(**{field: True}), "section")


@pytest.mark.parametrize("field", ["tolerance", "panel_wake_length"])
def test_settings_numbers_refuse_booleans(field):
    with pytest.raises(InputError, match=field):
        V.validate_solver_settings(vt.SolverSettings(**{field: True}))


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True, np.bool_(True), None])
def test_max_iterations_requires_a_positive_integer(bad):
    with pytest.raises(InputError, match="max_iterations"):
        V.validate_solver_settings(vt.SolverSettings(max_iterations=bad))


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear", "fourier", "panel3d"])
@pytest.mark.parametrize("entry", ["solve", "solve_sweep"])
def test_direct_solver_validates_settings(solver, entry):
    settings = vt.SolverSettings(solver_type=solver, n_panels=4, n_chord=2, tolerance=-1.0)
    args = [vt.LiftingSurface(), vt.FlightCondition(), settings]
    if entry == "solve_sweep":
        args.append(np.array([0.05]))
    with pytest.raises(InputError, match="tolerance"):
        getattr(make_solver(solver), entry)(*args)


@pytest.mark.parametrize("entry", ["solve_lattice", "solve_batch"])
def test_built_lattice_validates_settings(entry):
    solver = make_solver("vlm")
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface()])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition()
    settings = vt.SolverSettings(n_panels=4, n_chord=2)
    lattice = solver.build(aircraft, settings, condition)
    settings.tolerance = -1.0
    conditions = [condition] if entry == "solve_batch" else condition
    with pytest.raises(InputError, match="tolerance"):
        getattr(solver, entry)(lattice, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)


@pytest.mark.parametrize("mach", [False, np.bool_(False), -0.1, np.nan, "0.1"])
def test_mach_constructor_raises_input_error(mach):
    with pytest.raises(InputError, match="mach"):
        vt.FlightCondition(mach=mach)


@pytest.mark.parametrize("field", ["alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data", "Re"])
def test_polar_numbers_refuse_booleans(field):
    airfoil = vt.TabulatedAirfoil(alpha=[-0.1, 0.1], Cl_data=[-0.5, 0.5], Cd_data=[0.01, 0.01])
    setattr(airfoil, field, True if field == "Re" else [False, 0.1])
    with pytest.raises(InputError, match=field):
        V.validate_airfoil(airfoil, "section")


@pytest.mark.parametrize("field", ["le", "te", "eta"])
def test_displacement_numbers_refuse_booleans(field):
    values = dict(le=[[0.0, 0.0, 0.0]] * 2, te=[[0.0, 0.0, 0.0]] * 2, eta=[0.0, 1.0])
    values[field] = [False, 1.0] if field == "eta" else [[False, 0.0, 0.0]] * 2
    with pytest.raises(InputError, match=field):
        displacements = vt.NodeDisplacements(**values)
        V.validate_surface(vt.LiftingSurface(node_displacements=displacements))


@pytest.mark.parametrize("field", ["position", "ref_point"])
@pytest.mark.parametrize("decoded", [False, True])
def test_agent_geometry_preserves_numeric_boolean_errors(field, decoded):
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface()])
    if decoded:
        data = json.loads(aircraft_to_json(aircraft))
        target = data["surfaces"][0] if field == "position" else data
        target[field] = [True, 0.0, 0.0]
    else:
        target = aircraft.surfaces[0] if field == "position" else aircraft
        setattr(target, field, [True, 0.0, 0.0])
    with pytest.raises(InputError, match=field):
        if decoded:
            aircraft = aircraft_from_json(json.dumps(data))
        build_aircraft_from_spec(aircraft=aircraft)


@pytest.mark.parametrize("field", ["alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"])
@pytest.mark.parametrize("decoded", [False, True])
def test_polar_boolean_errors_survive_copy_and_json(field, decoded):
    airfoil = vt.TabulatedAirfoil(alpha=[-0.1, 0.1], Cl_data=[-0.5, 0.5], Cd_data=[0.01, 0.01])
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface()])
    aircraft.surfaces[0].sections[0].airfoil = airfoil
    if decoded:
        data = json.loads(aircraft_to_json(aircraft))
        key = {"Cl_data": "Cl", "Cd_data": "Cd", "Cm_data": "Cm",
               "Cl_circulation_data": "Cl_circulation"}.get(field, field)
        data["surfaces"][0]["sections"][0]["airfoil"][key] = [False, 0.1]
    else:
        setattr(airfoil, field, [False, 0.1])
    with pytest.raises(InputError, match=field):
        if decoded:
            aircraft = aircraft_from_json(json.dumps(data))
        build_aircraft_from_spec(aircraft=aircraft)


@pytest.mark.parametrize("field", ["le", "te", "eta"])
def test_changed_displacement_booleans_survive_copy(field):
    displacements = vt.NodeDisplacements(le=np.zeros((2, 3)), te=np.zeros((2, 3)), eta=[0.0, 1.0])
    setattr(displacements, field, [False, 1.0] if field == "eta" else [[False, 0.0, 0.0]] * 2)
    with pytest.raises(InputError, match=field):
        build_aircraft_from_spec(wing=vt.LiftingSurface(node_displacements=displacements))


@pytest.mark.parametrize("boolean_type", [bool, np.bool_])
def test_valid_boolean_types_and_numeric_scalars_remain_accepted(boolean_type):
    wing = vt.LiftingSurface(is_symmetric=boolean_type(False), mirror_y=boolean_type(True))
    wing.controls = [vt.ControlSurface(symmetric=boolean_type(False))]
    wing.position = [np.float64(0.0), np.int64(0), 0.0]
    V.validate_surface(wing)
    settings = vt.SolverSettings(n_panels=np.int64(4), max_iterations=np.int64(1))
    V.validate_solver_settings(settings)
    assert settings.max_iterations == 1
    V.check_flight_condition_values(vt.FlightCondition(mach=np.float64(0.1)))


@pytest.mark.parametrize("field", ["symmetric", "mirror", "control_symmetric"])
def test_agent_json_booleans_keep_strict_checks(field):
    data = {"semi_span_m": 5.0, "chord_m": 1.0, "symmetric": False}
    if field == "control_symmetric":
        data["controls"] = [{"name": "flap", "symmetric": "False"}]
        match = "symmetric"
    else:
        data[field] = "False"
        match = field
    with pytest.raises(InputError, match=match):
        parse_surface(json.loads(json.dumps(data)))


@pytest.mark.parametrize("field", ["n_panels", "n_chord", "min_panels", "max_iterations"])
@pytest.mark.parametrize("bad", [True, np.bool_(True)])
def test_all_settings_counts_refuse_booleans(field, bad):
    with pytest.raises(InputError, match=field):
        V.validate_solver_settings(vt.SolverSettings(**{field: bad}))


@pytest.mark.parametrize("field", ["V_inf", "rho", "alpha", "mach"])
def test_panel_solver_checks_numeric_boolean_conditions(field):
    condition = vt.FlightCondition()
    setattr(condition, field, False if field == "mach" else True)
    with pytest.raises(InputError, match=field):
        make_solver("panel3d").solve(
            vt.LiftingSurface(), condition, vt.SolverSettings(n_panels=4, n_chord=2)
        )
