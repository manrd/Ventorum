"""Compare a wing and tail with and without an elliptic fuselage in free air."""

import numpy as np

import ventorum as vt
from ventorum.bodies import SlenderBody


def main():
    """Show the two body moments and the change in tail lift at positive incidence."""
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
    tail = vt.LiftingSurface(
        name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, 0.7]),
        sections=[vt.WingSection(y_frac=eta, chord=0.7) for eta in (0.0, 1.0)],
    )
    body = SlenderBody(
        name="Fuselage", x=[-2.5, 0.0, 3.0, 5.8],
        width=[0.0, 0.8, 0.8, 0.0], height=[0.0, 1.0, 1.0, 0.0],
    )
    aircraft = vt.Aircraft(surfaces=[wing, tail], ref_point=[0.5, 0.0, 0.0])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=24)
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(4.0), beta=np.radians(2.0))
    clean = vt.analyze(aircraft, condition, settings)
    aircraft.bodies.append(body)
    result = vt.analyze(aircraft, condition, settings)

    print("Configuration       CL         CY         Cm         Cn        CDi")
    for label, case in (("Wing and tail", clean), ("With fuselage", result)):
        t = case.totals
        print(f"{label:14} {t.CL:9.5f}  {t.CY:9.5f}  {t.Cm:9.5f}  {t.Cn:9.5f}  {t.CDi:9.5f}")
    alone, field = (result.details[key][0] for key in ("body_loads", "body_induced_loads"))
    print(f"Fuselage alone gives Cm = {alone.Cm:.5f} and Cn = {alone.Cn:.5f}.")
    print(f"The field of the wing and tail gives the fuselage Cm = {field.Cm:.5f} and CL = {field.CL:.5f}.")
    delta = result.spanwise[1].local_lift - clean.spanwise[1].local_lift
    print(f"Change in local lift at the right tail tip strip = {delta[-1]:+.4f} N/m.")
    print("Notes:")
    for note in result.details["notes"]:
        print(note)


if __name__ == "__main__":
    main()
