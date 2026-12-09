# Examples

The `examples/` directory has these scripts:

| Script | Content |
| --- | --- |
| `01_elliptic_wing.py` | Elliptic wing; the solvers against the theoretical e = 1 |
| `02_tapered_wing.py` | Taper and twist |
| `03_swept_wing.py` | Sweep and dihedral |
| `04_nonlinear_stall.py` | Nonlinear section tables and the start of stall |
| `05_wing_tail.py` | Wing and tail; downwash on the tail |
| `06_alpha_sweep.py` | Angle-of-attack sweep and drag polar |
| `07_xfoil_integration.py` | XFOIL polars in the nonlinear solver (skipped if XFOIL is not installed) |
| `08_multi_instance_parallel.py` | Several independent cases in parallel |
| `09_aerosonde_uav.py` | Aerosonde UAV model with plots |
| `10_ai_agent_tool_integration.py` | AI agent tool calls, MCP schemas, stability derivatives and trust score |
| `11_trim.py` | Trim of a wing, tail and fin with aileron, elevator and rudder: longitudinal trim to a target CL with Cm = 0, and lateral trim with sideslip with zero roll, pitch and yaw moments |
| `12_openmdao_twist.py` | Twist optimisation in OpenMDAO with adjoint gradients: minimum CD at a fixed CL (needs the extra `mdo`; without OpenMDAO it prints a message and stops) |
| `13_dynamic_derivatives.py` | Frequency-dependent longitudinal dynamic derivatives in free air and ground effect (AR 6 rectangular wing) |
| `14_time_response.py` | Time-domain unsteady response: pitch oscillation with a moving flap, 1-cosine vertical gust, and logarithmic head-wind shear in ground effect (saves plots to `examples/output/`) |
| `15_free_flight.py` | Free-body flight with the time-domain solver: a sine elevator doublet with and without a pitch damper, and a descent towards the ground, with z and pitch free and the mean state trimmed by the steady imbalance (saves plots to `examples/output/`) |
| `airfoil_ground_effect.py` | 2D inviscid NACA 4412 in ground effect: Cl against h/c and Cp pictures, saved as PNG files |
| `airfoil_naca_flap.py` | 2D inviscid NACA 2412 with a plain flap: geometry and Cp pictures against the clean section, saved as PNG files |

Examples 08, 09, 14 and 15 write output to `examples/output/`, which git
ignores. The two airfoil examples save PNG files. The other examples print
their results. Run plot examples with a non-interactive matplotlib backend
when no display is available.
