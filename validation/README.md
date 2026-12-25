# Verification and validation

* **Verification** shows that the solvers solve their equations correctly.
  `run_verification.py` compares them with closed-form results and with
  independent solutions of the same theories (Lanchester–Prandtl, Glauert, Kinner,
  Helmbold), and measures the limits of each method (sweep, taper, mesh,
  ground effect). It computes every number in the report; nothing is
  hard-coded.

  ```bash
  python validation/run_verification.py            # writes docs/verification_report.md
  python validation/run_verification.py out.md     # writes another file
  ```

  The script writes the report in all cases. It exits with code 1 when a
  table row of the report shows "FAIL". `compare_reports.py` compares a new
  report with the committed one: text must match, numbers may differ by
  round-off, and a residual below 1e-12 may grow to max(1e-15, 100 times
  the committed value) only.

  `tests/test_analytical_verification.py` checks the same items with fixed
  tolerances.

* **Validation** compares the models with experiments. It needs measured data
  with full provenance. The `experimental/` folder holds those datasets; it is
  empty at this time. See `experimental/README.md` for the format and the
  candidate sources. `run_validation.py` runs the Markdown reference cases
  (`reference_template.md`): coefficients against alpha or CL, static
  derivatives such as Cl_beta, and slopes against CL. A result can hold the
  loads of all lifting surfaces or of all slender bodies of a configuration,
  and a case can have bodies without a surface. `--solver` selects the solver:
  a lattice solver (`vlm` is the default), `fourier` or `panel3d`. `--panels N`
  sets the panels per semi-span (default 40). The report lists the trust notes
  of each case once.

* **Body load in the field of a wing**: `python validation/body_field.py`
  compares the pitching moment that a wing causes on a slender body in the
  vortex lattice with a panel model of the closed wing-body junction. The
  panel values and the geometry of the layouts are in
  `body_field_panel.json`. For a wing or a tail above the body, the script
  runs the 3D panel solver. `--cases` prints one row per layout. `--db FOLDER`
  also compares the aerodynamic centre of measured wing-body cases in the
  format of `reference_template.md`; the repository has no such case.

* **Bodies with an open end or a front face**: `python validation/open_end.py`
  compares the isolated loads of round bodies with an open end, a separation
  station or a flat front face with a boundary solution of the potential
  flow. The solution has sources on the skin and no slender-body assumption.
  A long cylinder behind the end is the model of the dead water.

* **Speed history**: `python validation/perf_history.py --history PATH`
  appends one timing record per run to a history file outside the
  repository, `--report PATH` prints the trend table, and
  `--compare TREE_A TREE_B` times two source trees side by side,
  alternating (see `docs/design/performance_architecture.md`).

* **Section relation of the lifting lines**:
  `python -m validation.nonlinear_line_speed` compares the two lifting lines with
  exact and independent results, and prints the measured value and the limit of
  each check. The checks of both solvers are the circulation of very long wings
  with sweep, sideslip, dihedral, twist and camber, the lift increment near the
  ground against the vortex lattice, the roll due to yaw of swept wings, and the
  change from the former relations. One check compares the lift of the two solvers
  at a small angle. Another check compares the stall warning, the section angle, the
  profile drag and the lift of the linear solver and of its viscous coupling with
  the nonlinear solver, in sideslip and near the ground. The check of section polars of
  a ground height is for both solvers. The checks of the nonlinear solver are the linear
  system of a thin section, the derivatives and the convergence after the maximum lift.
  Arguments select checks.
  The exit code is 1 when a value is outside its limit.

* **Low-memory nonlinear lifting line**:
  `python validation/bench_nonlinear_low_memory.py` solves an attached case
  and a post-stall case with the default option and with
  `SolverSettings.nonlinear_low_memory=True`, and prints the Newton
  iterations, the kernel passes of the blockwise solve and the wall time of
  each path. `--no-timing` counts the passes only; `--memory` adds the
  tracemalloc host peak of each path.

* **Backward error of the V1 state**:
  `python validation/v1_backward_error.py` measures the two values of the
  backward-error check of the V1 gradients, on correct reference copies
  and on copies with a defect made on purpose (see `docs/theory/gradients.md`).
  `--write` writes the table and the text on the two limits of that page to
  `docs/_v1_backward_error.inc`. It needs an NVIDIA GPU, because the table
  has float32 values. The script stops with an error when a limit of the
  code does not separate the correct states from the defects. `--groups`
  and `--configs` select a part of the cases.

* **Limits of the backward-error checks of the gradients**:
  `python -m validation.gradient_check_scale` measures the backward-error
  checks of the inviscid and of the V1 gradients (see
  `docs/theory/gradients.md`): on correct states (random wings, wings very
  near the ground, close surfaces, a wing at zero lift beside a small fin,
  lifting lines, the worst case of a high sweep), and on reference copies
  with a defect made on purpose. For each defect the script finds the
  largest change that passes, and the error of its gradient. `--write` writes
  the tables and the text on the limits of that page to
  `docs/_gradient_check_scale.inc`. It needs an NVIDIA GPU. The script stops
  with an error when a correct state is above a limit of the code, or when
  the gradient of a copy that passes has an error above `LARGEST_ERROR` of
  the script. This holds for the float32 limit, for its note and for the
  float64 limit, on the states of the script only. `--checks`, `--configs`
  and `--wings` select a part of the cases. `--json` keeps the measured
  values, and `--records` makes the tables from them again.

* **Wing on a body in the 3D panel solver**:
  `python validation/panel3d_wing_body.py --analysis` measures the
  acceptance table of the wing-body mesh through `ventorum.analyze`, on two
  bodies and at the default panel counts (see `docs/theory/panel3d.md`).
  `--write` also writes the tables of that page to
  `docs/_panel3d_wing_body.inc`. Without an option the script solves the
  mesh directly, also with a body that an analysis refuses. The exit code
  is 1 when a check of the table fails.
  `python validation/panel3d_wing_body_ground.py` measures the same mesh
  above a level ground plane at three clearances. `--data FILE` keeps the
  finished cases, and `--write` writes the tables of the theory page to
  `docs/_panel3d_wing_body_ground.inc`.

* **GPU gate**: `python validation/gpu_gate.py <log.md>` runs all GPU
  tests and all examples on an NVIDIA GPU and writes a short Markdown
  log for the phase-gate record (see `docs/contributing/index.md`). The
  pytest step has a timeout of 3600 s (`--pytest-timeout SECONDS`). A
  skipped GPU test is not a pass: the log lists the skip reasons, ends with
  "GPU gate: INCOMPLETE" and the exit code is 3.

* **GPU memory peaks**: `python validation/gpu_memory_peaks.py` measures the
  device memory of the GPU lattice solves on an NVIDIA GPU. It writes
  `ventorum/utils/gpu_peak_records.py`, which the device memory check reads,
  and the tables of `docs/user/performance_limits.md`. Run it again after a
  change of the device arrays of these solves; `--solvers vlm` measures only
  one solver and keeps the rows of the others. The run stops when the section
  polar tables or the load points on the GPU do not have the size that the
  code counts. The run
  also measures the device memory of a first solve that the PyTorch allocator
  does not count. The guide gives this value, and the check does not use it.
  `--check` measures and compares, and changes no file. The PyTorch rows use
  the smallest chunk of their pair sums, so they take most of the time.

The references are in `ventorum/reference/analytic.py` (with citations) and
the loader with the provenance check is in
`ventorum/reference/experimental.py`.
