# Performance architecture of the solve pipeline

This page explains how a single solve and a sweep (batch) of the lattice solvers (vortex lattice, linear and nonlinear lifting line) and of the Fourier solver avoid repeated work. It is for developers: each mechanism has rules that a change must keep. The measured times are not here (study results stay private); the tests check that the mechanisms give the same results.

## The pipeline of one solve

`LatticeSolver.solve` (`ventorum/solvers/lattice_base.py`):

1. Input checks (`validate_aircraft`).
2. **Surfaces fingerprint** (`lattice_cache.surfaces_fingerprint`), computed once per solve.
3. **Geometry information** (`lattice_cache.geometry_info`): main-surface index and automatic reference values, cached by the fingerprint. `Aircraft.compute_reference_values(auto=...)` applies them with the usual rule (a value that the user set is kept).
4. **Lattice** (`build`): taken from the lattice cache, or built.
5. **Circulation** (`solve_circulation`): the system and the dense solve.
6. **Loads** (`compute_loads`): near-field forces and moments, profile drag, section moments, Trefftz-plane induced drag.
7. Trust score and the result object.

The Fourier solver (`ventorum/solvers/fourier.py`) uses steps 1 to 3 and caches its whole system per geometry (see below).

## Caches

| Cache | Where | Key | Holds | Rules |
| --- | --- | --- | --- | --- |
| Lattice cache | `ventorum/geometry/lattice_cache.py` | builder helper functions (the objects), surfaces fingerprint, collocation, chordwise count and spacing, spanwise mesh settings | the last 8 built lattices | arrays are read-only; `get_or_build` returns a shallow copy with `kernel_cache = None` |
| Geometry information | same module | surfaces fingerprint | main-surface index, automatic reference values | depends only on the surfaces |
| `lattice.geom_cache` | field of `VortexLattice` | per item | airfoil groups, symmetry geometry of the force points, Trefftz-plane core data, left panels of the symmetric map, unknown maps, lifting-line strip data and airfoil groups per map, chord axes and span parts of the section relation, quarter-chord sweep, main-surface strip count, largest chord | lattice-only data; shared by the shallow copies of one cached lattice; the cached unknown maps and strip data are read-only |
| `lattice.kernel_cache` | field of `VortexLattice` | per item | the part of the influence matrices and velocity tensors from the bound vortices and the chordwise legs (they do not change with the wake direction) | set by vortex-lattice sweeps out of ground effect (`solve_sweep`, the parallel `alpha_sweep`) and by `rate_derivatives`, for the duration of the sweep (`vortex.kernel_cache_scope`); in ground effect only the real fixed part (not the images) is cached, on a shallow copy of the lattice that `core.solve_vlm_batch` and the loads batch make for one call and free at its end; None after the sweep, so the results that keep the lattice do not keep the cache; None in a single solve, in the agent polar batch and in a lifting-line batch, so that these always give the same bits |
| Fourier basis | `fourier._fourier_basis` | number of terms N | collocation and quadrature angles, sine tables | read-only |
| Fourier system | `fourier._fourier_system` | surfaces fingerprint, N, helper functions | section data, system matrix, quadrature data, spanwise station data, exact span integrals | read-only; the moment reference point is applied per call |
| Gauss nodes | `fourier._gauss_legendre` | order | nodes and weights | read-only |
| GPU data of the lattices | `lattice.geom_cache`, keys `gpu_lattice` and `gpu_lattice_mach` (`ventorum/gpu/engine.py`); limit in `ventorum/gpu/memory.py` | device, precision (and Mach transform) | `DeviceLattice`: the lattice arrays on the GPU, the unknown maps, the GPU kernel cache of the fixed legs and the load points | at most `gpu.get_cache_limit()` bytes in all cached lattices (default a quarter of the GPU memory, `VENTORUM_GPU_CACHE_BYTES`); the least recently used lattices lose their GPU data first; a lattice that leaves the lattice cache loses them; `gpu.release()` frees all |
| Panel solver cache | `ventorum/panel3d/cache.py` | geometry key: surfaces fingerprint, section coordinates, objects of unknown type, mesh settings, half-mesh flag, mesh helper functions; solver key: solver class, wake length, Kutta option, backend, CUDA device, precision, reference values, moment reference point, thread settings, solver helper functions | the last 2 `PanelSolver` objects of Ventorum-3DP (geometry, wakes, gradient operator, influence matrices, factorized configurations) with their mesh, strip data and mesh check | at most 2 solvers, 2 GiB of host memory and 1 solver with device arrays; see "The panel solver cache" |

### The fingerprint

`_fingerprint` walks every public field (names that do not start with `_`) of the surfaces, the sections and the airfoils, generically, so a new field is covered without a change here. Arrays enter with their dtype, shape and bytes. An object of an unknown type enters with its identity (a change inside it is not seen).

Rules for a change:

* A new input of `build_lattice` that is not a field of the surfaces or one of the mesh settings in `lattice_key` must be added to the key.
* A new module-level helper that `build_lattice` calls must be added to `_BUILD_HELPERS`. The key holds the function objects themselves, not their `id`: code that replaces a helper (the verification case V10 replaces `core_groups` to force the core groups) must never get a lattice built with the original. Python can give the `id` of a freed function to a new one, so an `id` is not enough (this was a bug, see `tests/test_lattice_cache.py`).
* Never write into the arrays of a lattice. The arrays of a cached lattice are read-only; a write raises `ValueError`.
* Put data into `geom_cache` only if it depends on the lattice alone (not on the flight condition, the wake direction or the ground).

### The panel solver cache

`PanelMethodSolver.solve` (Ventorum-3DP) takes its mesh data and its `PanelSolver` from `ventorum.panel3d.cache` when the setting `panel_cache` is True (the default). A repeated solve of the same geometry with the same settings skips the mesh, the mesh check and the solver construction. A new free-air condition (angle of attack, body rates, speed, density; sideslip on the full mesh) needs no new factorization: one factorization serves all free-air conditions of a mesh (unit-onset superposition). A new ground configuration adds only its own factorization. `details["dispatch"]` gives `cached_solver` (True when the call used a cached solver) and `factorization_count` (the factorizations of this call). `ventorum.panel3d.clear_cache()` removes all solvers.

Rules for a change:

* With the same thread settings, a cached direct solve gives the same bits as an uncached direct solve. In ground effect GMRES can reuse a different anchor factorization. Its results agree to round-off (`tests/test_panel3d_cache.py`). The Numba thread count (numba backend) and the BLAS limit of `blas_single_thread` (CPU backends) are part of the key: they can change the bits of the kernels and of the factorization. A BLAS limit that other code sets with `threadpoolctl` is not seen.
* The geometry key holds the surfaces fingerprint and also the section coordinates that the mesh uses (a shape given as a file name is seen when the file changes) and the objects of unknown type themselves, not their `id`.
* A new input of the mesh, the mesh check or the strip data goes into the geometry key; a new input of `PanelSolver` goes into the solver key. A new module function that builds cached data goes into `_GEOMETRY_HELPERS` or `_SOLVER_HELPERS` of `ventorum/solvers/panel3d.py`. The key holds the function objects, so code that replaces one (for example a test that counts factorizations with a replaced `scipy.linalg.lu_factor`) never gets a solver built with the original.
* The arrays of a cached mesh (`details["mesh"]`) are read-only. Each call gets its own copies of the strip data and of the mesh statistics; the panel results are new arrays of each call.
* A solver that one thread uses is not given to another thread at the same time: the other thread builds a second solver for its call, does not wait, and does not store it.
* Bounds: at most `MAX_SOLVERS` (2) solvers, `MAX_BYTES` (2 GiB) of host memory in all cached solvers (measured at the end of each call; each numpy buffer and torch storage counts once) and `MAX_GPU_SOLVERS` (1) solver with device arrays. The least recently used solver goes first. A solver larger than the host budget first drops its body influence cache, including that of its full-mesh fallback. Its configurations and unit solutions stay if the remaining data fit. A later configuration rebuilds the body influences when needed. A solver that still exceeds the budget is not kept. A call that builds a new device solver (also with `panel_cache=False`) first evicts the cached device solvers, so that the new solve has the device memory. An evicted solver drops its matrices, factorizations and device arrays, and the cache gives the free PyTorch device blocks back to the driver.
* A solve that raises an error drops the solver that it used (its state can be incomplete).
* The cache holds memory between solves, up to the budget. Set `panel_cache=False` or call `clear_cache()` when that memory is needed elsewhere.

## Dense solves: BLAS on one thread

`utils.parallel.blas_single_thread` limits BLAS and LAPACK to one thread (with `threadpoolctl`, a dependency). `solve_threads` applies it in every lattice solve for every kernel backend, and the Fourier solver applies it around its solves. Reason: for the matrix sizes of Ventorum (up to a few hundred unknowns) a multi-threaded OpenBLAS solve was many times slower than a solve on one thread on the owner's machine. The tuner may choose a larger count for large systems later.

## Velocity per unknown inside the kernels

`vortex.velocity_tensor_unknowns` gives the velocity at the control points per unit circulation of each unknown, shape `(m, n_unknowns, 3)`. With the Numba and Cython backends, `velocity_unknowns_kernel` adds each source (mirror half, ground image) into its unknown while it computes the velocities, in source order, so the tensor per source is never stored. It equals the tensor-plus-fold path of the same backend to the last bit (`test_velocity_unknowns_kernel_parity`). The other backends compute the tensor per source and fold it with `_fold_columns`, which adds the sources of each unknown in the same order as `np.add.at`, with vectorised gathers.

## One kernel pass in the lifting line

On a lifting-line lattice (`collocation="llt"`) the force points of the loads are the control points of the system. The linear and nonlinear lifting lines therefore build their system from the velocity tensor per unknown and return the induced velocity at the control points in `SolveInfo.v_control`; `compute_loads(v_control=...)` uses it and skips its own kernel evaluation. This applies to a single solve and to the lifting-line batches (`solve_batch`, used by the angle sweeps, the agent polar tool and the ground-effect sweeps): the batches return `v_control` for each case, and `compute_loads_batch(v_controls=...)` uses it. Conditions: no leg forces, and no kernel cache on the lattice (with a kernel cache the linear lifting line builds its matrix from the cache and has no velocity tensor; only the vortex-lattice sweeps set a kernel cache). The nonlinear lifting line also takes its linear start solution from the same tensor on the default path. With `SolverSettings.nonlinear_low_memory=True` it builds the linear start and the Jacobian from the velocity tensor in blocks (`_LLTInfluenceBlocks` in `ventorum/solvers/core.py`) and keeps no full velocity tensor. The vortex lattice keeps its own path (its force points are not its control points).

## Lifting-line batches (sweeps)

`LatticeSolver.solve_sweep` of the linear and nonlinear lifting lines calls `solve_batch`, which solves all angles on one lattice (the lifting-line lattice has one chordwise panel, so it does not depend on the attitude, also in ground effect):

1. Setup per angle (`_case_setup`): ground plane, validity checks, notes, wake direction.
2. **One kernel call for all angles** (`core.llt_velocity_tensors`): the source horseshoes of all angles go into one set, and the unknowns of angle k get the columns `k * n + j`. Each column adds its own sources in the same order as a call for one angle, so the tensor of each angle has the same bits as a single solve. The tensors are views into the kernel output (no copy). Large batches are split so that one call stays below `_BATCH_TENSOR_BYTES`.
3. Linear lifting line (`core.solve_llt_linear_batch`): the systems are built per angle and solved with **one call of the dense solver** for all angles (a stacked `numpy.linalg.solve` gives the same bits as one call per matrix). Nonlinear lifting line: Newton's method per angle, in order (continuation out of ground effect), with the tensor of the batch; the restarts reuse that tensor.
4. **Loads of all angles together** (`loads.compute_loads_batch`, `loads.trefftz_induced_drag_batch`): every array operation acts on all angles. `compute_loads` and `trefftz_induced_drag` are the batch functions with one case, so a single solve and a batch share one code path.
5. Result per angle (`_case_result`): trust score, details, warnings. `execution_time` is the share of the angle in the batch time.

Rules for a change:

* Each angle of a batch must give the same bits as a single solve (`tests/test_sweep_batch.py`). Use only operations whose result for one case does not depend on the other cases: element-wise operations, reductions along an axis of one case, `einsum` per case, stacked `numpy.linalg.solve`. Matrix products that BLAS computes (`@` with a matrix) stay per case: a batched product can round differently.
* Trigonometric functions of the angle stay scalar per case (a vectorised `sin` can round differently from the scalar one).
* The per-case contractions (`einsum`) of large systems run on the kernel threads (`core._map_cases`; numpy releases the GIL in `einsum`). The dense solves do not: OpenBLAS calls from several threads run one after the other.
* A batch that runs alone uses the tuned `batch_threads` count of its solver family and size class for its kernel calls (`solve_threads(n_panels, batch=K, family=...)`, all cores by default and when the call gives no family); in a worker it keeps the threads of the worker. The thread count does not change the results.
* `alpha_sweep` (and `Ventorum.analyze_sweep`) sends lifting-line sweeps to `solve_sweep`; the agent polar tool solves lifting-line polars out of ground effect with `solve_batch(..., continuation=False)`, so each angle equals `vt.analyze`.
* A new per-case value in the loads must be computed for all cases with the rules above, or in the per-case loop at the end of `compute_loads_batch`.

## Vortex-lattice pipelines

* **Repeated load points.** The loads evaluate the induced velocity at the force point and at the two leg mid-points of every panel. The leg mid-point of a panel is the leg mid-point of its neighbour, to the bit. With one core group (one surface, or surfaces joined into one group) the target core radius never acts, so `loads._load_points` gives `repeat = (keep, inverse)` and `induced_velocity(..., repeat=repeat)` runs the kernel on each point once. Each kernel row is computed alone, so the bits do not change. With the kernel cache, the cached part keeps all rows (its matrix-vector product can round differently when the rows change); only the wake legs use the points without repeats. With more than one core group there is no repeat (the target core radius depends on the strip width).
* **Shared wake-ray pairs.** The chordwise panels of one strip share their pair of wake rays (same trailing-edge points, same wake direction, same core radius and core group, bit for bit). The near-field loads evaluate each shared pair once: they sum the signed circulation of each pair first (`_induced_parts` with `parts == 2`). The assembly keeps the unmerged path: adding one pair table into the unknown columns with the signs costs more than the kernel evaluations it saves at the sizes measured. Rules: sources merge only when their keys match bit for bit (a different core radius, for example with cosine chord spacing, splits the pair; the core rule never changes); with one chordwise panel every pair is unique and the code takes the unmerged path; the gradient code has its own kernels and keeps the unmerged sets. The results equal the unmerged code to round-off (`tests/test_ray_merge.py`).
* **Sweeps.** `solve_sweep` of the vortex lattice out of ground effect sets the kernel cache and calls `solve_batch`: the systems are assembled one by one (as `assemble_vlm`, with the cache) and solved with one call of the dense solver (`core.solve_vlm_batch`); the loads of all angles are computed together. Each angle has the bits of the kernel-cache path that existed before. In ground effect the automatic chordwise count depends on the attitude: all angles use the count of the angle with the smallest gap to the ground and form one batch, so that the sweep contains no change of mesh. Each angle agrees with a single solve with that count to round-off: the compiled backends add the cached real fixed part, the real wake and the images in another order (the numpy reference keeps the bits).
* **Probe lattices.** `resolve_n_chord`, `place_ground`, `find_bank_strike_limit` and `_fixed_n_chord` (in ground effect), `estimate_panels` and the mesh checks of the agent tools take their probe lattices from the lattice cache. The probe lattice has one chordwise panel and depends only on the aircraft geometry and the mesh settings. The results are identical because the probe lattices are read-only and identical to those built directly by `build_lattice`.
* **Small lattices in one batch.** `alpha_sweep` with `n_jobs="auto"` and the agent polar tool solve a vortex lattice of the size class "small" (`hardware.profile.size_class`) as one batch; a larger lattice keeps the pool of workers, which gains from cases in parallel (the dense solves of one process do not run in parallel). The agent polar batch has no kernel cache, so each angle equals `vt.analyze`.
* **Ground-effect CPU sweeps.** `GroundEffectSweep.run_sweep` solves its cases as batches on the CPU when `backend == "serial"` or when the lattice is of the size class "small" (`ventorum.hardware.profile.size_class`). It prepares all cases with one shared helper (`_prepare_sweep_cases`, also used by the GPU batch) and places the ground with the shared probe. One batch solves only cases with the same unknown map, so the valid cases are put into groups by their unknown map: the symmetric cases (bank angle 0, no sideslip) have about half the unknowns of the others. Each group is solved in chunks, and the chunk size comes from the unknown count of that group, so that the matrices of one chunk stay within the tuned chunk cap (profile key `chunk_mib`, `ground_cpu`, default 256 MiB). The results go back in the order of the cases. The chunks use the CPU branch of the solver (`LatticeSolver.solve_batch` with the private flag `_cpu_only=True` and `continuation=False`), which skips the GPU check. The sweep does not change the device setting of `ventorum.gpu`, so sweeps in parallel threads do not change the device of other threads. The results are the same to round-off because each case uses the same lattice, the same ground plane and the same solver equations as a single solve, and continuation is disabled (the order and the grouping of the cases do not change a case).
* Lattice-only values cached on the lattice: the loads geometry (force points, leg mid-points and vectors), the load points and their repeats, the unknown map of the loads, the airfoil split (linear airfoils together), `has_tabulated`.
* The torch backend is not reproducible to the bit from one run to the next in ground effect (this was so before these changes); the parity tests leave it out of the ground cases.

## Small numerical rules

* `utils.vec.cross3` replaces `numpy.cross` on small arrays: the same formula and order of operations (the same bits), without the axis handling of `numpy.cross`.
* The Newton Jacobian of the nonlinear lifting line is one contraction of the velocity tensor with one vector per strip (`residual_direction` in `ventorum/aero/section_speed.py`), so the solve keeps no second matrix of projected velocities. The GPU keeps the two projections of the tensor on the strip normal and on the chord axis of the section relation, because they do not change between the iterations. On a large tensor one kernel makes both projections (`nl_project`), because cuBLAS is slow for such thin products. The kernel adds the three products of an entry in the order that cuBLAS uses for this size (`engine._projection_order` finds it once per size), so the bits stay the same.
* The symmetry test of the loads compares `|a - b| <= atol` directly (the same answer as `np.allclose` with `rtol = 0` for finite data).
* **Trefftz-plane half evaluation on the CPU.** `trefftz_induced_drag_batch` evaluates the normal wash only at the right strips in symmetric cases (`wake_dirs[k][1] == 0.0`, ground normal y-component zero, symmetric lattice, and symmetric circulation to relative 1e-12). It mirrors the normal wash to the left strips. The result is the same to round-off because physical symmetry makes the normal wash at each left strip equal to that of its mirror strip on the right.

## GPU pipelines

`ventorum/gpu` solves a batch of flight conditions on one lattice (or one large solve) on an NVIDIA CUDA GPU. The user guide is [Run solves on the GPU](../user/how_to_gpu). The modules:

| Module | Content |
| --- | --- |
| `gpu/__init__.py` | Device and precision settings (`set_device`, `set_precision`, `VENTORUM_DEVICE`, `VENTORUM_GPU_PRECISION`), availability, the `"auto"` rule (`use_gpu`: the cost model of the tuner, profile key `gpu`, `model`; without it the tuned `min_work` and `min_cases` per family from the measured crossover, else the built-in defaults). |
| `gpu/kernels.py` | NVIDIA Warp kernels, one set per precision: system matrices and velocity tensors (`tensors`, `normals`, the wake table), induced velocities for the loads, Trefftz normal wash, the nonlinear lifting-line state, trials and Jacobian, the float64 residual and contractions. |
| `gpu/engine.py` | GPU data of a lattice (`DeviceLattice`, cached in `geom_cache`), per-case data (`CaseData`), the batched solves, the loads, the polars on the GPU. |
| `gpu/pipeline.py` | Dispatch from `LatticeSolver.solve_batch` and `solve_lattice`; case setup and result objects with the CPU code. |

How a batch runs:

1. `solve_batch` (and `_solve_lattice` for one case) asks `gpu.pipeline.solve_batch` first. It returns None when the device is `"cpu"`, when `"auto"` estimates the CPU to be faster (`gpu.use_gpu(work, family, n_cases, n_panels)`: the tuned cost model of the machine, else the built-in work and case thresholds per family), inside a worker of a CPU pool with `"auto"`, or when the batch is not supported (Fourier solver; an airfoil type other than linear or tabulated; a nonlinear sweep with continuation and mixed kinds of cases). The CPU path then runs unchanged. Explicit ground planes (`solve_batch(..., grounds=...)`, used by the ground-effect sweeps) are supported.
2. The cases are split into groups with the same unknown map, ground presence and symmetry; each group is one GPU batch, and the results come back in the order of the cases.
3. The case setup (`_case_setup`: ground plane, validity checks, notes, wake direction) is the CPU code. The per-case inputs go to the GPU in one transfer (`engine.batch_data`); one kernel each makes the float64 wake-leg data of the float32 kernels (`case_te`, `case_points`), the Trefftz-plane geometry (`trefftz_prep`) and the terms of the lifting-line systems (`llt_rhs`). The polars of the strips are kept on the GPU and made again only when an airfoil changes (`engine.polar_struct`).
4. The system: the bound vortices and chordwise legs do not depend on the case, so their part is computed once per lattice and unknown map (`DeviceLattice.fixed`, the GPU kernel cache); each case adds its wake legs and ground images. On a lattice with more than one chordwise panel the wake legs come from a wake table: the panels of one strip with one core radius share their wake legs, so each case evaluates them once per wake group and point.
5. The dense solves (`engine.batched_solve`): small systems (`REF_MIN_N`) and small batches get a direct float64 LU. Otherwise one reference matrix per group of consecutive cases is inverted (float32), and each case is corrected with its residual in float64 until the relative residual is at the round-off level (float64 matrix) or below `REF_TOL32` (float32 matrix, three orders below the errors of its entries); a case that does not converge gets a direct solve. After a manual selection of the Tenuon kernels (`linalg_tenuon.ready`), a large float32 direct solve (`_direct` above `DIRECT64_MAX_N` or the bytes cap) uses Tenuon `DenseLU` with the same two float64 residual refinements; the batched preconditioner and the float64 and small direct solves stay on torch.
6. The nonlinear lifting line runs Newton's method for all cases together (`engine.llt_nonlinear`). Per iteration: the Jacobian of the active cases (`nl_jacobian`, from the terms of `nl_state`), its LU in float32 (`newton_solve`: two refinements for a float64 Jacobian, none for a float32 one), one read of the velocity tensor for the Newton step and the fixed-point direction (`contract2`), the residuals of all trial points of the line search and of the fixed-point fallback (`nl_trials`, one thread per case, trial and strip; `nl_merit` sums them in strip order), the first trial that the CPU rules accept and the new state (`nl_update`, `nl_state`), and the merit and flags per case (`nl_reduce`). After a manual selection of the Tenuon kernels, `newton_solve` factorizes each case with Tenuon `DenseLU` in float32 and keeps the same refinement count; a tuned Tenuon choice keeps the batched LU of PyTorch, because the tuner does not time these solves; the Newton residual and trial kernels stay on the fallback backend. One transfer per iteration gives the active cases. Continuation and the CPU fallback are described in `gpu/pipeline.py` (`_nonlinear`).
7. The loads (`engine.loads`, two kernels: per strip and per case) are the equations of `compute_loads_batch` in float64 on the GPU. The kernel per strip also finds the section angle of the linear lifting line in the free stream (`line_angle`), with the operations of `section_speed_ratio` in the same order. The vortex lattice takes the velocity at the load points from a cached matrix of the fixed legs (a product with the circulation, in float64), the wake legs per wake group, and the ground images per panel. The Trefftz plane evaluates the right strips only in symmetric cases.
8. One transfer brings all arrays to the host. `loads.loads_result` and `_case_result` make the result objects (the same functions as the CPU path); the statistics of the trust score come from the per-case kernel (the same rules as `trust.spanwise_stats_batch`). Each result includes the `dispatch` dictionary.
9. The ground-effect sweeps (`ground_effect.sweep._gpu_batch`) check each case and place its ground as `analyze_ground_effect` does (`prepare_ground_case`), solve the valid cases as one batch with explicit ground planes, and make the results with `ground_case_result`. When the GPU does not take the batch, the CPU path batches small lattices and serial runs in chunks, and larger lattices keep the worker pool.

A short sweep and a small single solve need most of their time for the host work, so a solve does the work that does not depend on the case or the kernel once:

* The device lattice keeps the backend of its kernels (`DeviceLattice.backend`). A step (`engine.step_backend`) and a view (`engine.view_fold`) take it from the lattice or the kernel set. Only the memory check, `engine.device_lattice` and the dispatch record read the setting.
* `engine.solve_stream` reads the current PyTorch stream at the first launch, and all kernels of the block run on it. The code of a solve must not change the current stream. A stream that the user sets around a solve is the stream of the solve.
* The memory checks of a solve share one reading of the physical memory and, on the GPU, of the free device memory (`validation._memory_query_scope`). A group of cases, a release of GPU data and a new solve read the device again.
* A chain of small PyTorch operations costs more host time than one kernel, because each operation is a launch of its own.

## Float32 panel kernels: a developer path only

The 3D panel kernels refuse float32 inputs and float32 Warp arithmetic (see `docs/user/performance_limits.md`, PL-7): the float32 on-plane band zeroes real influences near long panels. The float32 behaviour stays runnable for the investigation of that band, through a path that a user cannot open by accident:

1. Set the environment variable `VENTORUM_DEV_UNSAFE_FLOAT32_PANEL_KERNELS=1`.
2. Call the kernels inside `with ventorum.panel3d.kernels.unsafe_float32_kernels(reason="..."):` (a non-empty reason; a `RuntimeWarning` on every entry; it holds for the calling context only).

Either step alone does not open the path. Tests of the float32 band use the fixture `unsafe_float32_kernels` of `tests/conftest.py`; `tests/test_panel3d_float32_refusal.py` holds a regression fixture of the zeroing (a 50 m panel, a target 0.1 mm above it) that must change on purpose when the band rule changes. Never use this path in the solver, the agent tools or an example.

## Dispatch recording and reasons

Lattice solver results record dispatch decisions in `result.details["dispatch"]`:

* `device`: `"cpu"` or `"gpu"`.
* `precision`: `"float64"` on CPU; `"float32"` or `"float64"` on GPU.
* `backends`: on the CPU, each vortex kernel (`"tensor"`, `"influence"`, `"induced"`, `"trefftz"`) mapped to its backend. A batch solve records `"numba-batch"` for a kernel that ran as one batched Numba call for several cases (`vortex._batch_kernel_record` around the circulation and loads of `solve_batch`). On the GPU, the kernel groups of the solver family mapped to the backend of each step (`pipeline.GPU_BACKENDS` and `engine.step_backend`: `"tenuon"` for the float64 lattice steps it covers, else `"warp"` or `"torch"`), `"dense_solve": "torch"` or `"tenuon"`, and `"bodies": "tenuon"` or `"torch"` when bodies ran (`"tenuon"` only when the Tenuon body line kernel ran in that solve). `"dense_solve"` names the solver of the dense systems: the batched preconditioner and the float64 and small direct solves use PyTorch (`torch.linalg`). After a manual selection of Tenuon, the Newton step solves and the large float32 direct solves use Tenuon `DenseLU`; a tuned Tenuon choice keeps the LU of PyTorch. The value is `"tenuon"` when Tenuon `DenseLU` solved a system of the batch (a mark per thread in `gpu/linalg_tenuon.py`), else `"torch"`. The 3D panel GPU record keeps `backends.kernel = "gpu"`; it adds `backends.kernel_backend = "tenuon"` only when the Tenuon panel kernels ran and has no `kernel_backend` key otherwise. A tuned Tenuon choice does not switch the 3D panel family (`gpu.TUNED_TENUON_FAMILIES`): it needs a manual selection. When Tenuon ran the panel kernels, `backends.solve` names the dense solver that ran: `"tenuon_mixed"` for the float64 mixed-precision solve of 256 rows or more (with `backends.refinement_steps`, the largest refinement iteration count of the call, and `backends.refinement_fallback`, true when the float64 LU fallback ran), `"tenuon"` for the plain Tenuon LU, and `"torch"` when Tenuon did not solve the system; without Tenuon `backends.solve` stays `"torch"` and no extra keys are added. The solver cache key contains the panel3d kernel backend. `threads`, `workers` and `plan_source` are None on the GPU.
* `threads`: the kernel threads of the thread that solved the case (read inside `solve_threads`).
* `workers`: the cases that ran at the same time. `case_executor` keeps the `ParallelPlan` of its pool in each worker thread (`parallel._local.plan`), and the record reads it. A case or a batch that runs alone records 1.
* `plan_source`: `"user"`, `"profile"`, `"default"` or `"nested"`, for the plan that ran. In a pool worker it is the source of the pool plan. A serial `run_cases` with a plan of the user or the profile keeps that plan while the cases run. A single solve gives `"profile"` when its threads come from the tuned single-case setting, and a batch gives `"profile"` when its threads come from the tuned `batch_threads` setting, else `"default"`. `"nested"` is a worker thread without a known pool plan.
* `profile` is a boolean. It is `True` if a machine profile was active during the solve.
* `reason`: plain sentence describing the dispatch decision or the fallback reason (such as the device setting, a CPU worker thread, unsupported polars or unknown maps, the nonlinear continuation, or the cost model). The CPU batch of a ground-effect sweep records the reason of the GPU decision of the sweep (`sweep._gpu_batch`).


Rules for a change:

* The matrices are stored transposed (column-major per case, entry (i, j) at `[k, j, i]`): the threads of one warp then have the same sources and contiguous points. Keep this layout in new kernels.
* Warp kernels launch on the current PyTorch stream (`engine.launch`); a tensor viewed by a kernel must stay alive until the launch is queued (`CaseData` keeps the per-case tensors).
* float32 kernels must keep the three rules of the module notes of `gpu/kernels.py` (pair differences, float64 wake-leg data, float64 bound-vortex cross product). A new formula with a difference of nearly equal quantities needs the same care.
* A new per-case quantity of the loads must be added to `engine.loads` and to `loads.loads_result` (both paths make the objects there).
* Each GPU feature needs a parity test in `tests/test_gpu_pipeline.py` against the CPU path, in float64 (round-off) and float32.

## Adjoint gradients: VJP kernels

`ventorum.gradients` takes the partial derivatives from the differentiable reference copy (`sensitivity/reference.py`). Its O(n^2) parts (system rows, induced velocity at the load points, Trefftz normal wash) run as PyTorch autograd functions with a compiled forward kernel and a compiled vector-Jacobian-product (VJP) kernel (`sensitivity/kernels.py`). The derivation is in the theory manual ([Adjoint gradients](../theory/gradients)).

| Module | Content |
| --- | --- |
| `aero/vortex_vjp.py` | numpy reference of the forward products and of the VJP (row chunks). |
| `aero/vortex_vjp_numba.py` | Numba kernels: row blocks in parallel (blocks of 32 rows, at most 128 blocks; the partition depends only on the row count, so the result is bitwise the same for every thread count), the source derivatives of each block in its own buffer, the buffers added in block order. |
| `aero/vortex_vjp_cython.pyx` | Cython kernels with the same layout (OpenMP; without OpenMP the rows run on Python threads in the same row blocks as the OpenMP path). |
| `gpu/vjp_kernels.py` | Warp kernels (float32 and float64): the system rows with one thread per entry (the sources of the unknown in source order), the VJP in a row launch (target derivatives per block of 32 sources) and a column launch (source derivatives per block of 32 targets), block sums added by PyTorch in float64, no atomic additions. |

Rules:

* The selection: `method="auto"` takes the machine profile entry `grad_vjp` (`settings["grad_vjp"][size_class][device]`, device `"cpu"` or `"gpu"`, the tuner step 5; the GPU entry holds one backend per precision of the partials, and one name of an older profile applies to both precisions, Tenuon to float64 only); without the entry Numba on the CPU (else Cython, else numpy) and Warp on the GPU (else the PyTorch reference copy). `"torch"` in the profile selects the reference copy. A schema-2 profile without the newer entries still loads; the missing entries use the built-in defaults.
* Every VJP backend must agree with the PyTorch reference VJP to round-off: 1e-12 in float64, 1e-5 in float32, for the products and every input gradient (`tests/test_vjp_kernels.py`).
* A change of the kernel formula of the reference copy (`seg_vel`, `ray_vel`, the masks) needs the same change in all VJP backends and in the derivation.
* The CPU kernels compute each pair in float64 (scalar code has the same speed in float32). The float32 GPU kernels compute each pair in float32 and add at most 32 terms in float32 before the float64 block sums.

## How to check a change

1. The verification report must not change (`validation/run_verification.py`).
2. The parity tests in `tests/test_kernels.py`, `tests/test_solve_overhead.py`, `tests/test_lattice_cache.py`, `tests/test_sweep_batch.py`, `tests/test_vlm_pipeline.py` and, on a machine with a GPU, `tests/test_gpu_pipeline.py`.
3. A repeated solve must give the same bits as the first solve (`test_repeated_solve_gives_the_same_bits`).
4. Timing: run on a quiet machine, with no agent or other heavy program, and compare the old and the new code side by side, alternating. A timing of the old code taken at another time is not a reference.

## Speed history and side-by-side timing

`validation/perf_history.py` measures a fixed set of workloads over time. The workload names and their definitions are fixed (`WORKLOAD_NAMES` in the script). Never change the definition of a workload: the history would then compare different work. Add a new workload under a new name.

* `python validation/perf_history.py --history PATH --note TEXT` appends one record to the history file. The owner keeps that file outside the repository; the script refuses a path inside the repository. One record is one JSON object per line with the date, the Ventorum version, the git commit and the dirty flag, Python, NumPy, the CPU core count, the GPU name or null, one entry per workload (`unit`, `median`, `min`, `max`) and the note. A record holds no machine name, no user name and no path. Each workload runs one warm-up call and then 7 timed calls with `time.perf_counter()`. With a GPU, the sweep workloads run again on the GPU as rows with the suffix `_gpu`. Record mode times the `ventorum` package of its own tree (the tree that holds the script): the measurement runs in a subprocess with `PYTHONPATH` set to that tree, so the times and the git commit come from the same tree. A record made with `--tiny` has the mark `[tiny]` at the end of its note.
* `python validation/perf_history.py --report PATH` prints a Markdown table. One row per record, one column per workload, with the change against the previous record in percent. The change compares only records of the same kind: a tiny record is never compared with a full record.
* `python validation/perf_history.py --compare TREE_A TREE_B --rounds N` runs every workload in a subprocess with `PYTHONPATH` set to the tree, and alternates the order: A then B in even rounds, B then A in odd rounds. Every subprocess checks that it imports `ventorum/__init__.py` of that tree and no other file. The header gives the folder name of each tree and the imported file relative to the tree. The table gives the median of A, the median of B, the ratio B/A and the spread of the rounds. The header names a tree without a compiled Cython kernel, because the kernel backend changes the time.

The panel workloads are `panel3d_single_c40_n80`, `panel3d_sweep_c40_n80_33` and `panel3d_ground_c20_n40_9`. They cover one 40 by 80 solve, a 33-angle sweep on that mesh and nine separate ground-effect configurations on a 20 by 40 mesh. Their GPU rows use the suffix `_gpu`. They time cold solves: they set `panel_cache=False` when the tree has the panel solver cache, because the timed calls after the warm-up call would otherwise be cache hits.

The latency rows (`single_*`, unit ms) measure warm-cache solves: each workload uses the same geometry object for all its calls, and the warm-up call fills the caches (for example the lattice cache of the VLM), so the timed calls do not build them again. After the warm-up call, the script collects the garbage before the timed calls. The ground workload runs `GroundEffectSweep.run_sweep` with the automatic worker plan, so its time depends on the core count of the machine.

A history row is a trend. It is not a proof of a speed change: use `--compare`, as in "How to check a change" above. The tests are in `tests/test_perf_history.py`; the option `--tiny` runs the workloads with small meshes and one timed call.
