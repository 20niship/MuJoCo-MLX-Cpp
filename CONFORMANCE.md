# MuJoCo Conformance

What the batched GPU engine supports relative to MuJoCo C, and how each item is checked. Scope: the batched GPU path only; the single-env pipeline was removed (see [ARCHITECTURE.md](ARCHITECTURE.md)). Numbers below are float32 GPU vs float64 MuJoCo C unless noted.

Legend: **Yes** supported and tested against MuJoCo C. **Partial** see note. **No** not implemented (the model loads; the feature is ignored or approximated as noted, with a warning on stderr where `validate_model` detects it).

## Dynamics

| Feature | Status | Notes |
|---|---|---|
| Joints: free, ball, hinge, slide | Yes | `gpu_vs_cpu_*`, robustness sweep |
| Kinematics, CRB mass matrix, COM velocity, RNE, passive forces | Yes | `test_gpu_vs_cpu` (humanoid, high-DOF tree nv=67-class, real robots) |
| Joint damping, stiffness, armature | Yes | |
| Gravity compensation (`body_gravcomp`) | Yes | |
| Euler integrator | Yes | fused with solver output (`qacc`) |
| implicit / implicitfast | Partial | damping folded into the explicit kernel the way MuJoCo's actuator velocity derivative does; no full dense implicit solve |
| RK4 | No | the batched path integrates with Euler instead (warns at load); RK4 exists only in the scalar path |
| Actuators: position/velocity/motor (stateless), gear, ctrl/force limits | Yes | `ctrlrange` (honours `clampctrl` disable) and `forcerange` clamps are compile-time `#define`s in the forward kernel (zero cost without limits); `test_actuator_limits`. `actrange` is handled by the activation kernel |
| Actuator activation dynamics (FILTER/FILTEREXACT/INTEGRATOR), actrange | Yes (batched GPU) | `act` is integrated per substep by a generated kernel (per-actuator dyntype expanded at kernel build time; zero cost when `na==0`); `mjmlx_batched_get_act/set_act/num_act`, reset zeroes it; validated vs `mj_step` in `test_actuator_activation`. Not supported: `actearly`, MUSCLE/USER dyntype, `actnum>1` (a warning is printed for `actearly`/MUSCLE) |
| MUSCLE | No | warns at load |
| Transmission: JOINT, TENDON, SITE | Yes | `gpu_vs_cpu_tendon_*` |

## Contacts

| Feature | Status | Notes |
|---|---|---|
| Pyramidal friction, condim 3 / 4 / 6 | Yes | torsion and rolling rows |
| margin / gap, solref/solimp, impratio, refsafe | Yes | |
| contype/conaffinity, exclude, parent-child filtering | Yes | |
| plane vs sphere / capsule / box / cylinder / ellipsoid / mesh | Yes | generic GJK/EPA support functions |
| sphere/capsule vs box | Yes | analytic closest point |
| convex pairs (box, cylinder, ellipsoid, mesh) | Yes | GJK/EPA |
| SDF-SDF, SDF-mesh | Yes | `test_sdf_gear`, `test_sdf_mesh`; SDF vs non-SDF is ignored |
| Heightfield contacts | No | ignored by the batched collision kernel (warns at load); cameras do render hfields |
| Contacts per env | Partial | solver rows are capped (72 for `nv <= 32`, else 256); surplus contacts are dropped |
| External contact force `cfrc_ext` | Partial | normal force aggregated per body, torque 0 |

## Constraints

| Feature | Status | Notes |
|---|---|---|
| Joint limits (hinge/slide, ball cone limit `range[1]`) | Yes | `ball_limit` (ball は GPU batched ソルバのみ。CPU 経路は未対応) |
| DOF friction loss | Yes | |
| Fixed tendons (length, Jacobian, spring/damper, limits, friction loss) | Yes | |
| Spatial tendons (sites, pulleys, sphere/cylinder wrap, sidesites) | Yes | `gpu_vs_cpu_tendon_sphere/_pulley` |
| Equality constraints (connect/weld/joint/tendon) | Yes | all four types run in the GPU solver. joint / tendon (polycoef): `gpu_vs_cpu_equality_joint/_tendon`, piper/openarm gripper mimic. connect (3 rows) / weld (3+3 rows, `torquescale`, `relpose`, body-to-body or body-to-world, per-constraint `solref`/`solimp`): `equality_connect_gpu`, `equality_weld_gpu` (GPU batch vs MuJoCo C `mj_step`, 400 steps, 4 envs with different poses). connect/weld rows are emitted as unrolled GLSL per constraint (body ids and dof lists are compile-time literals), so models without them generate the same kernel as before. `active="false"` is honoured at load time (`equality_inactive_gpu`); runtime toggling is not supported. Like all solver features, requires at least one collision pair so that the GPU solver is built |
| Per-env randomization (`domain_rand` bits) | Partial | `MJMLX_DR_*` bits choose items at kernel-generation time (a disabled item adds neither a buffer nor a GLSL read). BASE (mass/inertia scale, COM, friction scale, actuator gain), DAMPING / ARMATURE / STIFFNESS (per-dof scale; damping also scales the implicit Euler term), GRAVITY (vector) match the same edit of `mjModel` in MuJoCo C (arm diff < 2e-4 after 300 steps, `env_rand_ext`). CONTACT (`solref`/`solimp` for all contacts) and INVWEIGHT (contact `invweight` approximated as `body_invweight0 / mass_scale`, exact for a uniform scale, not a `mj_setConst` recomputation) are bit-identical to a GPU sim with the same values in the XML, but the GPU contact solver itself is softer than MuJoCo C for soft `solref`, so they do not match MuJoCo C quantitatively. GEOM_SIZE (sphere radius, capsule radius/half-length, box half-extents; collision only, so mass/inertia must be set separately with `mass_scale`; `rbound_sum` is corrected per env) is bit-identical to a GPU sim with the sizes in the XML (`env_rand_geom_size`), and matches MuJoCo C for spheres (<1e-3); capsule/box rest heights on a plane differ by up to ~2 cm because the plane contact is single-point (multi-point contacts need #78/#80). Not supported: plane/cylinder/ellipsoid/mesh size, joint-limit `solref`/`solimp`, tendon/actuator damping scales |
| Newton solver with exact line search | Yes | direction by shared-memory Cholesky |
| CG solver | Partial | `MJMLX_SOLVER_CG=1` uses CG for the Newton direction; no separate PGS/CG solver types |
| noslip, islands, sleep | No | |

## Sensors (batched only)

IMU (gyro/accelerometer/velocimeter/magnetometer), frame pos/quat/vel/acc, joint and ball pos/vel, actuator pos/vel, subtreecom: 19 types, `test_sensors`, G1's built-in MJCF sensors in `model_sensors_g1`. Not supported: force, torque, touch, rangefinder, camera sensors.

## Robots in the RL environments

| Robot | Status |
|---|---|
| Unitree Go2 | training env (`mjmlx_go2_env.py`), flat + stairs |
| Unitree G1 (menagerie, 29 DoF) | training env (`mjmlx_g1_env.py`, flat, Isaac Lab `Isaac-Velocity-Flat-G1-v0`); runs on the non-shared solver path (nv=35), about 4-5K env-steps/s |
| Unitree H1 | CPU/GPU trajectory test only |

## Other

| Feature | Status |
|---|---|
| Camera rendering (RGB + depth), compared against MuJoCo's renderer | Yes (`camera_vs_mujoco`; shadows/translucency/moving lights unsupported) |
| Differentiable physics (`grad(step)`) | No (`mjmlx_grad_step` is a stub) |
| Inverse dynamics, `mj_forward`-style single-env API | No (removed) |
| Per-env models | Partial | `domain_rand=True` + `set_env_params`: per-env body mass/inertia scale, COM offset, friction scale, actuator output scale; validated against MuJoCo C with the same `mjModel` edits (`test_env_rand`). Not randomised by `set_env_params` (see `MJMLX_DR_*` / `set_env_params_ex` for damping/armature/stiffness/gravity/contact solref/geom size): joint-limit solref/solimp; `invweight0` is not recomputed |

## Measured agreement with MuJoCo C

- Go2, one control step from the same contact state, joint angles: mean 3.6e-5 rad, p95 8e-7 rad. With `max_condim=3` applied to both sides: mean 1.4e-5 rad, p95 5e-7 rad (`scripts/examples/go2/compare_cpu_gpu_go2.py`).
- Long trajectories with contact diverge chaotically; tests bound them per model rather than expecting bitwise agreement. Arms (piper, openarm) match over the whole video; go2/g1 diverge after landing.
- Camera vs MuJoCo's renderer (third person, 16 envs, 128 px): robot silhouette IoU 0.965, depth error 14.9 mm mean / 37.9 mm p95 at the default LOD.
- `ctest -L correctness` (sensors, SDF, tendons, humanoid/high-DOF/contact stress), `-L robust` / `robust_full` (nv x constraint sweep), `-L models` (real robots, local only), `-L known_issue` (tracked failures).

## Silent-failure checks

`validate_model()` prints `[mjmlx WARNING]` for loaded features that the batched path does not honour (MUSCLE actuators, SITE transmission without sites, SDF geoms against non-SDF, `integrator=RK4`, `cone=elliptic` (the GPU solver builds normal rows only, so friction is dropped), hfield geoms, limited non-zero `opt.wind/density/viscosity`). Treat any such warning as "results are not MuJoCo-equivalent for this feature".
