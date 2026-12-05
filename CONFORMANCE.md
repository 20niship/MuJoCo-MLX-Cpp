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
| Fluid forces (`opt.density`/`viscosity`/`wind`) | Yes | inertia-box model and per-geom ellipsoid model (`fluidshape="ellipsoid"`, `fluidcoef`, added mass), added to the passive force like `mj_fluid`. Emitted into the forward kernel at generation time only when `density` or `viscosity` is non-zero, so other models generate the same GLSL as before. `fluid_inertiabox_gpu`, `fluid_ellipsoid_gpu` (GPU vs MuJoCo C `mj_step`, and differs from the no-fluid run). Not applied with per-env mass/COM randomization (uses the nominal inertia) |
| Euler integrator | Yes | fused with solver output (`qacc`) |
| implicit / implicitfast | Partial | M - h*D を解く(D = 関節damping + JOINT/TENDON transmissionのactuator速度微分(bias_vel, gain2*ctrl) + tendon damper。tendon経由は密なD)。implicitはCoriolis微分(mjd_rne_vel)を省略しimplicitfastと同じ近似。SITE transmission/muscle/fluid/forcerange飽和時の微分は未対応 |
| RK4 | Partial | `mj_RungeKutta` equivalent (4 stages, full forward incl. collision/solver per stage; ball/free quaternions via `mj_integratePos`), ~3-4x the step cost. Actuator activation (`na>0`) is still advanced once per step (Euler), not per stage (warns at load) |
| Actuators: position/velocity/motor (stateless), gear, ctrl/force limits | Yes | `ctrlrange` (honours `clampctrl` disable) and `forcerange` clamps are compile-time `#define`s in the forward kernel (zero cost without limits); `test_actuator_limits`. `actrange` is handled by the activation kernel |
| Actuator activation dynamics (FILTER/FILTEREXACT/INTEGRATOR), actrange, actearly | Yes (batched GPU) | `act` is integrated per substep by a generated kernel (per-actuator dyntype expanded at kernel build time; zero cost when `na==0`); `mjmlx_batched_get_act/set_act/num_act`, reset zeroes it; validated vs `mj_step` in `test_actuator_activation`. `actearly=true` passes the next activation (`mj_nextActivation`, actrange-clamped) to the force, validated in `test_actuator_actearly`. Not supported: USER dyntype / `actnum>1` (warns). `actnum>1` only occurs with USER dyntype (standard dyntypes have `actnum<=1`), whose `mjcb_act_dyn` is a CPU callback that cannot run in the GPU batch, so it is out of scope by design |
| MUSCLE (gaintype/biastype/dyntype=MUSCLE) | Yes (batched GPU) | `mju_muscleGain/Bias` (force-length-velocity, passive) are expanded per actuator at kernel build time into the forward kernel (length/velocity from JOINT or TENDON transmission, `actuator_lengthrange`/`acc0`/`gainprm` read from mjModel); `mju_muscleDynamics` (tau_act/tau_deact, smoothing) in the activation kernel; no cost for models without MUSCLE; validated vs `mj_step` (qpos/qvel/act/qfrc_actuator, tendon arm + joint + tausmooth) in `test_actuator_muscle`. Not covered: implicit/implicitfast velocity derivative of the muscle terms; the CPU/vmap (non-GPU) path still ignores MUSCLE |
| Transmission: JOINT, TENDON, SITE | Yes | `gpu_vs_cpu_tendon_*` |

## Contacts

| Feature | Status | Notes |
|---|---|---|
| Pyramidal friction, condim 3 / 4 / 6 | Yes | torsion and rolling rows |
| Elliptic friction cone (`cone="elliptic"`) | Partial | batched GPU solver only, condim 1 / 3 (normal + 2 tangents; cost / force / Hessian with the 3 cone zones, Cholesky and CG/global-memory paths); `elliptic_cone_*` tests. A model with any condim 2 / 4 / 6 contact falls back to pyramidal cones with a warning. The scalar / vmap paths always use pyramidal cones |
| margin / gap, solref/solimp, impratio, refsafe | Yes | |
| contype/conaffinity, exclude, parent-child filtering | Yes | |
| plane vs capsule / box / cylinder | Yes | analytic multi-point (MuJoCo `mjc_PlaneCapsule` 等相当: capsule 最大2 / box 最大4 / cylinder 最大3+端)。`test_contact_compare` で接触数・位置・法線・dist がCと一致 |
| plane vs sphere / ellipsoid / mesh | Yes | generic support function の1ペア1接触 (mesh は最深頂点のみ。MuJoCo C は複数点) |
| sphere/capsule vs box | Yes | analytic closest point |
| sphere-sphere, sphere-capsule, capsule-capsule | Yes | analytic (MuJoCo `mjc_SphereSphere` 等相当)。`test_contact_compare` で接触数・法線(geom1→geom2)・dist を MuJoCo C と比較。平行カプセルは重なり区間の両端の最大2点 (MuJoCo C は部分重なりで端点を斜めに結ぶ癖があり位置が異なる) |
| box vs box / capsule vs box | Yes | MuJoCo `mjc_BoxBox`(面クリップ・辺-辺、最大16点で打ち切り、ドライバ側の外側/重複接触除去込み)と `mjc_CapsuleBox`(最近接点+低角度時の2点目、最大2点)の移植。`test_contact_compare` のシナリオとランダム姿勢fuzzで接触数・位置・法線・dist がCと一致 |
| convex pairs (cylinder, ellipsoid, mesh, sphere-cylinder等) | Partial | GJK/EPA の1ペア1接触。MuJoCo C も multiccd off(既定)では `mjc_Convex` が1点なので接触数は一致。接触位置はEPAの実装差でCと数cmずれうる(法線・distは一致)。分離側(margin内)の法線は geom1→geom2 |
| SDF-SDF, SDF-mesh, SDF vs plane/sphere/capsule/ellipsoid/cylinder/box | Yes | `test_sdf_gear`, `test_sdf_mesh`, `test_sdf_primitive`; primitives use analytic distances (load-time size, `DR_GEOM_SIZE` not applied). SDF-plane uses the SDF method (MuJoCo C uses mesh vertices, `mjc_PlaneConvex`). SDF-hfield gives no contacts |
| Heightfield contacts | Partial | hfield vs sphere / capsule / box (`test_hfield_contact`, per-triangle-prism GJK, up to 50 contacts per pair like MuJoCo). hfield vs ellipsoid / cylinder / mesh gives no contacts (warns at load); cameras render hfields |
| Contacts per env | Partial | collision buffer holds 128 contacts/env and solver rows are capped (72 for `nv <= 32`, else 256; `MJMLX_MAX_EFC` lowers it). Surplus contacts are dropped **shallowest penetration first** (equality/frictionloss/limit rows are always kept before contacts); MuJoCo C keeps all. Dropped counts per env: `mjmlx_batched_get_contact_overflow`; `MJMLX_WARN_OVERFLOW=1` prints a one-time `[mjmlx WARNING]` (syncs every step). `MJMLX_OVERFLOW_PRIORITY=0` restores the old index-order truncation. `test_contact_overflow` |
| External contact force `cfrc_ext` | Yes (opt-in) | by default only the normal force is aggregated per body (torque 0, cheapest). With `MjmlxBatchedConfig.cfrc_wrench=1` the solver writes each contact's world-frame force (normal + friction) and torque (torsion/rolling friction), aggregated like `mj_rnePostConstraint` as `[torque(3), force(3)]` about `subtree_com[rootid]` (body1 negative, body2 positive; equality-constraint forces are not included). Generated GLSL is unchanged when the flag is off. `cfrc_ext_wrench_gpu` (GPU vs MuJoCo C, relative error about 1e-3 on sliding/rolling/spinning spheres, ramp, stacked bodies). Torsion/rolling torque needs the shared-memory solver (`nv <= 32`); the comparison test uses sphere contacts: in testing, box/capsule/cylinder-vs-plane showed fewer contacts than MuJoCo C (the existing GJK path), so their per-body totals differ regardless of this flag |

## Constraints

| Feature | Status | Notes |
|---|---|---|
| Joint limits (hinge/slide, ball cone limit `range[1]`) | Yes | `ball_limit` (ball は GPU batched ソルバのみ。CPU 経路は未対応) |
| DOF friction loss | Yes | |
| Fixed tendons (length, Jacobian, spring/damper, limits, friction loss) | Yes | |
| Spatial tendons (sites, pulleys, sphere/cylinder wrap, sidesites) | Yes | `gpu_vs_cpu_tendon_sphere/_pulley` |
| Equality constraints (connect/weld/joint/tendon) | Yes | all four types run in the GPU solver. joint / tendon (polycoef): `gpu_vs_cpu_equality_joint/_tendon`, piper/openarm gripper mimic. connect (3 rows) / weld (3+3 rows, `torquescale`, `relpose`, body-to-body or body-to-world, per-constraint `solref`/`solimp`): `equality_connect_gpu`, `equality_weld_gpu` (GPU batch vs MuJoCo C `mj_step`, 400 steps, 4 envs with different poses). connect/weld rows are emitted as unrolled GLSL per constraint (body ids and dof lists are compile-time literals), so models without them generate the same kernel as before. `active="false"` is honoured at load time (`equality_inactive_gpu`). Runtime on/off per env (MuJoCo `mjData.eq_active`) is supported when the sim is created with `MjmlxBatchedConfig.eq_toggle=1` (Python `create_batched(eq_toggle=True)`): `mjmlx_batched_set_eq_active(sim, env_idx(<0=all), eq_id, active)` / `get_eq_active` / `num_eq`; the initial value is the MJCF `active`. The row's `D` is multiplied by the env x eq 0/1 buffer (arithmetic mask, `#define MJMLX_EQ_TOGGLE` in the generated GLSL), so a disabled constraint contributes nothing; with `eq_toggle=0` the buffer and multiply are not generated (zero extra cost). Tests: `equality_toggle_{connect,weld,joint,tendon,inactive}_gpu` (different toggle steps per env vs MuJoCo C `d->eq_active`). Toggle works only in the GPU solver path (not `use_gpu=0`). Like all solver features, requires at least one collision pair so that the GPU solver is built |
| Per-env randomization (`domain_rand` bits) | Partial | `MJMLX_DR_*` bits choose items at kernel-generation time (a disabled item adds neither a buffer nor a GLSL read). BASE (mass/inertia scale, COM, friction scale, actuator gain), DAMPING / ARMATURE / STIFFNESS (per-dof scale; damping also scales the implicit Euler term), GRAVITY (vector) match the same edit of `mjModel` in MuJoCo C (arm diff < 2e-4 after 300 steps, `env_rand_ext`). CONTACT (`solref`/`solimp` for all contacts) and INVWEIGHT (contact `invweight` approximated as `body_invweight0 / mass_scale`, exact for a uniform scale, not a `mj_setConst` recomputation) are bit-identical to a GPU sim with the same values in the XML, but the GPU contact solver itself is softer than MuJoCo C for soft `solref`, so they do not match MuJoCo C quantitatively. GEOM_SIZE (sphere radius, capsule radius/half-length, box half-extents; collision only, so mass/inertia must be set separately with `mass_scale`; `rbound_sum` is corrected per env) is bit-identical to a GPU sim with the sizes in the XML (`env_rand_geom_size`), and matches MuJoCo C for spheres (<1e-3); capsule/box rest heights on a plane differ by up to ~2 cm because the plane contact is single-point (multi-point contacts need #78/#80). Not supported: plane/cylinder/ellipsoid/mesh size, joint-limit `solref`/`solimp`, tendon/actuator damping scales |
| Mocap bodies | Yes | `mjmlx_batched_set_mocap/get_mocap(env_idx or all)`, `mjmlx_batched_num_mocap`. The kinematics kernel takes `xpos/xquat` of mocap bodies from a per-env `mocap` buffer (like `mj_kinematics`, quaternion normalised); child bodies of a mocap body work. Mocap body ids are compile-time: the kernel splits the body loop around them (no runtime branch), and models with `nmocap==0` generate the same GLSL and inputs as before. Reset restores `mocap_pos/quat` to `body_pos/quat`. Typical use is a weld/connect target: `mocap_keyframe` (GPU batch vs MuJoCo C with `d->mocap_pos` set every step, 400 steps, 6 envs on different trajectories) |
| Keyframes | Yes | `mjmlx_batched_reset_keyframe(sim, key_ids[num_envs])` (negative = untouched) copies qpos/qvel/act/mocap_pos/mocap_quat/ctrl like `mj_resetDataKeyframe`, with a different key per env. ctrl is held in the sim and used when `step` is given `ctrl=NULL` (step otherwise takes ctrl as an argument). `time` is not stored (batched has no `d->time`). Test: `mocap_keyframe` |
| Newton solver with exact line search | Yes | direction by shared-memory Cholesky |
| CG solver | Partial | `MJMLX_SOLVER_CG=1` uses CG for the Newton direction; no separate PGS/CG solver types |
| noslip, islands, sleep | No | |

## Sensors (batched only)

IMU (gyro/accelerometer/velocimeter/magnetometer), frame pos/quat/xyzaxis/linvel/angvel (including `reftype`/`refid` relative to a site/body/geom/camera frame; `sensors_ref`), joint and ball pos/vel, actuator pos/vel, subtreecom, touch, rangefinder, camprojection: 22 types, `test_sensors`, G1's built-in MJCF sensors in `model_sensors_g1`. force/torque (`sensors_force_air/_contact`; qacc is recovered from the one-step velocity change, Euler with frame_skip 1 only; contacts need `MjmlxBatchedConfig.cfrc_wrench=1`, and accuracy follows the contact solution, e.g. box-plane multi-contact needs #80). Not supported: other camera sensors.

Height scanner / LiDAR: `scripts/mjmlx_sensors.RayCaster` (Isaac Lab `RayCaster` equivalent on `sim.raycast`; grid / lidar patterns, yaw/base/world alignment, `max_distance`), `ray_caster` test vs `mj_ray`.

## Robots in the RL environments

| Robot | Status |
|---|---|
| Unitree Go2 | training env (`mjmlx_go2_env.py`), flat + stairs; `actuator_model="ideal"\|"dc"\|"net"` (`scripts/mjmlx_actuators.py`: Isaac Lab IdealPD/DCMotor/DelayedPD/ActuatorNetMLP equivalents, `ctest -R actuator`); optional terrain curriculum (`terrain_curriculum=True`, per-level stair lanes, Isaac `terrain_levels_vel` criterion, `go2_terrain_curriculum` test); optional `height_scan=True` observation (Isaac Lab Go2 rough height scanner, 187 rays via `RayCaster`, `go2_height_scan` test) |
| Unitree G1 (menagerie, 29 DoF) | training env (`mjmlx_g1_env.py`, flat, Isaac Lab `Isaac-Velocity-Flat-G1-v0`); runs on the non-shared solver path (nv=35), about 4-5K env-steps/s |
| Unitree H1 (menagerie, 19 DoF) | training env (`mjmlx_h1_env.py`, flat, Isaac Lab `Isaac-Velocity-Flat-H1-v0` equivalent; smoke-tested, convergence not verified; `h1_env`) plus the CPU/GPU trajectory test |

## Other

| Feature | Status |
|---|---|
| Camera rendering (RGB + depth), compared against MuJoCo's renderer | Yes (`camera_vs_mujoco`; directional-light shadows (`castshadow`, shadow map + 3x3 PCF) supported, `camera_shadow_vs_mujoco`; spot/point shadows unsupported; translucent geoms (alpha<1) supported: sorted back to front and alpha-blended, `camera_translucent_vs_mujoco`; moving lights and track/trackcom/targetbody(com) lights and cameras supported (`camera_light_vs_mujoco`); shadows use the qpos0 light direction) |
| Differentiable physics (`grad(step)`) | No (`mjmlx_batched_grad_step` is a stub) |
| Inverse dynamics (`mj_inverse`) | Partial | `mjmlx_batched_inverse(sim, qacc_in[B*nv], qfrc_out[B*nv])` / Python `sim.inverse(qacc)`: for the current qpos/qvel and a given qacc returns `qfrc_inverse = M*qacc + qfrc_bias - qfrc_passive` per env, reusing the forward kernel's `qM` and `qfrc_smooth` (no collision/solver kernels run, so ordinary `step` is unaffected). **Free space only on the GPU**: constraint forces (contacts, joint/tendon limits, equality, frictionloss) are not included (`qfrc_constraint` is treated as 0), so it matches `mj_inverse` only for states with no active constraints. CPU mode (`use_gpu=0`) calls `mj_inverse` and includes constraints. Tests: `inverse_gpu_{tendon_arm26,ball_after_arm,humanoid,high_dof}` (random qpos/qvel/qacc vs `mj_inverse`, and the forward->inverse round trip `qfrc_inverse == qfrc_actuator`). The `mj_forward`-style single-env API remains removed |
| Per-env models | Partial | `domain_rand=True` + `set_env_params`: per-env body mass/inertia scale, COM offset, friction scale, actuator output scale; validated against MuJoCo C with the same `mjModel` edits (`test_env_rand`). Not randomised by `set_env_params` (see `MJMLX_DR_*` / `set_env_params_ex` for damping/armature/stiffness/gravity/contact solref/geom size): joint-limit solref/solimp; `invweight0` is not recomputed |

## Measured agreement with MuJoCo C

- Go2, one control step from the same contact state, joint angles: mean 3.6e-5 rad, p95 8e-7 rad. With `max_condim=3` applied to both sides: mean 1.4e-5 rad, p95 5e-7 rad (`scripts/examples/go2/compare_cpu_gpu_go2.py`).
- Long trajectories with contact diverge chaotically; tests bound them per model rather than expecting bitwise agreement. Arms (piper, openarm) match over the whole video; go2/g1 diverge after landing.
- Camera vs MuJoCo's renderer (third person, 16 envs, 128 px): robot silhouette IoU 0.965, depth error 14.9 mm mean / 37.9 mm p95 at the default LOD.
- Known issue (`ctest -L known_issue`): pendulum chain pressed into a plane (`test_robustness --cfg contact`, 10 steps, 8 envs) deviates from MuJoCo C when the Newton solver runs only its default 3 iterations (the cap in `batched.cpp`; the XML says 50). Max qpos error (merged with the plane multi-contact change): nv=7 7.8e-3, nv=16 8.3e-3, nv=32 7.7e-2, nv=33 6.7e-2 rad (limit 5e-3); with `MJMLX_SOLVER_SHARED=0` also nv=8/17 (6.2e-3 / 1.1e-2). Not divergence or nondeterminism: all finite, `dup=0`, B=1 == batched. Passes with `--iters 8` (`robust_full_contact_iters8`; all 4e-4..1.7e-3), so it is solver convergence, not a kernel bug. Repro: `ROBUST_VERBOSE=1 test_robustness --cfg contact --nv 7,16,32,33` vs `... --iters 8`. The older limit / frictionloss / tendon (nv up to 33) known issues no longer reproduce and moved to `robust_full_*`.
- `ctest -L correctness` (sensors, SDF, tendons, humanoid/high-DOF/contact stress), `-L robust` / `robust_full` (nv x constraint sweep), `-L models` (real robots, local only), `-L known_issue` (tracked failures).

## Silent-failure checks

`validate_model()` prints `[mjmlx WARNING]` for loaded features that the batched path does not honour (SITE transmission without sites, SDF geoms (SDF-hfield gives no contacts), `integrator=RK4` with activation states (`na>0`), `cone=elliptic` with condim other than 1/3 (the GPU solver then falls back to pyramidal cones), hfield geoms that can collide with ellipsoid/cylinder/mesh). Treat any such warning as "results are not MuJoCo-equivalent for this feature".
