# Architecture

Design notes for MuJoCo-MLX-Cpp: how the batched GPU simulation is structured and why. Read this before changing the pipeline. Benchmark numbers live in [README](README.md#detailed-performance-log) and the [README](README.md); feature coverage in [CONFORMANCE.md](CONFORMANCE.md).

## Scope

- **GPU backend: Vulkan only.** Tensors and kernels run on [`extern/mlx_vulkan`](https://github.com/20niship/mlx_vulkan) (MKX, an MLX-style API on Vulkan compute; GLSL kernels via `mkx::fast`). The earlier Metal/MLX backend was removed (#30).
- **Batched only.** The single-env pipeline (`mjmlx_step`, `mjmlx_forward`, scalar RK4/implicit, ...) was removed, and the `mjmlx_step/forward/step1/step2/kinematics/rne_post_constraint/grad_step` declarations are gone from `mjmlx.h`. `mjb_step` etc. on an MLX-backend `MjbData` only print an error to stderr. Everything runs through `mjmlx_batched_*` / `mjb_batched_*`. A batch of 1 is valid.
- **float32 on the GPU**, compared against MuJoCo C (float64) in tests.
- `src/collision.cpp` is a leftover of the removed single-env pipeline and is **not built** (see `MJMLX_SOURCES` in `CMakeLists.txt`). The other leftovers (`smooth.cpp`, `solver.cpp`, `constraint.cpp`, `passive.cpp`, `scan.cpp`) were deleted.

## Components

```
libmjb  (src/mjb.cpp)      unified C API: MJB_BACKEND_CPU -> MuJoCo C with a thread pool over mjData*
   |                                      MJB_BACKEND_GPU -> libmjmlx (the GPU engine; the library name is historical; MJB_BACKEND_MLX is a deprecated alias)
libmjmlx
   io.cpp                  MJCF (via MuJoCo C mjModel) -> internal Model + ModelCache, load-time options
   batched.cpp             builds the step: kernels, buffers, per-step dispatch order, packed read-back
   compat/mkx_kernels/     GLSL kernel generators: kinematics, forward, collision, solver, tendon, euler
   smooth_vmap / constraint_vmap / solver_vmap / forward_vmap.cpp
                           array-op (non-kernel) versions of the same stages: fallback path and model-cache construction
   sensor.cpp              <sensor> evaluation from step outputs
   camera.cpp              Vulkan renderer (graphics queue), CUDA interop
python/                    nanobind: rl_bindings.cpp (numpy-facing, used by training), bindings.cpp
```

## One simulation substep

All N environments are processed by each dispatch; a kernel thread (or workgroup) is assigned to an env. There is no host synchronisation inside a substep; the host only reads results once per control step.

```
qpos, qvel
  |  kinematics kernel      xpos/xquat/xmat/geom poses (topology baked into the shader as constants)
  |  forward kernel         com_pos, CRB mass matrix, com_vel, passive, actuation, RNE -> qfrc_smooth   (SoA scratch)
  |  tendon kernel          fixed + spatial tendon length / Jacobian (when the model has tendons)
  |  collision kernel       broadphase-free fixed pair table baked into the shader -> contacts
  |  solver kernel          constraint rows + Newton solve, one workgroup per env
  |  cfrc_ext pack          contact normal force -> per-body external force
  |  euler kernel           integrate qvel/qpos directly from the solver's qacc
  v
qpos', qvel'  (+ pack kernel: gathers what the env reads into one buffer, one transfer)
```

`env.step(ctrl, n)` runs `n` substeps per control step (Go2: dt 0.005 x 4) with a single ctrl upload.

### Kernels

- **Kinematics / forward**: one thread per env; scratch outputs are SoA (`array[k * NBATCH + env]`) so neighbouring threads touch neighbouring addresses. This alone was a 6-10x win. Thread-group widths are tuned per kernel (`MJMLX_TG_KIN/FWD/COLL`).
- **Collision**: the geom-pair table (after `contype/conaffinity/exclude/parent-child` filtering) is baked into the shader source. Pair types: analytic plane contacts, analytic sphere/capsule-box, generic GJK/EPA over a per-type support function (sphere, capsule, ellipsoid, cylinder, box, mesh), SDF-SDF/SDF-mesh via a voxel grid and gradient descent. Heightfield contacts are not implemented in the batched kernel.
- **Solver** (`solver.hpp`, ~60-75% of GPU time): one workgroup per env (18 threads for small models). Contact rows are built in parallel (thread = contact) into pyramidal friction rows (condim 3/4/6), or for `cone="elliptic"` (condim 1/3 only; otherwise pyramidal fallback) into 3 rows per contact (normal + 2 tangents) with a per-contact cone cost / force / 3x3 Hessian (`cone_fh`, generated only for elliptic models via `make_solver_kernel(..., elliptic)` so pyramidal models keep the same GLSL; the Hessian blocks are added to the Cholesky / CG product and the line search adds the cone cost and derivative); then Newton with an exact line search. The Newton direction is a Cholesky solve in shared memory (`MJMLX_SOLVER_CG=1` restores the old CG). Rows: equalities are not supported; DOF friction loss, joint limits, tendon limits/friction loss, contacts. Early exits: gradient tolerance (`MJMLX_GTOL`), Newton decrease (`MJMLX_NTOL`), line-search derivative tolerance (`MJMLX_LSTOL`).
- **Euler**: integrates directly from the solver's `qacc` (`MJMLX_EULER_EXACT=1` re-solves the mass matrix as before). Implicit/implicitfast damping is folded into the same mechanism as joint damping; **RK4** (`integrator="RK4"`, `make_rk4_step` in `batched.cpp`) runs the kin->forward->collision->solver kernel sequence four times on intermediate states (each stage returns `qacc`), then advances `qpos`/`qvel` with the `A`/`B` weights in one `rk4_advance` kernel (quaternions via `mj_integratePos`); it is chosen when the step function is built, so other integrators are unchanged. Activation (`na>0`) is still advanced once per step.
- **Camera**: separate Vulkan graphics pipeline, built only on `create_camera`.

### Shared memory and its limits

For `nv <= 32` the solver keeps its constraint matrices in workgroup shared memory (`MJMLX_SOLVER_SHARED=0` disables). To fit, the number of constraint rows per env is capped at **72** (`MJMLX_MAX_EFC`, default 256 for larger models); contacts beyond the cap are dropped. Go2 is fine. Occupancy is the dominant factor: adding shared memory reduces concurrent workgroups and runtime grows almost proportionally, so shrinking the footprint is the lever that works.

Subtle pitfall: per-thread early-exit decisions must be uniform across the workgroup or barriers diverge. Models with tendon constraint rows therefore skip the per-thread line-search early exit (it diverged on lavapipe and blew up `qvel`).

## Per-env domain randomization

`MjmlxBatchedConfig::domain_rand` is a bit mask (`MJMLX_DR_*`; `1` = the original mass/COM/friction/gain set). It allocates an `EnvRand` (host AoS vectors plus SoA GPU buffers `mass_a`, `com_a`, `fric_a`, `gain_a`) and compiles the forward and solver kernels with `rand=true`, which only adds buffer reads: `MSC(b)` (mass/inertia scale), `XIP(b,k)` (xipos plus `xmat * com_delta`, so the kinematics kernel and its shared `body_ipos` stay untouched), `GSC(a)` (actuator output scale) in `forward.hpp`, and `FSC` (friction scale applied to the pair friction in `pair_props`) in `solver.hpp`. The extra bits add the same kind of per-item buffers and macros (`DSC/ASC/KSC` per-dof damping/armature/stiffness scale and `GRV` gravity in `forward.hpp`, `damp_scale` in the Euler kernels, `con_sr` contact solref/solimp and `body_iw`+`mass_scale` for the invweight approximation in `solver.hpp`), each only when its bit is set; `mjmlx_batched_set_env_params_ex` sets them. With the bit off the macros expand to `1.0f` / the plain `xipos` read, so the default path computes the same values. `mjmlx_batched_set_env_params` updates the host vectors for the given envs and re-uploads the full transposed buffers (about 1 MB at 16384 envs for Go2); the step graph reads `ctx->er` each step, so changes apply from the next step.

## Host side

- **Zero host evaluation inside the substep graph**: no `eval()` / `.data<>()` in the per-step path; model constants live in `ModelCache`, built once at load time (`init_cache`, where eval is allowed). Avoid `mx::zeros` for large per-substep buffers: host-side zero fill was most of the graph build time (~250 us/substep); the contact-free path no longer allocates a `cfrc_ext` zero array.
- **Packed read-back**: the env declares what it reads (`mjmlx_batched_set_pack_spec`); a kernel gathers qpos/qvel/contact force/torque statistics into one buffer, so each control step costs one device-to-host transfer (`read_pack_into` writes straight into a pinned buffer). `mlx_vulkan` allocates VRAM (device-local) and uses `HOST_CACHED` staging for read-back; non-cached staging reads ran at ~200 MB/s.
- **Observation / reward on the training device**: `MjmlxGo2Env.step` computes observation, reward and termination in torch on `device` (fused with `torch.compile` on CUDA; `MJMLX_ENV_COMPILE=0` disables). Only physics I/O and random resets stay on the host.
- **GPU clocks matter**: with no CUDA context the GPU idles near 550 MHz under pure Vulkan compute, while torch activity pulls it to 1140-1840 MHz. Always benchmark with `device=cuda` as in training.

## Load-time model options

`MjmlxModelOptions { self_collision, max_condim }` rewrite the in-memory `mjModel` before compilation, only for geoms of articulated bodies (static terrain is untouched). Default is exact MuJoCo behaviour. `self_collision=0` sets robot geom `conaffinity` to 0 (so robot geoms must have `contype != 0`); `max_condim=3` removes torsional/rolling friction. Pass the same options to the CPU reference when comparing.

## Camera pipeline

- One `vkCmdDrawIndexedIndirect` draws all envs x cameras x geoms. A compute pass performs frustum-sphere culling and LOD selection per (env, cam, geom); LOD meshes are vertex-clustered to 1/4, 1/16, 1/64. `MJMLX_CAM_LOD_K` scales the LOD threshold (default 16 below 128 px height, 4 at >= 128 px; 0 disables).
- A compute `pack` pass reorders the tile atlas into `(env, cam, H, W)` (a `vkCmdCopyImageToBuffer` version cost ~4 ms at 4096 envs).
- On Linux with `VK_KHR_external_memory_fd` the buffers are exported and imported by CUDA (`scripts/mjmlx_camera_cuda.py`), so RGB/depth are CUDA tensors with no CPU copy. Sync is `vkQueueWaitIdle`, not a cross-API semaphore.
- Physics and rendering share one `VkQueue` and both are GPU-bound, so an async pipeline would only hide the render share (2 of 11 ms for front 64 px) at the cost of observation lag; not implemented. Re-running kinematics before rendering costs 0.2-0.3 ms at 4096 envs, so reusing physics outputs was also dropped.
- The camera Vulkan device is injected into mkx at model load (`MJMLX_CAMERA_DEVICE=0` disables). `MJMLX_BUILD_CAMERA=OFF` swaps in `camera_stub.cpp`.
- Spatial tendons are drawn as cylinders from per-(env, tendon) paths computed on the GPU.
- Lights and cameras follow `mj_camlight` (fixed/track/trackcom/targetbody/targetbodycom) per env and frame: a compute pass writes `light_pos/dir` per (env, light) from body `xpos/xmat`, and `subtree_com` is rebuilt in the shader from a static (body, mass, ipos) table (`comtab`). Models whose lights sit on the world body in fixed mode (and have no trackcom camera) build the shader without `DYN_LIGHTS`/`HAS_COM`, so they keep the old static-light path. Spot cones and attenuation are not modelled (every light is a point/directional light).
- Shadows: only for active directional lights with `castshadow` (spot/point lights are lit but cast no shadow). Only such models build the extra pieces (`SHADOWS` define, shadow pipeline, atlas): a depth-only pass renders every real geom (LOD0, tendons excluded) per (env, shadow light) tile of an atlas, in an orthographic frame covering `stat.center` +/- `stat.extent * shadowclip`; the atlas is copied to a storage buffer and the main fragment shader does 3x3 PCF with a world-space bias and a normal offset, only on diffuse/specular. The tile edge is `shadowsize` capped at 1024 and shrunk to fit a ~512 MB budget / device limits (shadows are disabled with a message if even 128 px does not fit). The light direction is the one at qpos0. `MJMLX_CAM_SHADOWS=0` turns shadows off. Fixed cost is about 2 ms (16 envs) to 7 ms (256 envs) per render, models without shadow lights pay nothing.
- Translucent geoms (`geom_rgba` alpha < 1, real geoms only; tendons stay opaque) are moved behind the opaque ones in the geom table. Only models that have any build the extra pieces (`ntr > 0`): a per-(env, cam) compute sort by camera depth (far first) that writes a second indirect-draw block, then two blended draws after the opaque draw (back faces, then front faces, as MuJoCo does) with depth write off. The linear depth image takes the nearest surface including translucent ones (MIN blend), like MuJoCo's depth buffer. Models without translucent geoms use exactly the old pipeline and draw call count.

## Sensors

`src/sensor.cpp`, batched only. Computed on demand from the step outputs (xpos/xquat/cvel/subtree_com/qpos/qvel) outside the compiled step, so models without `<sensor>` pay nothing. Values correspond to the state at the start of the last step (same as `d->sensordata` after `mj_step`). Supported: gyro/accelerometer/velocimeter/magnetometer, frame* (including `reftype`/`refid`: values relative to a site/body/geom/camera frame), joint*/ball*, actuatorpos/vel, subtreecom, **touch** (normal force of contacts inside the site volume; the step exports the contact arrays `con_data/con_cnt/con_fn` only when a touch sensor exists), **rangefinder** (host ray cast along the site z-axis against plane/sphere/capsule/cylinder/box/ellipsoid geoms; disabled for models with mesh/hfield/SDF geoms), **camprojection** (fixed cameras only) (22 types; see `src/sensor.cpp`). **force/torque**: `cfrc_int` is built on the host with MuJoCo's own RNE (`mj_rnePostConstraint` with no contacts, `qacc` = one-step velocity change with the implicit-damping undone) minus the subtree sum of the GPU `cfrc_ext` (needs `cfrc_wrench=1` for friction/torque), then `mju_transformSpatial` to the site; only evaluated when such a sensor exists. `scripts/mjmlx_sensors.py` mirrors Isaac Lab's Imu / ContactSensor layout.

## Raycast

`mjmlx_batched_raycast` / `sim.raycast(pnt, vec, bodyexclude=-1, geomgroup=None, flg_static=True)` is `mj_ray` for every env at once: one GPU dispatch, one thread per (env, ray), `(dist, geomid)` of shape `(B, nray)` (`-1` for a miss). Geom poses come from the kinematics kernel re-run on the current `qpos` (the same path as the camera renderer), so a call right after `step` sees the latest poses. Supported: plane (front face only, finite when its size is non-zero), sphere, capsule, ellipsoid, cylinder, box. Mesh, hfield and sdf geoms are skipped. `vec` should be a unit vector (distances are in units of `|vec|`). `pnt`/`vec` go in from the host and the results come back to the host (4096 envs x 100 rays: about 23 ms, mostly the transfers); keeping them on the GPU is future work. `scripts/mjmlx_sensors.py` has an Isaac Lab `RayCaster` equivalent on top (`RayCaster` with `grid_pattern` for height scan, `lidar_pattern` for LiDAR; `alignment` yaw/base/world, `max_distance`; body pose from `sim.xpos()`/`sim.xquat()`, so one physics step behind); `tests/test_ray_caster.py` checks it against `mj_ray`. `tests/test_raycast.py` compares every ray with `mj_ray`.

## Testing strategy

The GPU engine is checked against MuJoCo C by running both on the same model and comparing trajectories (`test_gpu_vs_cpu`, tolerances per model), plus targeted primitives (`test_batched_collision_primitives`), sensors, SDF, camera vs MuJoCo's renderer, and a robustness sweep (`test_robustness`) over `nv` x {free, limit, contact, tendon, frictionloss}: divergence, env-to-env mismatch, dependence on batch size/position, repeatability. CI uses lavapipe (software Vulkan), so tests there are a subset; real-GPU-only tests carry labels (`models`, `known_issue`). `ctest -L correctness|robust|robust_full|models|known_issue`.

## Known issues and future work

- Not in the batched path: equality constraints, actuator activation dynamics (FILTER/INTEGRATOR/MUSCLE), heightfield contacts, inverse dynamics, islands/noslip/sleep, differentiable physics (`mjmlx_batched_grad_step` is a stub).
- Constraint rows capped at 72/env on the shared-memory solver path.
- `robust_known_issue_*` tests track configurations that still disagree with MuJoCo C.
- Performance headroom (see [README](README.md#detailed-performance-log)): solver shared-memory instruction count (32 threads/env instead of 18, sparse unit rows for friction loss/limits), host graph build, third-person camera vertex stage (meshlet culling, back-face culling, Hi-Z).
- Camera interop is Linux/CUDA only; macOS (MoltenVK) is unverified.
