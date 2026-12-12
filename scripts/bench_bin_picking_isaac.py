"""Isaac Lab (PhysX GPU)でばら積みシーン(箱+N個の物体、アームなし)のスループットを測る。bench_bin_picking.pyのIsaac版。

Isaac Sim/Labを入れた環境のpythonで実行する(初回はNVIDIA EULAへの同意が必要)。
    python scripts/bench_bin_picking_isaac.py 30 --envs 256 --mesh [--nosleep]
"""

import argparse
import json
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--envs", type=int, default=1)
ap.add_argument("--mesh", action="store_true", help="半数を凸包meshにする(MuJoCo側のprim,mesh相当)")
ap.add_argument("--nosleep", action="store_true", help="PhysXのsleepを無効化")
ap.add_argument("--settle", type=int, default=150)
ap.add_argument("--steps", type=int, default=100)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

PRIMS = [
    lambda **k: sim_utils.CuboidCfg(size=(0.04, 0.03, 0.024), **k),
    lambda **k: sim_utils.SphereCfg(radius=0.018, **k),
    lambda **k: sim_utils.CapsuleCfg(radius=0.012, height=0.024, **k),
    lambda **k: sim_utils.CylinderCfg(radius=0.016, height=0.03, **k),
]
rigid = sim_utils.RigidBodyPropertiesCfg(sleep_threshold=0.0) if a.nosleep else sim_utils.RigidBodyPropertiesCfg()
col = sim_utils.CollisionPropertiesCfg()
mass = sim_utils.MassPropertiesCfg(density=1000.0)
vis = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.3, 0.2))


def obj(i):
    if a.mesh and i % 2 == 1:  # 凸包mesh
        sp = sim_utils.MeshCuboidCfg(
            size=(0.04, 0.03, 0.022),
            rigid_props=rigid,
            collision_props=col,
            mass_props=mass,
            visual_material=vis,
            physics_material=None,
        )
    else:
        sp = PRIMS[(i // (2 if a.mesh else 1)) % 4](rigid_props=rigid, collision_props=col, mass_props=mass, visual_material=vis)
    x, y, z = -0.075 + 0.05 * (i % 4) + 0.003 * (i % 3), -0.075 + 0.05 * (i // 4 % 4), 0.04 + 0.05 * (i // 16)
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/obj{i}", spawn=sp, init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3 + x, y, z)))


def wall(name, pos, size):
    return AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=sim_utils.CuboidCfg(size=size, collision_props=col, visual_material=vis), init_state=AssetBaseCfg.InitialStateCfg(pos=pos))


attrs = {f"obj{i}": obj(i) for i in range(a.n)}
for k, (p, s) in enumerate([((0.19, 0, 0.06), (0.01, 0.24, 0.12)), ((0.41, 0, 0.06), (0.01, 0.24, 0.12)), ((0.3, 0.115, 0.06), (0.21, 0.01, 0.12)), ((0.3, -0.115, 0.06), (0.21, 0.01, 0.12))]):
    attrs[f"wall{k}"] = wall(f"wall{k}", p, s)
attrs["ground"] = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
SceneCfg = configclass(type("SceneCfg", (InteractiveSceneCfg,), {"__annotations__": {k: object for k in attrs}, **attrs}))

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.002, device="cuda:0"))
scene = InteractiveScene(SceneCfg(num_envs=a.envs, env_spacing=1.0, replicate_physics=True))
sim.reset()
objs = [scene[f"obj{i}"] for i in range(a.n)]


def step(k):
    for _ in range(k):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(0.002)
    torch.cuda.synchronize()


step(a.settle)
t = time.time()
step(a.steps)
dt = time.time() - t
z = torch.stack([o.data.root_pos_w[:, 2] for o in objs], 1)
pos = torch.stack([o.data.root_pos_w for o in objs], 1)
print(
    "RESULT "
    + json.dumps(
        dict(objects=a.n, envs=a.envs, mesh=a.mesh, nosleep=a.nosleep, env_steps_per_s=a.steps * a.envs / dt, fell_per_env=float((z < -0.01).sum() / a.envs), finite=bool(torch.isfinite(pos).all()))
    ),
    flush=True,
)
import os

os._exit(0)
