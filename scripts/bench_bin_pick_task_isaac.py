"""bench_bin_pick_task.py のIsaac Lab版。同じpiper(固定IK軌道)・同じ物体配置(seedと候補位置)で、床に散らばった物体の中から対象を掴んで持ち上げる。

piperはMJCFからUSDに変換して読み込む(衝突形状は指のパッドだけ)。関節は位置制御(kp/kvはMJCFのactuatorと同じ)、重力補償はアームの重力無効で再現する。
Isaac Sim/Labを入れたPythonで実行する(初回はNVIDIA EULAへの同意が必要):
    python scripts/bench_bin_pick_task_isaac.py 30 --envs 24 [--target box] [--layout scatter]
"""

import argparse
import json
import tempfile
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("objects", type=int, help="物体の総数(把持対象1 + 邪魔な物体)")
ap.add_argument("--envs", type=int, default=12)
ap.add_argument("--target", default="box", choices=["box", "sphere", "cylinder", "capsule"])
ap.add_argument("--layout", default="scatter", choices=["scatter", "pile"])
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--pos-iters", type=int, default=16, help="PhysXの位置反復数(掴むのに足りないと滑る)")
ap.add_argument("--debug", action="store_true")
ap.add_argument("--no-robot-collision", action="store_true")
ap.add_argument("--kp-scale", type=float, default=1.0, help="関節ゲイン(kp, kv)の倍率(デバッグ用)")
ap.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import piper_pick_scene as pp  # noqa: E402
import torch  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.asset.importer.mjcf")  # headlessの既定では有効でない
DT = 0.002
N = a.objects
tmp = tempfile.mkdtemp()
xml = str(pp.PIPER_DIR / "piper.xml")  # menagerieのpiper(メッシュ付き)
usd = MjcfConverter(MjcfConverterCfg(asset_path=xml, usd_dir=f"{tmp}/usd", usd_file_name="piper.usda", fix_base=True, force_usd_conversion=True, make_instanceable=False)).usd_path

from pxr import Usd, UsdPhysics  # noqa: E402

_st = Usd.Stage.Open(usd)
for _p in _st.Traverse():  # 変換結果は worldBody と base_link の両方が関節構造の根になっているので、worldBody側を外す(根は固定関節のbase_link)
    if _p.GetName() == "worldBody" and _p.HasAPI(UsdPhysics.ArticulationRootAPI):
        _p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
for _p in list(_st.Traverse()):  # ワールドに固定する関節は複製したenvが全部同じ場所に引っ張られるので消し、Isaac Labのfix_root_linkで各envに固定関節を作る
    if _p.GetName().startswith("rootJoint"):
        _st.RemovePrim(_p.GetPath())
_st.GetRootLayer().Save()
if a.debug:
    for _p in _st.Traverse():
        if _p.GetPath().pathString.count("/") == 3 and _p.HasAPI(UsdPhysics.MassAPI):
            print(
                "USDMASS",
                _p.GetPath(),
                {k: _p.GetAttribute(k).Get() for k in ("physics:mass", "physics:diagonalInertia", "physics:centerOfMass", "physics:principalAxes") if _p.HasAttribute(k)},
                flush=True,
            )
        if _p.GetTypeName() == "PhysicsRevoluteJoint":
            print(
                "USDJOINT",
                _p.GetPath(),
                {k: _p.GetAttribute(k).Get() for k in ("physics:axis", "physics:lowerLimit", "physics:upperLimit", "physics:localPos0", "physics:localRot0", "physics:localPos1", "physics:localRot1")},
                flush=True,
            )
mat = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
rigid = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=a.pos_iters, solver_velocity_iteration_count=1)
col = sim_utils.CollisionPropertiesCfg()
mass = sim_utils.MassPropertiesCfg(mass=0.05)
vis = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.4, 0.3))
KINDS = {
    "box": lambda **k: sim_utils.CuboidCfg(size=(0.04, 0.04, 0.04), **k),
    "sphere": lambda **k: sim_utils.SphereCfg(radius=0.02, **k),
    "cylinder": lambda **k: sim_utils.CylinderCfg(radius=0.02, height=0.06, **k),
    "capsule": lambda **k: sim_utils.CapsuleCfg(radius=0.02, height=0.04, **k),
}
ORDER = ["box", "sphere", "cylinder", "capsule"]  # piper_pick_scene._DISTRACTOR_GEOMSと同じ並び


def obj_cfg(i):
    kind = a.target if i == 0 else ORDER[(i - 1) % 4]
    sp = KINDS[kind](rigid_props=rigid, collision_props=col, mass_props=mass, physics_material=mat, visual_material=vis)
    name = "obj" if i == 0 else f"d{i - 1}"
    return name, RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=sp, init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 1.0, 0.1)))


attrs = dict(obj_cfg(i) for i in range(N))
attrs["ground"] = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(physics_material=mat))
attrs["robot"] = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False) if a.no_robot_collision else None,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=False, solver_position_iteration_count=a.pos_iters, solver_velocity_iteration_count=1),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={f"joint{k + 1}": v for k, v in enumerate(pp.K_HOME)} | {"joint7": pp.K_OPEN, "joint8": -pp.K_OPEN}),
    actuators={
        "arm_big": ImplicitActuatorCfg(joint_names_expr=["joint[1-3]"], stiffness=80.0 * a.kp_scale, damping=5.0 * a.kp_scale, effort_limit_sim=100.0),
        "arm_j4": ImplicitActuatorCfg(joint_names_expr=["joint4"], stiffness=40.0 * a.kp_scale, damping=5.0 * a.kp_scale, effort_limit_sim=100.0),
        "arm_wrist": ImplicitActuatorCfg(joint_names_expr=["joint[5-6]"], stiffness=10.0 * a.kp_scale, damping=1.5 * a.kp_scale, effort_limit_sim=100.0),
        "gripper": ImplicitActuatorCfg(joint_names_expr=["joint[7-8]"], stiffness=40.0 * a.kp_scale, damping=5.0 * a.kp_scale, effort_limit_sim=10.0),
    },
)
SceneCfg = configclass(type("SceneCfg", (InteractiveSceneCfg,), {"__annotations__": {k: object for k in attrs}, **attrs}))

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda:0"))
E = a.envs
scene = InteractiveScene(SceneCfg(num_envs=E, env_spacing=2.0, replicate_physics=True))
sim.reset()
dev = sim.device
robot = scene["robot"]
objs = [scene["obj" if i == 0 else f"d{i - 1}"] for i in range(N)]
jn = robot.joint_names
jidx = [jn.index(f"joint{k + 1}") for k in range(8)]
origins = scene.env_origins  # [E,3]

# 初期配置(MuJoCo側と同じseed・候補位置)
cands = [e % 6 for e in range(E)]
layouts = [pp.sample_layout(N, cands[e], np.random.default_rng(a.seed + e), a.layout) for e in range(E)]
for i, o in enumerate(objs):
    rest = pp.K_OBJ_REST_Z[a.target] if i == 0 else pp.distractor_rest_z(i - 1)
    pose = torch.tensor(np.stack([layouts[e][i] for e in range(E)]), dtype=torch.float32, device=dev)
    pose[:, 2] += rest + 0.003
    pose[:, :3] += origins
    o.write_root_pose_to_sim(pose)
    o.write_root_velocity_to_sim(torch.zeros(E, 6, device=dev))
home = torch.zeros(E, 8, device=dev)
home[:, jidx[:6]] = torch.tensor(pp.K_HOME, dtype=torch.float32, device=dev)
home[:, jidx[6]], home[:, jidx[7]] = pp.K_OPEN, -pp.K_OPEN
robot.write_joint_state_to_sim(home, torch.zeros_like(home))
robot.set_joint_position_target(home)
scene.write_data_to_sim()
nsettle, npick = int(a.settle / DT), int(pp.K_TOTAL / DT)
table = torch.tensor(np.stack([[pp.ctrl_at(c, i * DT) for i in range(npick)] for c in range(6)]), dtype=torch.float32, device=dev)  # [6,npick,7]
cand_t = torch.tensor(cands, device=dev)


def step():
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(DT)


if a.debug:
    print(
        "DEBUG before",
        robot.data.joint_pos[0].cpu().numpy().round(3),
        "default",
        robot.data.default_joint_pos[0].cpu().numpy().round(3),
        "lim",
        robot.data.soft_joint_pos_limits[0].cpu().numpy().round(2).tolist(),
        flush=True,
    )
t0 = time.time()
for k in range(nsettle):
    step()
    if a.debug and k in (0, 1, 5, 20, 100):
        print(
            "DEBUG root",
            robot.data.root_pos_w[0].cpu().numpy().round(3),
            "link7",
            robot.data.body_pos_w[0, 7].cpu().numpy().round(3),
            "link1",
            robot.data.body_pos_w[0, 1].cpu().numpy().round(3),
            flush=True,
        )
        print("DEBUG step", k, "jp", robot.data.joint_pos[0].cpu().numpy().round(3), "mass", robot.root_physx_view.get_masses()[0].numpy().round(4), flush=True)
torch.cuda.synchronize()
t_settle = time.time() - t0
settled = torch.stack([o.data.root_pos_w[:, :2] - origins[:, :2] for o in objs], 1)  # [E,N,2]
t1 = time.time()
for i in range(npick):
    u = table[cand_t, i]  # [E,7]
    tgt = torch.zeros(E, 8, device=dev)
    tgt[:, jidx[:6]] = u[:, :6]
    tgt[:, jidx[6]], tgt[:, jidx[7]] = u[:, 6], -u[:, 6]
    robot.set_joint_position_target(tgt)
    step()
torch.cuda.synchronize()
t_pick = time.time() - t1

# 判定(MuJoCo側と同じ基準): TCPはlink7のローカル(0,-0.03,0)
b7 = robot.body_names.index("link7")
p7, q7 = robot.data.body_pos_w[:, b7], robot.data.body_quat_w[:, b7]
w, x, y, z = q7.unbind(-1)
v = torch.tensor([0.0, -0.03, 0.0], device=dev)
R_v = torch.stack(
    [
        (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
        2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
        2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2],
    ],
    -1,
)
tcp = p7 + R_v
po = objs[0].data.root_pos_w
rise = po[:, 2] - pp.K_OBJ_REST_Z[a.target]
ok = (rise > 0.06) & (torch.hypot(po[:, 0] - tcp[:, 0], po[:, 1] - tcp[:, 1]) < 0.03) & ((po[:, 2] - tcp[:, 2]).abs() < 0.04)
end = torch.stack([o.data.root_pos_w[:, :2] - origins[:, :2] for o in objs], 1)
moved = ((end[:, 1:] - settled[:, 1:]).norm(dim=2) > 0.02).sum(1).float()
if a.debug:
    jp = robot.data.joint_pos[0].cpu().numpy()
    print(
        "DEBUG tcp",
        tcp[0].cpu().numpy().round(3),
        "obj",
        po[0].cpu().numpy().round(3),
        "origin",
        origins[0].cpu().numpy(),
        "joint_pos",
        jp.round(3),
        "names",
        jn,
        "target",
        tgt[0].cpu().numpy().round(3),
        flush=True,
    )
cn = cand_t.cpu().numpy()
out = dict(
    backend="isaac",
    objects=N,
    envs=E,
    layout=a.layout,
    target=a.target,
    success=int(ok.sum()),
    cases=E,
    per_cand=[int(ok.cpu().numpy()[cn == c].sum()) for c in range(6)],
    rise_mean=float(rise.mean()),
    moved_distractors_mean=float(moved.mean()),
    settle_s=t_settle,
    pick_s=t_pick,
    pick_env_steps_per_s=E * npick / t_pick,
    finite=bool(torch.isfinite(po).all()),
)
print("RESULT " + json.dumps(out), flush=True)
import os  # noqa: E402

os._exit(0)
