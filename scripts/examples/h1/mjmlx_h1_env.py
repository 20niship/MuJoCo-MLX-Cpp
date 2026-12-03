"""Unitree H1の平地速度追従タスク(Isaac Lab v2.3.2 `Isaac-Velocity-Flat-H1-v0` 相当)。構成はmjmlx_g1_env.py(G1)に倣う。

出典cfg: config/h1/{rough,flat}_env_cfg.py, agents/rsl_rl_ppo_cfg.py(H1FlatPPORunnerCfg), isaaclab_assets H1_CFG。
"""

from __future__ import annotations

import math
import os
import re
import sys

import numpy as np
import torch
import vkmujoco
from rsl_rl.env import VecEnv
from tensordict import TensorDict

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE)), os.path.join(os.path.dirname(_HERE), "g1")]

from common import _projected_gravity_t, _quat_rotate_inverse_t, _yaw_to_quat  # noqa: E402
from mjmlx_g1_env import _rotate, _wrap_to_pi, _yaw_frame_vel, _yaw_from_quat  # noqa: E402  (G1と同じ純粋関数)

PHYSICS_DT = 0.005  # velocity_env_cfg: sim.dt=0.005, decimation=4
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
EPISODE_LENGTH_S = 20.0
MAX_EPISODE_STEPS = int(EPISODE_LENGTH_S / CONTROL_DT)
SOLVER_ITERATIONS = 16
ACTION_SCALE = 0.5  # JointPositionActionCfg(scale=0.5, use_default_offset=True)。H1は上書きしない
CONTACT_FORCE_THRESHOLD = 1.0
CMD_RESAMPLE_STEPS = int(10.0 / CONTROL_DT)
REL_STANDING_ENVS = 0.02
HEADING_STIFFNESS = 0.5
CMD_RANGES = dict(lin_vel_x=(0.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0))  # H1RoughEnvCfg(flatも同じ): vyは0
OBS_NOISE = dict(lin_vel=0.1, ang_vel=0.2, gravity=0.05, joint_pos=0.01, joint_vel=1.5)  # G1と同じ(velocity_env_cfgのUnoise)

# H1Rewards + H1RoughEnvCfg + H1FlatEnvCfgの上書き。Isaac LabのRewardManagerはweight*func*step_dtを返すので、stepでCONTROL_DTを掛ける
W = dict(
    termination=-200.0,
    track_lin=1.0,
    track_ang=1.0,
    lin_vel_z=0.0,  # H1Rewards: lin_vel_z_l2 = None
    ang_vel_xy=-0.05,
    dof_torques=0.0,  # H1RoughEnvCfg: dof_torques_l2.weight = 0.0(ログ用に計算だけする)
    dof_acc=-1.25e-7,  # 全関節(RewardsCfgの既定)
    action_rate=-0.005,
    feet_air_time=1.0,  # H1FlatEnvCfg: weight 1.0, threshold 0.6(roughは0.25 / 0.4)
    feet_slide=-0.25,
    flat_orientation=-1.0,
    dof_pos_limits=-1.0,  # 足首のみ
    joint_deviation_hip=-0.2,
    joint_deviation_arms=-0.2,
    joint_deviation_torso=-0.1,
)
TRACK_STD = 0.5
FEET_AIR_THRESHOLD = 0.6
SOFT_LIMIT_FACTOR = 0.9  # H1_CFG.soft_joint_pos_limit_factor

# menagerieのh1.xmlの関節順(アクチュエータ順と同じ、19関節)
JOINTS = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
    "torso",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
]
NJ = len(JOINTS)


def _gains(j: str) -> tuple[float, float, float]:
    """H1_CFG.actuators(legs/feet/arms)の(stiffness, damping, effort_limit_sim)。"""
    if "ankle" in j:
        return 20.0, 4.0, 100.0
    if "hip_pitch" in j or "knee" in j or j == "torso":
        return 200.0, 5.0, 300.0
    if "hip" in j:
        return 150.0, 5.0, 300.0
    return 40.0, 10.0, 300.0  # shoulder/elbow(arms)


_G = [_gains(j) for j in JOINTS]
KP, KV, EFFORT = (np.array([g[i] for g in _G], dtype=np.float32) for i in range(3))
# H1_CFG.init_state.joint_pos(正規表現で他は0)
_DEFAULT = {"hip_pitch": -0.28, "knee": 0.79, "ankle": -0.52, "shoulder_pitch": 0.28, "elbow": 0.52}
DEFAULT_JOINT_POS = np.array([next((v for k, v in _DEFAULT.items() if j.endswith(k)), 0.0) for j in JOINTS], dtype=np.float32)

_idx = lambda pred: np.array([i for i, j in enumerate(JOINTS) if pred(j)], dtype=np.int64)
G_ACC = np.arange(NJ)
G_TORQUE = np.arange(NJ)
G_LIMIT = _idx(lambda j: "ankle" in j)
G_HIP = _idx(lambda j: "hip_yaw" in j or "hip_roll" in j)
G_ARMS = _idx(lambda j: "shoulder" in j or "elbow" in j)
G_TORSO = _idx(lambda j: j == "torso")

KEEP_COLLISION_GEOMS = {"head", "helmet", "torso", "hip"}  # torso_link上のgeom(終了判定)。他のclass="collision"はH1_MINIMAL_CFG相当に切る(足のcapsuleは常に残る)
TERMINATION_BODY = "torso_link"
FOOT_BODIES = ("left_ankle_link", "right_ankle_link")


def _h1_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "benchmarks", "models", "external", "mujoco_menagerie", "unitree_h1"))


def h1_available() -> bool:
    return os.path.exists(os.path.join(_h1_dir(), "h1.xml"))


def build_h1_xml(out_path: str, floor_friction: float = 0.8, kp: np.ndarray = KP, kv: np.ndarray = KV) -> None:
    """menagerieのh1.xml(torqueモータ)を学習用に書き換えて保存する(元ファイルは変えない): positionアクチュエータ化、timestep/implicitfast、床の追加。"""
    d = _h1_dir()
    with open(os.path.join(d, "h1.xml")) as f:
        xml = f.read()
    xml = xml.replace('meshdir="assets"', f'meshdir="{os.path.join(d, "assets")}"')
    xml = xml.replace("<statistic", f'<option timestep="{PHYSICS_DT}" integrator="implicitfast"/>\n\n  <statistic', 1)

    def collision(m: re.Match) -> str:
        g = m.group(0)
        name = re.search(r'name="([^"]+)"', g)
        return g if name and name.group(1) in KEEP_COLLISION_GEOMS else g.replace("<geom ", '<geom contype="0" conaffinity="0" ', 1)

    xml = re.sub(r'<geom\b[^>]*class="collision"[^>]*/>', collision, xml)
    act = "\n".join(f'    <position class="h1" name="{j}" joint="{j}" kp="{kp[i]:g}" kv="{kv[i]:g}" forcerange="-{EFFORT[i]:g} {EFFORT[i]:g}"/>' for i, j in enumerate(JOINTS))
    xml = re.sub(r"<actuator>.*?</actuator>", f"<actuator>\n{act}\n  </actuator>", xml, flags=re.S)
    sens = "\n".join(f'    <framelinvel name="{b}_linvel" objtype="body" objname="{b}"/>' for b in FOOT_BODIES)  # feet_slideの足速度
    xml = xml.replace("</mujoco>", f"  <sensor>\n{sens}\n  </sensor>\n</mujoco>")
    xml = xml.replace("</worldbody>", f'  <geom name="floor" type="plane" size="0 0 0.05" friction="{floor_friction} 0.005 0.0001"/>\n  </worldbody>', 1)
    with open(out_path, "w") as f:
        f.write(xml)


TERM_NAMES = [
    "termination",
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "lin_vel_z_l2",
    "ang_vel_xy_l2",
    "dof_torques_l2",
    "dof_acc_l2",
    "action_rate_l2",
    "feet_air_time",
    "feet_slide",
    "flat_orientation_l2",
    "dof_pos_limits",
    "joint_deviation_hip",
    "joint_deviation_arms",
    "joint_deviation_torso",
]
METRIC_NAMES = [f"Reward/{k}" for k in TERM_NAMES] + [
    "Metrics/lin_vel_error",
    "Metrics/ang_vel_error",
    "Metrics/cmd_speed",
    "Metrics/base_height",
    "Metrics/base_tilt",
    "Metrics/joint_pos_dev",
    "Metrics/foot_contact_frac",
    "Termination/base_contact",
    "Termination/blew_up",
    "Termination/time_out",
]


class MjmlxH1Env(VecEnv):
    def __init__(
        self,
        num_envs: int,
        use_gpu: bool = True,
        seed: int | None = None,
        device: str = "cpu",
        generated_xml_path: str = "/tmp/h1_flat_generated.xml",
        self_collision: bool = False,  # H1_CFG: enabled_self_collisions=False
        max_condim: int = 0,
        obs_noise: bool = True,
        solver_iterations: int = SOLVER_ITERATIONS,
    ):
        import mujoco

        self._w = W
        build_h1_xml(generated_xml_path)
        mjm = mujoco.MjModel.from_xml_path(generated_xml_path)
        assert mjm.nu == NJ and mjm.nq == 7 + NJ
        assert [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, 1 + i) for i in range(NJ)] == JOINTS
        rng_ = mjm.jnt_range[1 : 1 + NJ].astype(np.float32)
        self._joint_lo, self._joint_hi = rng_[:, 0], rng_[:, 1]
        bid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, n)
        self._torso_id, self._foot_ids = bid(TERMINATION_BODY), [bid(b) for b in FOOT_BODIES]
        # 初期の高さ: 既定姿勢で足のcapsuleの最下点が床に触れる高さ + 余裕(Isaac LabのH1_CFGはz=1.05)
        d = mujoco.MjData(mjm)
        d.qpos[2], d.qpos[3] = 0.0, 1.0
        d.qpos[7 : 7 + NJ] = DEFAULT_JOINT_POS
        mujoco.mj_forward(mjm, d)
        lows = []
        for g in range(mjm.ngeom):
            if mjm.geom_bodyid[g] in self._foot_ids and mjm.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                half_z = abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * mjm.geom_size[g, 1]  # 軸(局所z)の鉛直成分
                lows.append(d.geom_xpos[g, 2] - half_z - mjm.geom_size[g, 0])
        self.init_height = float(-min(lows) + 0.02)

        self._model = vkmujoco.load_model(generated_xml_path, self_collision=self_collision, max_condim=max_condim)
        self._sim = vkmujoco.create_batched(self._model, num_envs, frame_skip=1, use_gpu=use_gpu, solver_iterations=solver_iterations)
        self.nq, self.nv, self.nu = self._model.nq, self._model.nv, self._model.nu
        assert (self.nq, self.nv, self.nu) == (7 + NJ, 6 + NJ, NJ)
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, NJ, MAX_EPISODE_STEPS
        self.device = device
        self.obs_noise = obs_noise
        self.cfg = {"task": "h1_flat_velocity", "control_dt": CONTROL_DT, "max_episode_steps": MAX_EPISODE_STEPS}

        self._pack = None
        try:  # 毎step読む値(qpos/qvel/torso・足の接触力ノルム)をGPUで1つに詰めて1回で転送する(CPU実行では使えない)
            self._pack = self._sim.set_pack_spec(np.array([self._torso_id, *self._foot_ids], dtype=np.int32), 6, NJ)
        except RuntimeError:
            pass
        if self._pack is not None:
            self._pk_pin = torch.empty((num_envs, self._pack), dtype=torch.float32, pin_memory=torch.cuda.is_available())
            self._pk_np = self._pk_pin.numpy()

        self._rng = np.random.default_rng(seed)
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(0 if seed is None else seed)
        dev = device
        t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)
        self._default_pos, self._kp, self._kv = t(DEFAULT_JOINT_POS), t(KP), t(KV)
        self._lo, self._hi = t(self._joint_lo), t(self._joint_hi)
        mid, half = 0.5 * (self._lo + self._hi), 0.5 * (self._hi - self._lo) * SOFT_LIMIT_FACTOR
        self._soft_lo, self._soft_hi = mid - half, mid + half
        self._elapsed = np.zeros(num_envs, dtype=np.int64)
        z = lambda *s, **k: torch.zeros(*s, device=dev, **k)
        self._commands = z((num_envs, 3))
        self._heading_target = z(num_envs)
        self._is_heading = torch.ones(num_envs, dtype=torch.bool, device=dev)
        self._cmd_timer = np.zeros(num_envs, dtype=np.int64)
        self._last_action, self._prev_joint_vel = z((num_envs, NJ)), z((num_envs, NJ))
        self._contact_time, self._air_time = z((num_envs, 2)), z((num_envs, 2))
        self.last_reward_terms: dict = {}
        qpos, qvel = self._sim.state()
        qpos, qvel = qpos.copy(), qvel.copy()
        self._reset_envs(np.ones(num_envs, dtype=np.int32), qpos, qvel)
        self._sim.set_state(qpos, qvel)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return torch.from_numpy(self._elapsed).to(self.device)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self._elapsed = value.detach().cpu().numpy().astype(np.int64)

    def _to_dev(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def _resample_commands(self, idx: np.ndarray) -> None:
        """UniformVelocityCommand._resample_command: 一様サンプリング + 2%は静止(速度0)、heading指令"""
        n = len(idx)
        it = torch.from_numpy(idx).to(self.device)
        u = lambda lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi, generator=self._gen)
        cmd = torch.stack([u(*CMD_RANGES["lin_vel_x"]), u(*CMD_RANGES["lin_vel_y"]), u(*CMD_RANGES["ang_vel_z"])], dim=1)
        standing = torch.rand(n, device=self.device, generator=self._gen) <= REL_STANDING_ENVS
        cmd[standing] = 0.0
        self._commands[it] = cmd
        self._heading_target[it] = u(-math.pi, math.pi)
        self._is_heading[it] = ~standing
        self._cmd_timer[idx] = 0

    def _reset_envs(self, mask: np.ndarray, qpos: np.ndarray, qvel: np.ndarray) -> None:
        idx = np.nonzero(mask)[0]
        n = len(idx)
        if n == 0:
            return
        # reset_base: x,y in +-0.5, yaw in +-pi(H1は3.14)、速度0。reset_robot_joints: position_range=(1,1)=既定姿勢、速度0
        qpos[idx, 0] = self._rng.uniform(-0.5, 0.5, size=n)
        qpos[idx, 1] = self._rng.uniform(-0.5, 0.5, size=n)
        qpos[idx, 2] = self.init_height
        qpos[idx, 3:7] = _yaw_to_quat(self._rng.uniform(-3.14, 3.14, size=n))
        qpos[idx, 7:] = DEFAULT_JOINT_POS
        qvel[idx] = 0.0
        self._elapsed[idx] = 0
        it = torch.from_numpy(idx).to(self.device)
        self._last_action[it] = 0.0
        self._prev_joint_vel[it] = 0.0
        self._contact_time[it] = 0.0
        self._air_time[it] = 0.0
        self._resample_commands(idx)

    def _update_heading_commands(self, quat: torch.Tensor) -> None:
        """heading_command: ang_vel_z = clip(0.5 * wrap(heading_target - yaw), range)"""
        err = _wrap_to_pi(self._heading_target - _yaw_from_quat(quat))
        w = torch.clamp(HEADING_STIFFNESS * err, *CMD_RANGES["ang_vel_z"])
        self._commands[:, 2] = torch.where(self._is_heading, w, self._commands[:, 2])

    def _obs(self, quat: torch.Tensor, qvel: torch.Tensor, qpos_j: torch.Tensor, cmd: torch.Tensor | None = None, last_action: torch.Tensor | None = None) -> torch.Tensor:
        cmd = self._commands if cmd is None else cmd
        last_action = self._last_action if last_action is None else last_action
        lin, ang, grav = _quat_rotate_inverse_t(quat, qvel[:, 0:3]), qvel[:, 3:6], _projected_gravity_t(quat)
        jp, jv = qpos_j - self._default_pos, qvel[:, 6:]
        if self.obs_noise:
            nz = lambda x, s: x + torch.empty_like(x).uniform_(-s, s, generator=self._gen)
            lin, ang, grav = nz(lin, OBS_NOISE["lin_vel"]), nz(ang, OBS_NOISE["ang_vel"]), nz(grav, OBS_NOISE["gravity"])
            jp, jv = nz(jp, OBS_NOISE["joint_pos"]), nz(jv, OBS_NOISE["joint_vel"])
        return torch.cat([lin, ang, grav, cmd, jp, jv, last_action], dim=1)  # 3+3+3+3+19+19+19 = 69

    def _obs_tensordict(self, obs: torch.Tensor) -> TensorDict:
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def get_observations(self) -> TensorDict:
        qpos, qvel = (self._to_dev(a) for a in self._sim.state())
        return self._obs_tensordict(self._obs(qpos[:, 3:7], qvel, qpos[:, 7:]))

    def reset(self) -> tuple[TensorDict, dict]:
        qpos, qvel = self._sim.state()
        qpos, qvel = qpos.copy(), qvel.copy()
        self._reset_envs(np.ones(self.num_envs, dtype=np.int32), qpos, qvel)
        self._sim.set_state(qpos, qvel)
        qp, qv = self._to_dev(qpos), self._to_dev(qvel)
        self._update_heading_commands(qp[:, 3:7])
        return self._obs_tensordict(self._obs(qp[:, 3:7], qv, qp[:, 7:])), {}

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        N, nq, nv = self.num_envs, self.nq, self.nv
        action = actions.detach().to(self.device, dtype=torch.float32)
        target = torch.minimum(torch.maximum(self._default_pos + ACTION_SCALE * action, self._lo), self._hi)  # 関節範囲へclip
        self._sim.step(np.ascontiguousarray(target.cpu().numpy()), DECIMATION)
        if self._pack is not None:
            self._sim.read_pack_into(self._pk_np)
            pk = self._pk_pin.to(self.device, non_blocking=True)
            qpos_h, qvel_h = self._pk_np[:, :nq], self._pk_np[:, nq : nq + nv]
            qpos, qvel, force = pk[:, :nq], pk[:, nq : nq + nv], pk[:, nq + nv : nq + nv + 3]  # [torso, left foot, right foot]の接触力ノルム
        else:  # CPU実行
            qpos_h, qvel_h = self._sim.state()
            qpos, qvel = self._to_dev(qpos_h), self._to_dev(qvel_h)
            cfrc = self._to_dev(self._sim.cfrc_ext()).reshape(N, -1, 6)
            force = cfrc[:, [self._torso_id, *self._foot_ids], 3:6].norm(dim=2)
        foot_vel = self._to_dev(self._sim.sensordata())[:, :6].reshape(N, 2, 3)[:, :, :2]  # 足(ankle_link)の世界座標xy速度

        quat, jpos, jvel = qpos[:, 3:7], qpos[:, 7:], qvel[:, 6:]
        base_lin, base_ang_b, grav = _quat_rotate_inverse_t(quat, qvel[:, 0:3]), qvel[:, 3:6], _projected_gravity_t(quat)
        yaw_rate_w = _rotate(quat, base_ang_b)[:, 2]  # track_ang_vel_z_world_exp: 世界座標の角速度z
        self._elapsed += 1
        self._cmd_timer += 1
        cmd = self._commands

        # --- 接触(ContactSensor相当): 足のcontact/air time ---
        feet_contact = force[:, 1:] > CONTACT_FORCE_THRESHOLD
        self._contact_time = (self._contact_time + CONTROL_DT) * feet_contact
        self._air_time = (self._air_time + CONTROL_DT) * ~feet_contact

        blew_up = ~(torch.cat([qpos, qvel], dim=1).abs().amax(dim=1) <= 1000.0)
        base_contact = force[:, 0] > CONTACT_FORCE_THRESHOLD
        truncated = self._to_dev(self._elapsed >= MAX_EPISODE_STEPS)
        terminated = (base_contact | blew_up) & ~truncated
        vel_yaw = _yaw_frame_vel(quat, qvel[:, 0:3])
        in_contact = self._contact_time > 0.0
        in_mode = torch.where(in_contact, self._contact_time, self._air_time)
        single = in_contact.int().sum(dim=1) == 1
        air_r = torch.clamp(torch.where(single.unsqueeze(-1), in_mode, torch.zeros_like(in_mode)).amin(dim=1), max=FEET_AIR_THRESHOLD)
        air_r = air_r * (cmd[:, :2].norm(dim=1) > 0.1)
        joint_acc = ((jvel - self._prev_joint_vel) / CONTROL_DT).clamp(-500.0, 500.0)  # 接触衝撃の差分スパイク対策(Go2/G1と同じ)
        torque = (self._kp * (target - jpos) - self._kv * jvel).clamp(-torch.from_numpy(EFFORT).to(self.device), torch.from_numpy(EFFORT).to(self.device))  # PD出力(effort_limit_simで頭打ち)
        lim = (-(jpos - self._soft_lo).clamp(max=0.0) + (jpos - self._soft_hi).clamp(min=0.0))[:, G_LIMIT].sum(dim=1)
        dev = (jpos - self._default_pos).abs()
        ang_err, lin_err = (cmd[:, 2] - yaw_rate_w) ** 2, ((cmd[:, :2] - vel_yaw[:, :2]) ** 2).sum(dim=1)
        raw = {
            "termination": terminated.float(),
            "track_lin_vel_xy_exp": torch.exp(-lin_err / TRACK_STD**2),
            "track_ang_vel_z_exp": torch.exp(-ang_err / TRACK_STD**2),
            "lin_vel_z_l2": base_lin[:, 2].clamp(-20.0, 20.0) ** 2,
            "ang_vel_xy_l2": (base_ang_b[:, :2].clamp(-50.0, 50.0) ** 2).sum(dim=1),
            "dof_torques_l2": (torque[:, G_TORQUE] ** 2).sum(dim=1),
            "dof_acc_l2": (joint_acc[:, G_ACC] ** 2).sum(dim=1),
            "action_rate_l2": ((action - self._last_action) ** 2).sum(dim=1),
            "feet_air_time": air_r,
            "feet_slide": (foot_vel.norm(dim=2) * feet_contact).sum(dim=1),
            "flat_orientation_l2": (grav[:, :2] ** 2).sum(dim=1),
            "dof_pos_limits": lim,
            "joint_deviation_hip": dev[:, G_HIP].sum(dim=1),
            "joint_deviation_arms": dev[:, G_ARMS].sum(dim=1),
            "joint_deviation_torso": dev[:, G_TORSO].sum(dim=1),
        }
        wts = [
            self._w[k]
            for k in (
                "termination",
                "track_lin",
                "track_ang",
                "lin_vel_z",
                "ang_vel_xy",
                "dof_torques",
                "dof_acc",
                "action_rate",
                "feet_air_time",
                "feet_slide",
                "flat_orientation",
                "dof_pos_limits",
                "joint_deviation_hip",
                "joint_deviation_arms",
                "joint_deviation_torso",
            )
        ]
        terms = torch.stack([wt * raw[k] * CONTROL_DT for wt, k in zip(wts, TERM_NAMES)])
        rewards = torch.where(blew_up, torch.zeros_like(terms[0]), terms.sum(dim=0).clamp(-50.0, 50.0))  # 発散時のvalue爆発防止(Go2/G1と同じ最終防衛線)
        self.last_reward_terms = dict(zip(TERM_NAMES, terms))
        self._prev_joint_vel, self._last_action = jvel.clone(), action.clone()

        dones = truncated | base_contact | blew_up
        f = lambda x: x.float().mean()
        metrics = torch.stack(
            list(terms.mean(dim=1))
            + [
                lin_err.sqrt().mean(),
                ang_err.sqrt().mean(),
                cmd.norm(dim=1).mean(),
                qpos[:, 2].mean(),
                grav[:, :2].norm(dim=1).mean(),
                dev.mean(),
                f(feet_contact),
                f(base_contact),
                f(blew_up),
                f(truncated),
            ]
        )

        due = np.nonzero(self._cmd_timer >= CMD_RESAMPLE_STEPS)[0]
        if len(due):
            self._resample_commands(due)
        self._update_heading_commands(quat)
        obs = self._obs(quat, qvel, jpos)
        done_idx = np.nonzero(dones.cpu().numpy())[0]
        if len(done_idx) > 0:
            qpos2, qvel2 = qpos_h.copy(), qvel_h.copy()
            mask = np.zeros(N, dtype=np.int32)
            mask[done_idx] = 1
            self._reset_envs(mask, qpos2, qvel2)
            self._sim.set_state(qpos2, qvel2)
            it = torch.from_numpy(done_idx).to(self.device)
            q2, v2 = self._to_dev(qpos2[done_idx]), self._to_dev(qvel2[done_idx])
            self._update_heading_commands(self._to_dev(qpos2[:, 3:7]))  # リセットしたenvのheading指令を新しい向きで更新
            obs[it] = self._obs(q2[:, 3:7], v2, q2[:, 7:], self._commands[it], self._last_action[it])
        log = dict(zip(METRIC_NAMES, metrics.tolist()))
        return self._obs_tensordict(obs), rewards, dones.long(), {"time_outs": truncated, "log": log}

    def close(self) -> None:
        pass
