"""MJCFの<sensor>とbody接触力を、Isaac Labのセンサデータ(ImuData / ContactSensorData)と同じ名前・形・座標系で返す薄いラッパ。

quatはwxyz、`_w`は世界座標、`_b`はセンサ(site/body)座標。テンソルはtorch(deviceは指定可)。センサ値はMuJoCoと同じくstep開始時点の状態に対応する(1物理step遅れ)。
"""

from __future__ import annotations

import numpy as np
import torch


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """wxyzクォータニオンqの逆回転でvを座標変換する(世界->body)。"""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


class SensorHub:
    """モデルの<sensor>を名前で引く。read()で全センサを1回で取得して使い回す。"""

    def __init__(self, sim, model, device: str = "cpu"):
        self._sim = sim
        self.device = device
        self._slices = {name: (adr, adr + dim) for name, _type, adr, dim in model.sensors() if name}
        self._data: torch.Tensor | None = None

    @property
    def names(self) -> list[str]:
        return list(self._slices)

    def read(self) -> torch.Tensor:
        """(num_envs, nsensordata)。stepごとに1回呼ぶ。"""
        self._data = torch.from_numpy(self._sim.sensordata()).to(self.device)
        return self._data

    def __getitem__(self, name: str) -> torch.Tensor:
        if self._data is None:
            self.read()
        lo, hi = self._slices[name]
        return self._data[:, lo:hi]

    def __contains__(self, name: str) -> bool:
        return name in self._slices


class Imu:
    """Isaac LabのImuData相当。MJCFのsensor名を指定する(既定はmujoco_menagerie Go2の名前)。

    lin_acc_bは重力込みの固有加速度(MuJoCoのaccelerometer)。Isaac LabのImuと同じく速度の1step差分で求めるため、接触の衝撃では厳密値からずれる。
    """

    def __init__(self, hub: SensorHub, gyro="gyro", accelerometer="accelerometer", quat="orientation", pos="global_position", lin_vel_w="global_linvel", velocimeter: str | None = None):
        self._hub = hub
        self._names = dict(gyro=gyro, acc=accelerometer, quat=quat, pos=pos, lin_vel_w=lin_vel_w, velocimeter=velocimeter)
        self._gravity_w = torch.tensor([0.0, 0.0, -1.0], device=hub.device)

    def _get(self, key: str) -> torch.Tensor:
        return self._hub[self._names[key]]

    @property
    def ang_vel_b(self) -> torch.Tensor:
        return self._get("gyro")

    @property
    def lin_acc_b(self) -> torch.Tensor:
        return self._get("acc")

    @property
    def quat_w(self) -> torch.Tensor:
        return self._get("quat")

    @property
    def pos_w(self) -> torch.Tensor:
        return self._get("pos")

    @property
    def lin_vel_b(self) -> torch.Tensor:
        if self._names["velocimeter"] is not None:
            return self._get("velocimeter")
        return quat_rotate_inverse(self.quat_w, self._get("lin_vel_w"))

    @property
    def projected_gravity_b(self) -> torch.Tensor:
        return quat_rotate_inverse(self.quat_w, self._gravity_w.expand(self.quat_w.shape[0], 3))


class ContactSensor:
    """Isaac LabのContactSensor相当(bodyごとの正味接触力と接地/空中時間)。

    net_forces_w[N, num_bodies, 3]はMuJoCoのcfrc_ext(そのbodyが接触から受ける力)の力成分。update(dt)を制御stepごとに1回呼ぶ。
    """

    def __init__(self, sim, num_envs: int, body_ids, force_threshold: float = 1.0, device: str = "cpu"):
        self._sim = sim
        self.device = device
        self._body_ids = np.asarray(body_ids, dtype=np.int64)
        self.force_threshold = force_threshold
        n = len(self._body_ids)
        z = lambda: torch.zeros(num_envs, n, device=device)  # noqa: E731
        self.net_forces_w = torch.zeros(num_envs, n, 3, device=device)
        self.current_contact_time, self.current_air_time = z(), z()
        self.last_contact_time, self.last_air_time = z(), z()
        self.is_contact = torch.zeros(num_envs, n, dtype=torch.bool, device=device)

    def update(self, dt: float) -> None:
        cfrc = self._sim.cfrc_ext()
        cfrc = cfrc.reshape(cfrc.shape[0], -1, 6)
        self.net_forces_w = torch.from_numpy(np.ascontiguousarray(cfrc[:, self._body_ids, 3:6])).to(self.device)
        contact = self.net_forces_w.norm(dim=-1) > self.force_threshold
        first_contact = (self.current_air_time > 0) & contact
        first_air = (self.current_contact_time > 0) & ~contact
        self.last_air_time = torch.where(first_contact, self.current_air_time + dt, self.last_air_time)
        self.current_air_time = torch.where(~contact, self.current_air_time + dt, torch.zeros_like(self.current_air_time))
        self.last_contact_time = torch.where(first_air, self.current_contact_time + dt, self.last_contact_time)
        self.current_contact_time = torch.where(contact, self.current_contact_time + dt, torch.zeros_like(self.current_contact_time))
        self.is_contact = contact
        self._dt = dt

    def compute_first_contact(self, dt: float) -> torch.Tensor:
        """直近の制御stepで接地した瞬間のbody。"""
        return (self.current_contact_time > 0) & (self.current_contact_time < dt + 1e-6)

    def compute_first_air(self, dt: float) -> torch.Tensor:
        """直近の制御stepで離地した瞬間のbody。"""
        return (self.current_air_time > 0) & (self.current_air_time < dt + 1e-6)

    def reset(self, env_mask: torch.Tensor) -> None:
        m = env_mask.to(self.device)
        for t in (self.current_contact_time, self.current_air_time, self.last_contact_time, self.last_air_time):
            t[m] = 0.0
        self.net_forces_w[m] = 0.0
        self.is_contact[m] = False


# ── RayCaster (Isaac Lab RayCaster / RayCasterCfg 相当) ──


def grid_pattern(size=(1.6, 1.0), resolution: float = 0.1, direction=(0.0, 0.0, -1.0)):
    """height scan用の下向きグリッド(Isaac LabのGridPatternCfg, ordering="xy")。(starts_local, dirs_local)を返す。"""
    xs = torch.arange(-size[0] / 2, size[0] / 2 + 1e-6, resolution)
    ys = torch.arange(-size[1] / 2, size[1] / 2 + 1e-6, resolution)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    starts = torch.stack([gx.ravel(), gy.ravel(), torch.zeros(gx.numel())], dim=-1)
    dirs = torch.tensor(direction, dtype=torch.float32).expand_as(starts).clone()
    return starts, dirs / dirs.norm(dim=-1, keepdim=True)


def lidar_pattern(channels: int = 16, vertical_fov_range=(-15.0, 15.0), horizontal_fov_range=(-180.0, 180.0), horizontal_res: float = 1.0):
    """LiDAR用の放射状パターン(Isaac LabのLidarPatternCfg)。角度は度、+x前方、仰角はz向きが正。360度のときは端点の二重カウントを避ける。"""
    v = torch.deg2rad(torch.linspace(vertical_fov_range[0], vertical_fov_range[1], channels))
    h0, h1 = horizontal_fov_range
    if abs((h1 - h0) - 360.0) < 1e-6:
        h1 -= horizontal_res
    h = torch.deg2rad(torch.arange(h0, h1 + 1e-6, horizontal_res))
    gv, gh = torch.meshgrid(v, h, indexing="ij")
    dirs = torch.stack([torch.cos(gv) * torch.cos(gh), torch.cos(gv) * torch.sin(gh), torch.sin(gv)], dim=-1).reshape(-1, 3)
    return torch.zeros_like(dirs), dirs


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """wxyz quat q (N,4) で v (N,K,3) を回転する。"""
    w, xyz = q[:, None, :1], q[:, None, 1:].expand_as(v)
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _yaw_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], dim=-1)


class RayCaster:
    """Isaac LabのRayCaster相当。bodyに取り付けたレイパターンで`sim.raycast`を撃ち、命中点と距離を返す。

    pattern: grid_pattern() か lidar_pattern() の戻り値(starts_local, dirs_local)。offset_posはbody座標のセンサ位置。
    alignment: "yaw"(既定。height scan向け、始点だけyawで回し方向は世界固定) / "base"(body姿勢で全て回す。LiDAR向け) / "world"。
    exclude_body: レイが当たらないbody(既定は取り付け先body。mj_rayのbodyexclude)。max_distance超は外れ扱い。
    注意: body姿勢はbatchedの出力(xpos/xquat)なのでstep開始時点の状態に対応する(1物理step遅れ)。
    """

    def __init__(
        self,
        sim,
        num_envs: int,
        body_id: int,
        pattern,
        offset_pos=(0.0, 0.0, 0.0),
        alignment: str = "yaw",
        max_distance: float = 1e6,
        exclude_body: int | None = None,
        geomgroup=None,
        device: str = "cpu",
    ):
        assert alignment in ("yaw", "base", "world")
        self._sim, self.device, self.body_id, self.alignment, self.max_distance = sim, device, body_id, alignment, max_distance
        self._exclude = body_id if exclude_body is None else exclude_body
        self._geomgroup = None if geomgroup is None else np.asarray(geomgroup, dtype=np.uint8)
        self._starts = pattern[0].to(device).float()
        self._dirs = pattern[1].to(device).float()
        self._offset = torch.tensor(offset_pos, dtype=torch.float32, device=device)
        self.num_rays = self._starts.shape[0]
        n = num_envs
        self.pos_w = torch.zeros(n, 3, device=device)
        self.quat_w = torch.zeros(n, 4, device=device)
        self.quat_w[:, 0] = 1.0
        self.ray_starts_w = torch.zeros(n, self.num_rays, 3, device=device)
        self.ray_dirs_w = torch.zeros(n, self.num_rays, 3, device=device)
        self.distances = torch.full((n, self.num_rays), float("inf"), device=device)
        self.ray_hits_w = torch.full((n, self.num_rays, 3), float("inf"), device=device)
        self.geom_ids = torch.full((n, self.num_rays), -1, dtype=torch.int32, device=device)

    def update(self, pos=None, quat=None) -> None:
        """最新姿勢からレイを作ってraycastし、ray_hits_w / distances / geom_idsを更新する。外れは距離inf・命中点inf。

        pos(N,3)/quat(N,4 wxyz)を渡すとsimのxpos/xquatの代わりにそのbody姿勢を使う(リセット直後でxposが古いときや、自由関節のbaseでqposから直接渡すとき)。
        """
        n, b = self.pos_w.shape[0], self.body_id
        if pos is None:
            xpos = torch.from_numpy(np.ascontiguousarray(self._sim.xpos().reshape(n, -1, 3)[:, b])).to(self.device)
            quat = torch.from_numpy(np.ascontiguousarray(self._sim.xquat().reshape(n, -1, 4)[:, b])).to(self.device)
        else:
            xpos, quat = pos.to(self.device).float(), quat.to(self.device).float()
        starts = (self._starts + self._offset).expand(n, -1, -1)
        dirs = self._dirs.expand(n, -1, -1)
        if self.alignment != "world":
            aq = quat if self.alignment == "base" else _yaw_quat(quat)
            starts = _quat_apply(aq, starts)
            if self.alignment == "base":
                dirs = _quat_apply(aq, dirs)
        starts_w = starts + xpos[:, None]
        self.pos_w, self.quat_w, self.ray_starts_w, self.ray_dirs_w = xpos, quat, starts_w, dirs
        dist, gid = self._sim.raycast(starts_w.cpu().numpy().astype(np.float32), np.ascontiguousarray(dirs.cpu().numpy()).astype(np.float32), bodyexclude=self._exclude, geomgroup=self._geomgroup)
        dist = torch.from_numpy(dist).to(self.device)
        hit = (dist >= 0) & (dist <= self.max_distance)
        self.distances = torch.where(hit, dist, torch.full_like(dist, float("inf")))
        self.geom_ids = torch.from_numpy(gid).to(self.device)
        self.ray_hits_w = torch.where(hit[..., None], starts_w + dirs * dist[..., None], torch.full_like(starts_w, float("inf")))

    def height_scan(self, offset: float = 0.5) -> torch.Tensor:
        """Isaac Labのheight_scan観測: センサ高さ - 命中点z - offset (N, num_rays)。外れは-infなので必要ならclampする。"""
        return self.pos_w[:, 2:3] - self.ray_hits_w[..., 2] - offset
