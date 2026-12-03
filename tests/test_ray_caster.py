"""scripts/mjmlx_sensors.RayCaster(height scan / LiDAR)がmj_rayと一致するか。usage: test_ray_caster.py <build_dir>

重力0・速度0なのでstep後もbodyの姿勢は変わらず、xpos/xquat(step開始時点)と最新姿勢が一致する。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import mujoco
import numpy as np
import torch
import vkmujoco
from mjmlx_sensors import RayCaster, grid_pattern, lidar_pattern

X = os.path.join(HERE, "models", "ray_caster.xml")
m = mujoco.MjModel.from_xml_path(X)
d = mujoco.MjData(m)
B = 3
sim = vkmujoco.create_batched(vkmujoco.load_model(X), B, use_gpu=True)
base = m.body("base").id

rng = np.random.default_rng(0)
q = np.tile(m.qpos0, (B, 1)).astype(np.float32)
for e in range(B):
    q[e, :2] = rng.uniform(-0.3, 0.9, 2)
    q[e, 2] = rng.uniform(0.5, 0.8)
    quat = rng.normal(size=4) * [1, 0.15, 0.15, 1]  # 主にyaw、少しroll/pitch
    q[e, 3:7] = quat / np.linalg.norm(quat)
sim.set_state(q, np.zeros((B, m.nv), np.float32))
sim.step(np.zeros((B, 0), np.float32))


def ref_ray(e, p, v, exclude):
    d.qpos[:] = q[e]
    mujoco.mj_forward(m, d)
    g = np.zeros(1, np.int32)
    return mujoco.mj_ray(m, d, p.astype(np.float64), v.astype(np.float64), None, 1, exclude, g), g[0]


def check(name, rc, expect_hits=1):
    rc.update()
    st, di, dist = rc.ray_starts_w.numpy(), rc.ray_dirs_w.numpy(), rc.distances.numpy()
    nhit = 0
    for e in range(B):
        for r in range(rc.num_rays):
            t, g = ref_ray(e, st[e, r], di[e, r], base)
            if t < 0 or t > rc.max_distance:
                assert np.isinf(dist[e, r]), f"{name}: env {e} ray {r} should miss, got {dist[e, r]}"
            else:
                assert abs(dist[e, r] - t) < 1e-3 and rc.geom_ids[e, r] == g, f"{name}: env {e} ray {r}: {dist[e, r]} vs {t}"
                nhit += 1
    assert nhit >= expect_hits, f"{name}: only {nhit} hits"
    print(f"{name}: {nhit}/{B * rc.num_rays} rays hit, all match mj_ray")


# height scan: 下向きグリッド(yaw整列)。原点はbody位置+yawで回したグリッド、方向は世界の-z
hs = RayCaster(sim, B, base, grid_pattern(size=(1.6, 1.0), resolution=0.1), alignment="yaw")
check("height scan (yaw)", hs, expect_hits=B * hs.num_rays // 2)
assert hs.num_rays == 17 * 11
assert torch.allclose(hs.ray_dirs_w[..., 2], torch.full_like(hs.ray_dirs_w[..., 2], -1.0))
assert torch.allclose(hs.pos_w, torch.from_numpy(q[:, :3]), atol=1e-5)
# 床上の格子点(stepの上でない)では 高さ = センサz。height_scan(offset)=z-hit_z-offset
floor_hit = hs.geom_ids == m.geom("floor").id
assert floor_hit.any()
h = hs.height_scan(offset=0.0)
assert torch.allclose(h[floor_hit], hs.pos_w[:, 2:3].expand_as(h)[floor_hit], atol=1e-4)
assert (h[hs.geom_ids == m.geom("step").id] < hs.pos_w[:, 2:3].expand_as(h)[hs.geom_ids == m.geom("step").id]).all()  # 段の上面は床より高い

check("height scan (world)", RayCaster(sim, B, base, grid_pattern(size=(0.8, 0.8), resolution=0.2), alignment="world", offset_pos=(0.1, 0, 0)), expect_hits=10)
mx = RayCaster(sim, B, base, grid_pattern(size=(1.6, 1.0), resolution=0.1), max_distance=0.5)
check("height scan max_distance", mx, expect_hits=1)
assert torch.isinf(mx.ray_hits_w[mx.distances.isinf()]).all()

# LiDAR: 水平放射(base整列)。壁・柱に当たる。base整列なので方向はbody姿勢で回る
ld = RayCaster(sim, B, base, lidar_pattern(channels=4, vertical_fov_range=(-10, 10), horizontal_res=5.0), alignment="base", max_distance=8.0)
check("lidar (base)", ld, expect_hits=B * ld.num_rays // 4)
assert ld.num_rays == 4 * 72
R0 = np.zeros(9)
mujoco.mju_quat2Mat(R0, q[0, 3:7].astype(np.float64))
local = lidar_pattern(channels=4, vertical_fov_range=(-10, 10), horizontal_res=5.0)[1].numpy()
assert np.abs(ld.ray_dirs_w[0].numpy() - local @ R0.reshape(3, 3).T).max() < 1e-5
# 自分のbodyは除外されている(始点がbodyの内側でも距離0で当たらない)
assert (ld.geom_ids != m.geom("base_g").id).all()
print("ok")
