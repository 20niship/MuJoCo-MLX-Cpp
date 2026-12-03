"""Go2 envの height_scan 観測のテスト。usage: python tests/test_go2_height_scan.py [build_dir]
- 既定(False)は48次元のまま、Trueで48+187=235次元
- 値を地形から解析的に計算した期待値(base高さ - 地形天面 - 0.5 を[-1,1]にclip、地形の外は-1)と比較(平地と階段、リセット/物理step後)
- 階段では段差が観測に出る(段の上と下で値が違う)
Go2モデル(scripts/fetch_models.py)が無ければskip(77)。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
sys.path[:0] = [os.path.join(HERE, "..", "scripts", "examples", "go2")]
import numpy as np
import torch

import mjmlx_go2_env as E  # noqa: E402
from go2_terrain import CORRIDOR_WIDTH  # noqa: E402
from mjmlx_sensors import grid_pattern  # noqa: E402

if not os.path.exists(os.path.abspath(E._go2_xml_path())):
    print("Go2 model not found: skip")
    sys.exit(77)

N = 32
STARTS = grid_pattern(E.HEIGHT_SCAN_SIZE, E.HEIGHT_SCAN_RES)[0].numpy()  # (187, 3) body(yaw)座標
assert STARTS.shape[0] == 17 * 11


def expected(env, qpos):
    """qpos(N,nq)のbase姿勢での期待scan(N,187)と、段の縁・通路の縁に近い(期待値が曖昧な)レイのmask。"""
    w, x, y, z = (qpos[:, 3 + i] for i in range(4))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    wx = qpos[:, 0:1] + c * STARTS[None, :, 0] - s * STARTS[None, :, 1]
    wy = qpos[:, 1:2] + s * STARTS[None, :, 0] + c * STARTS[None, :, 1]
    T = env.terrain
    inside = (wx > 0) & (wx < T.total_length) & (np.abs(wy) < CORRIDOR_WIDTH / 2)
    top = np.maximum(T.height_at(wx), 0.005)  # to_mjcf_bodiesは高さ0の区間を厚さ0.005の床にする
    exp = np.where(inside, np.clip(qpos[:, 2:3] - top - E.HEIGHT_SCAN_OFFSET, *E.HEIGHT_SCAN_CLIP), -1.0)
    near_edge = np.min(np.abs(wx[..., None] - T.edges[None, None, :]), axis=-1) < 2e-3
    near_edge |= np.abs(np.abs(wy) - CORRIDOR_WIDTH / 2) < 2e-3
    near_edge |= np.abs(wx) < 2e-3
    return exp, near_edge


def check(env, obs, tag):
    scan = obs["policy"][:, 48:].numpy()
    assert scan.shape == (N, 187) and np.isfinite(scan).all() and scan.min() >= -1 and scan.max() <= 1
    exp, amb = expected(env, env._sim.state()[0])
    err = np.abs(scan - exp)[~amb]
    assert err.max() < 2e-3, (tag, err.max())
    return scan, amb


def make(flat, height_scan=True):
    return E.MjmlxGo2Env(N, 0.3, 1.0, seed=0, terrain_seed=0, flat_terrain=flat, device="cpu", generated_xml_path=f"/tmp/go2_hs_{os.getpid()}.xml", height_scan=height_scan)


# 既定は従来の48次元
o, _ = make(True, height_scan=False).reset()
assert o["policy"].shape == (N, 48)

# 平地: 地形の中ではどのレイも同じ値(base高さ - 0.005 - 0.5)
env = make(True)
o, _ = env.reset()
assert o["policy"].shape == (N, 48 + 187)
scan, amb = check(env, o, "flat reset")
inside_vals = scan[(scan > -1) & ~amb]
assert inside_vals.size > 0 and inside_vals.std() < 0.2  # base高さのenv間差(スポーン高さ)だけ。段差由来のばらつきは無い
for i in range(60):
    o, r, d, ex = env.step(torch.randn(N, 12) * 0.3)
    assert torch.isfinite(o["policy"]).all() and torch.isfinite(r).all()
check(env, o, "flat after steps")

# 階段: 解析的な期待値と一致し、段差が観測に出る
env = make(False)
o, _ = env.reset()
check(env, o, "stairs reset")
spread = 0
for i in range(60):
    o, r, d, ex = env.step(torch.randn(N, 12) * 0.3)
    scan, amb = check(env, o, f"stairs step {i}")
    ok = (scan > -1) & ~amb
    sp = np.where(ok, scan, np.nan)
    spread += int(np.sum(np.nanmax(sp, axis=1) - np.nanmin(sp, axis=1) > 0.025))  # 段差(3-5cm)以上の高低差が見えるenv数の延べ
assert spread > 0, "階段の段差が観測に出ていない"
print("step-visible env-steps:", spread, "PASS")
