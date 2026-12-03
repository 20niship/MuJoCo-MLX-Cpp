"""Go2 envの地形カリキュラム(terrain_curriculum=True)のテスト。usage: python tests/test_go2_terrain_curriculum.py [build_dir]
- 地形: 通路kの段差が高さの昇順で、段の境界は共通
- _update_levels: 距離で+1/-1、最大超えは振り直し、最小は0
- スモーク: 落ちない/有限、スポーンは割り当てレベルの通路内、倒れて終了するとレベルが下がる
Go2モデル(scripts/fetch_models.py)が無ければskip(77)。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
sys.path[:0] = [os.path.join(HERE, "..", "scripts", "examples", "go2")]
import mjmlx_go2_env as E  # noqa: E402
import numpy as np
import torch
from go2_terrain import CORRIDOR_WIDTH, LANE_PITCH, StairsCurriculumTerrain  # noqa: E402

# --- 地形(物理不要) ---
T = StairsCurriculumTerrain(seed=0, num_levels=6)
tops = [lane.tops.max() for lane in T.lanes]
assert all(a < b for a, b in zip(tops, tops[1:])), tops
assert all(np.array_equal(T.lanes[0].edges, l.edges) for l in T.lanes)
assert np.allclose(T.lane_y(np.arange(6)), np.arange(6) * LANE_PITCH)
assert T.to_mjcf_bodies().count("<geom") == sum(l.to_mjcf_bodies().count("<geom") for l in T.lanes)

if not os.path.exists(os.path.abspath(E._go2_xml_path())):
    print("terrain OK; Go2 model not found: skip env tests")
    sys.exit(77)

N = 32
env = E.MjmlxGo2Env(
    N, 0.3, 1.0, seed=0, terrain_seed=0, flat_terrain=False, device="cpu", generated_xml_path=f"/tmp/go2_curr_{os.getpid()}.xml", terrain_curriculum=True
)  # 既定4レベル(箱の総数を抑える)
L = env.terrain.total_length

# --- _update_levels ---
idx = np.arange(6)
env._level[idx] = [2, 2, 0, 3, 3, 1]
env._origin_xy[idx] = 0.0
env._commands[idx, 0] = torch.tensor([0.8, 0.8, 0.8, 0.8, 0.8, 0.15])
env._commands[idx, 1] = 0.0
xy_end = np.array(
    [[L * 0.6, 0], [0.5, 0], [0.5, 0], [L * 0.6, 0], [0.5, 0], [L * 0.45, 0]]
)  # up, down, 下限0で0のまま, 最大超えで振り直し, down, 維持(指令0.15で歩ける距離の半分=1.5m以上かつ上げる距離L/2未満)
env._update_levels(idx, xy_end)
lv = env._level[idx]
assert lv[0] == 3 and lv[1] == 1 and lv[2] == 0 and 0 <= lv[3] < 4 and lv[4] == 2 and lv[5] == 1, lv

# --- スモーク ---
env._level[:] = np.random.default_rng(1).integers(0, 4, N)  # 初期レベル(コンストラクタはnum_levels//2までに一様に割り当てる)
env.reset()
lv0 = env._level.copy()
qpos = env._sim.state()[0]
ydev = np.abs(qpos[:, 1] - env.terrain.lane_y(lv0))
assert (ydev < CORRIDOR_WIDTH / 2).all() and (qpos[:, 0] < 1.5).all(), (ydev.max(), qpos[:, 0].max())
g = torch.Generator().manual_seed(0)
# 零行動で立つ: 地形を貫通しない(z>0.15)
for _ in range(25):
    env.step(torch.zeros(N, 12))
assert env._sim.state()[0][:, 2].min() > 0.15, env._sim.state()[0][:, 2].min()
for _ in range(150):
    o, r, d, ex = env.step(torch.randn(N, 12, generator=g))
    assert torch.isfinite(o["policy"]).all() and torch.isfinite(r).all()
assert env._level.min() >= 0 and env._level.max() < 4
assert env._level.mean() < lv0.mean(), (lv0.mean(), env._level.mean())  # ランダム行動はすぐ倒れるのでレベルが下がる
assert "Curriculum/terrain_level" in ex["log"] and np.isfinite(ex["log"]["Curriculum/terrain_level"])
print("level mean", lv0.mean(), "->", env._level.mean(), "PASS")
