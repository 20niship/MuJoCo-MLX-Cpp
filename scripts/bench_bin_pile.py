"""bench_bin_picking.pyの別版: CPU MuJoCoで1500step落ち着かせた山を全envに入れ、GPUのstep時間を測る(落下中でなく接触が多い状態の速度)。

python scripts/bench_bin_pile.py 30 256 [steps]     # 環境変数 KINDS=prim,mesh ROBOT=1 SI=<Newton反復>
"""

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vkmujoco
from bench_bin_picking import PIPER, scene

KINDS = os.environ.get("KINDS", "prim,mesh").split(",")
ROBOT = os.environ.get("ROBOT", "1") == "1"
n, e = int(sys.argv[1]), int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
cache = Path(tempfile.gettempdir()) / (f"mjmlx_pile_{n}_{'-'.join(KINDS)}_{int(ROBOT)}.npz")
with tempfile.TemporaryDirectory() as t:
    d = Path(t) / "s"
    shutil.copytree(PIPER, d)
    (d / "b.xml").write_text(scene(n, KINDS, ROBOT))
    mj = mujoco.MjModel.from_xml_path(str(d / "b.xml"))
    if cache.exists():
        z = np.load(cache)
        q0, v0 = z["q"], z["v"]
    else:
        dat = mujoco.MjData(mj)
        for _ in range(1500):
            mujoco.mj_step(mj, dat)
        q0, v0 = dat.qpos.copy(), dat.qvel.copy()
        np.savez(cache, q=q0, v=v0)
    sim = vkmujoco.create_batched(vkmujoco.load_model(str(d / "b.xml")), e, solver_iterations=int(os.environ.get("SI", "0")))
rng = np.random.default_rng(0)
q = np.tile(q0, (e, 1)).astype(np.float32)
v = np.tile(v0, (e, 1)).astype(np.float32)
q[:, :] += 0  # 同一状態(分岐が揃う側の見積り)
sim.set_state(q, v)
ctrl = np.zeros((e, mj.nu), np.float32)
for _ in range(3):
    sim.step(ctrl, 3)
    sim.sync()  # shaderコンパイルとキャッシュの温め
ts = []
for _ in range(max(4, steps // 5)):
    t0 = time.time()
    sim.step(ctrl, 5)
    sim.sync()
    ts.append((time.time() - t0) / 5)
dt = float(np.median(ts)) * steps
qq = np.array(sim.qpos()).reshape(e, mj.nq)
print(json.dumps(dict(n=n, envs=e, ms_per_step=1e3 * dt / steps, env_steps_per_s=e * steps / dt, finite=bool(np.isfinite(qq).all()), dq=float(np.abs(qq - q).max()))))
