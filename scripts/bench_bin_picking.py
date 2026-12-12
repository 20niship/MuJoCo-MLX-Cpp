"""ばら積みピッキング想定のベンチ: 箱の中のN個の物体(プリミティブ/SDF/凸mesh) + piperアーム。

先に `just fetch-models` が必要。
    uv run python scripts/bench_bin_picking.py 30 --envs 16
    uv run python scripts/bench_bin_picking.py 30 --cpu --kinds prim,sdf   # MuJoCo C(接触数/拘束行数も表示)
MuJoCo CはSDFとmeshが接触すると "Node not found" で止まるので、--cpuではsdfとmeshを混ぜないこと。
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

PIPER = Path(__file__).resolve().parents[1] / "benchmarks/models/external/mujoco_menagerie/agilex_piper"
PRIMS = ['type="box" size=".02 .015 .012"', 'type="sphere" size=".018"', 'type="capsule" size=".012 .018"', 'type="cylinder" size=".016 .015"']


def scene(n: int, kinds: list[str], robot: bool) -> str:
    bodies = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        x, y, z = -0.075 + 0.05 * (i % 4) + 0.003 * (i % 3), -0.075 + 0.05 * (i // 4 % 4), 0.04 + 0.05 * (i // 16)
        if kind == "prim":
            geom = f"<geom {PRIMS[(i // len(kinds)) % len(PRIMS)]}/>"
        elif kind == "sdf":
            geom = '<geom type="sdf" mesh="torus"><plugin instance="torus"/></geom>'
        else:
            geom = '<geom type="mesh" mesh="wedge"/>'
        bodies.append(f'<body name="obj{i}" pos="{0.3 + x} {y} {z}" euler="{i * 37 % 90} {i * 53 % 90} 0"><freejoint/>{geom}</body>')
    walls = "".join(
        f'<geom type="box" size="{sx} {sy} .06" pos="{px} {py} .06"/>' for px, py, sx, sy in [(0.19, 0, 0.005, 0.12), (0.41, 0, 0.005, 0.12), (0.3, 0.115, 0.105, 0.005), (0.3, -0.115, 0.105, 0.005)]
    )
    return f"""<mujoco>
{'<include file="piper.xml"/>' if robot else ""}
<extension><plugin plugin="mujoco.sdf.torus"><instance name="torus">
<config key="radius1" value="0.018"/><config key="radius2" value="0.008"/></instance></plugin></extension>
<option timestep="0.002" sdf_iterations="5" sdf_initpoints="8"/>
<asset><mesh name="torus"><plugin instance="torus"/></mesh>
<mesh name="wedge" vertex="-.02 -.015 -.01  .02 -.015 -.01  .02 .015 -.01  -.02 .015 -.01  -.02 -.015 .012  -.02 .015 .012"/></asset>
<worldbody><geom type="plane" size="2 2 .1"/>{walls}{"".join(bodies)}</worldbody>
</mujoco>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, help="物体数")
    ap.add_argument("--envs", type=int, default=1)
    ap.add_argument("--kinds", default="prim,mesh", help="prim,sdf,mesh のカンマ区切り")
    ap.add_argument("--no-robot", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="MuJoCo Cで実行")
    ap.add_argument("--sleep", action="store_true", help="--cpu時にmjENBL_SLEEP(静止物体のスキップ)を有効化")
    ap.add_argument("--settle", type=int, default=500, help="計測前に落下させるstep数")
    ap.add_argument("--steps", type=int, default=100, help="計測するstep数")
    ap.add_argument("--max-contacts", type=int, default=0)
    ap.add_argument("--max-constraints", type=int, default=0)
    ap.add_argument("--cg-iterations", type=int, default=0)
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "scene"
        shutil.copytree(PIPER, d)  # piper.xmlのmeshdirがXMLの場所からの相対なので、同じ場所に生成する
        path = d / "bin.xml"
        path.write_text(scene(a.n, a.kinds.split(","), not a.no_robot))
        mj = mujoco.MjModel.from_xml_path(str(path))
        objq = [mj.jnt_qposadr[mj.body_jntadr[mj.body(f"obj{i}").id]] for i in range(a.n)]
        out: dict[str, object] = dict(objects=a.n, envs=a.envs, nv=mj.nv)

        if a.cpu:
            if a.sleep:
                mj.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
            data = mujoco.MjData(mj)
            max_ncon = max_nefc = 0
            for _ in range(a.settle):
                mujoco.mj_step(mj, data)
                max_ncon, max_nefc = max(max_ncon, data.ncon), max(max_nefc, data.nefc)
            t = time.time()
            for _ in range(a.steps):
                mujoco.mj_step(mj, data)
            out.update(steps_per_s=a.steps / (time.time() - t), max_ncon=max_ncon, max_nefc=max_nefc)
            q = data.qpos[None]
        else:
            import vkmujoco

            sim = vkmujoco.create_batched(
                vkmujoco.load_model(str(path)),
                a.envs,
                max_contacts=a.max_contacts,
                max_constraints=a.max_constraints,
                cg_iterations=a.cg_iterations,
            )
            ctrl = np.zeros((a.envs, mj.nu), np.float32)
            for _ in range(0, a.settle, 10):  # 一度に大量のstepを積むとホストメモリが膨らむので分割する
                sim.step(ctrl, 10)
                sim.sync()
            t = time.time()
            sim.step(ctrl, a.steps)
            sim.sync()
            out["env_steps_per_s"] = a.steps * a.envs / (time.time() - t)
            q = np.array(sim.qpos()).reshape(a.envs, mj.nq)

        z = q[:, [i + 2 for i in objq]]
        r = np.hypot(q[:, objq] - 0.3, q[:, [i + 1 for i in objq]])
        out.update(
            diverged=bool(not np.isfinite(q).all() or np.abs(q).max() > 100),
            fell_through_per_env=float((z < -0.01).sum() / len(q)),
            escaped_per_env=float((r > 0.2).sum() / len(q)),
        )
        print(json.dumps(out))


if __name__ == "__main__":
    main()
