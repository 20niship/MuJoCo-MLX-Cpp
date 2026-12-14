"""piperのピッキング(固定のIK軌道、tests/piper_pick*.h と同じ)を、床に邪魔な物体が散らばった状態で実行して、成功率・速度・sleepの効果を測る。

env 1つが1ケース(把持対象の候補位置 cand と、邪魔な物体の配置のseedが違う)。
    python scripts/bench_bin_pick_task.py 30 --envs 24                      # GPU、物体30個(対象1+邪魔29)
    python scripts/bench_bin_pick_task.py 30 --envs 24 --sleep-tol 0.1      # GPUでsleepを有効にする(速さ0.1 m/s相当未満が25step続いた物体を止める)
    python scripts/bench_bin_pick_task.py 30 --envs 24 --cpu [--sleep-tol 0.01]   # CPU版MuJoCo(--sleep-tolでmjENBL_SLEEP)
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import piper_pick_scene as pp

DT = 0.002


def init_state(mj: mujoco.MjModel, n: int, cand: int, seed: int, layout: str):
    """初期のqpos。物体は床の少し上に置き、settle中に落ち着かせる。"""
    q = np.zeros(mj.nq)
    q[:6] = pp.K_HOME
    q[6], q[7] = pp.K_OPEN, -pp.K_OPEN
    lay = pp.sample_layout(n, cand, np.random.default_rng(seed), layout)
    for i in range(n):
        body = mj.body("obj" if i == 0 else f"d{i - 1}")
        adr = mj.jnt_qposadr[mj.body_jntadr[body.id]]
        rest = pp.K_OBJ_REST_Z[TARGET] if i == 0 else pp.distractor_rest_z(i - 1)
        q[adr : adr + 7] = lay[i]
        q[adr + 2] = lay[i, 2] + rest + 0.003
    return q


def judge(mj, q_end, tcp_id, n):
    """把持対象が持ち上がり、指の間にあるか(tests/test_piper_pick.cppのheldと同じ基準)。"""
    d = mujoco.MjData(mj)
    d.qpos[:] = q_end
    mujoco.mj_kinematics(mj, d)
    tcp = d.xpos[tcp_id] + d.xmat[tcp_id].reshape(3, 3) @ pp.TCP_OFFSET
    a = mj.jnt_qposadr[mj.body_jntadr[mj.body("obj").id]]
    obj = q_end[a : a + 3]
    rise = obj[2] - pp.K_OBJ_REST_Z[TARGET]
    return bool(np.isfinite(obj).all() and rise > 0.06 and math.hypot(obj[0] - tcp[0], obj[1] - tcp[1]) < 0.03 and abs(obj[2] - tcp[2]) < 0.04), float(rise), tcp.copy()


def obj_adrs(mj, n):
    return [mj.jnt_qposadr[mj.body_jntadr[mj.body("obj" if i == 0 else f"d{i - 1}").id]] for i in range(n)]


def run_gpu(a, mj, xml_path):
    import vkmujoco

    E, n = a.envs, a.objects
    sim = vkmujoco.create_batched(vkmujoco.load_model(xml_path), E, sleep_tolerance=a.sleep_tol, sleep_steps=a.sleep_steps, solver_iterations=a.si)
    cands = [e % 6 for e in range(E)]
    q0 = np.stack([init_state(mj, n, cands[e], a.seed + e, a.layout) for e in range(E)]).astype(np.float32)
    sim.set_state(q0, np.zeros((E, mj.nv), np.float32))
    nsettle, npick = int(a.settle / DT), int(pp.K_TOTAL / DT)
    if a.quick:
        nsettle, npick = int(0.1 / DT), a.quick_steps
    home = np.r_[pp.K_HOME, pp.K_OPEN].astype(np.float32)
    table = np.stack([[pp.ctrl_at(c, i * DT) for i in range(npick)] for c in range(6)]).astype(np.float32)  # [6, npick, 7]
    blk = a.block
    t0 = time.time()
    for k in range(0, nsettle, blk):
        sim.step(np.tile(home, (E, 1)), blk)
        if (k // blk) % 5 == 4:
            sim.sync()
    sim.sync()
    t_settle = time.time() - t0
    qs = np.array(sim.qpos()).reshape(E, mj.nq)
    adrs = obj_adrs(mj, n)
    settled = np.stack([qs[:, ad : ad + 3] for ad in adrs], 1)  # [E,n,3]
    asleep_tl, awake_near_tl, t_pick = [], [], 0.0
    t1 = time.time()
    for i in range(0, npick, blk):
        sim.step(table[cands, i], blk)
        if (i // blk) % 5 == 4:
            sim.sync()  # 溜め込むとVulkanのメモリ確保数の上限に当たる
        if a.sleep_tol > 0 and not a.no_sleep_stats and (i // blk) % int(0.25 / DT / blk) == 0:
            sim.sync()
            t_pick += time.time() - t1
            sl = np.array(sim.sleeping())
            if sl.shape[1]:
                asleep_tl.append((i * DT, float(sl.mean())))
            t1 = time.time()
    sim.sync()
    t_pick += time.time() - t1
    qe = np.array(sim.qpos()).reshape(E, mj.nq)
    if a.quick:
        return dict(backend="gpu", objects=n, envs=E, quick=True, pick_s=t_pick, settle_s=t_settle, pick_env_steps_per_s=E * npick / t_pick, finite=bool(np.isfinite(qe).all()))
    tcp_id = mj.body("link7").id
    res = [judge(mj, qe[e], tcp_id, n) for e in range(E)]
    end = np.stack([qe[:, ad : ad + 3] for ad in adrs], 1)
    moved = (np.linalg.norm(end[:, 1:, :2] - settled[:, 1:, :2], axis=2) > 0.02).sum(1)  # 動いた邪魔な物体の数
    out = dict(
        backend="gpu",
        objects=n,
        envs=E,
        layout=a.layout,
        target=TARGET,
        sleep_tol=a.sleep_tol,
        sleep_steps=a.sleep_steps,
        success=sum(r[0] for r in res),
        cases=E,
        per_cand=[sum(res[e][0] for e in range(E) if cands[e] == c) for c in range(6)],
        rise_mean=float(np.mean([r[1] for r in res])),
        moved_distractors_mean=float(moved.mean()),
        settle_s=t_settle,
        pick_s=t_pick,
        pick_env_steps_per_s=E * npick / t_pick,
        asleep_timeline=asleep_tl,
        finite=bool(np.isfinite(qe).all()),
    )
    return out


def run_cpu(a, mj, xml_path):
    E, n = a.envs, a.objects
    if a.sleep_tol > 0:
        mj.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        mj.opt.sleep_tolerance = a.sleep_tol
    nsettle, npick = int(a.settle / DT), int(pp.K_TOTAL / DT)
    tcp_id = mj.body("link7").id
    adrs = obj_adrs(mj, n)
    home = np.r_[pp.K_HOME, pp.K_OPEN]

    def one(e):
        cand = e % 6
        d = mujoco.MjData(mj)
        d.qpos[:] = init_state(mj, n, cand, a.seed + e, a.layout)
        mujoco.mj_forward(mj, d)
        for _ in range(nsettle):
            d.ctrl[:] = home
            mujoco.mj_step(mj, d)
        settled = np.stack([d.qpos[ad : ad + 3].copy() for ad in adrs])
        t = time.time()
        asl = []
        for i in range(npick):
            d.ctrl[:] = pp.ctrl_at(cand, i * DT)
            mujoco.mj_step(mj, d)
            if a.sleep_tol > 0 and i % int(0.25 / DT) == 0:
                asl.append((i * DT, float((d.tree_asleep[1:] >= 0).mean())))
        dt = time.time() - t
        ok, rise, _ = judge(mj, d.qpos, tcp_id, n)
        end = np.stack([d.qpos[ad : ad + 3] for ad in adrs])
        moved = int((np.linalg.norm(end[1:, :2] - settled[1:, :2], axis=1) > 0.02).sum())
        return ok, rise, moved, dt, asl

    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(one, range(E)))
    wall = time.time() - t0
    out = dict(
        backend=f"cpu{a.threads}",
        objects=n,
        envs=E,
        layout=a.layout,
        target=TARGET,
        sleep_tol=a.sleep_tol,
        success=sum(r[0] for r in res),
        cases=E,
        per_cand=[sum(res[e][0] for e in range(E) if e % 6 == c) for c in range(6)],
        rise_mean=float(np.mean([r[1] for r in res])),
        moved_distractors_mean=float(np.mean([r[2] for r in res])),
        pick_s=float(np.mean([r[3] for r in res])),
        wall_s=wall,
        pick_env_steps_per_s=E * npick / wall,
        asleep_timeline=[(t, float(np.mean([r[4][k][1] for r in res]))) for k, (t, _) in enumerate(res[0][4])] if a.sleep_tol > 0 else [],
    )
    return out


def main():
    global TARGET
    ap = argparse.ArgumentParser()
    ap.add_argument("objects", type=int, help="物体の総数(把持対象1 + 邪魔な物体)")
    ap.add_argument("--envs", type=int, default=12, help="ケース数(候補位置はenvごとに0..5を順に使う)")
    ap.add_argument("--target", default="box", choices=list(pp.K_OBJ_REST_Z))
    ap.add_argument("--layout", default="scatter", choices=["scatter", "pile"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--sleep-tol", type=float, default=0.0, help=">0でsleepを有効にする(GPU: 物体の速さ、CPU: mjOption.sleep_tolerance)")
    ap.add_argument("--sleep-steps", type=int, default=25)
    ap.add_argument("--settle", type=float, default=1.0, help="ピッキング前に物体を落ち着かせる時間[s]")
    ap.add_argument("--block", type=int, default=2, help="GPUで同じ制御入力を使うstep数")
    ap.add_argument("--si", type=int, default=0, help="GPUのNewton反復数(0=自動)")
    ap.add_argument("--no-sleep-stats", action="store_true", help="sleep状態の途中サンプリング(同期が入る)をしない")
    ap.add_argument("--quick", action="store_true", help="速度だけ測る: settle 0.1s + ピッキング--quick-steps step、成功率は出さない")
    ap.add_argument("--quick-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    TARGET = a.target
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        xml_path = pp.write_scene(a.target, a.objects - 1, t)  # menagerieのpiper(メッシュ付き)
        mj = mujoco.MjModel.from_xml_path(xml_path)
        out = run_cpu(a, mj, xml_path) if a.cpu else run_gpu(a, mj, xml_path)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
