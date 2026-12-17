#!/usr/bin/env python3
"""flex(変形体)モデル用: 左=CPU MuJoCo(pythonで実行)、右=GPU(test_gpu_vs_cpu --dump のGPU列のqpos)の比較動画をモデルごとに作る。

usage: render_flex_compare.py OUT_DIR TEST_BIN MODEL.xml [MODEL.xml ...] [--seconds 3] [--fps 30] [--cpu-only]
出力: OUT_DIR/flex_<モデル名>.mp4 (ffmpeg必須)、OUT_DIR/flex_<モデル名>.log (GPU側の出力/例外)、最終フレームpng。
同じXML・同じ初期状態(qpos0)・ctrl=0で、mjData->qposを描画パイプライン(mj_forward→flexvert_xpos→Renderer)に通す。
GPU実行が失敗(終了コード非0/dump無し)なら、その出力をlogに書いて右タイルに"GPU: failed"を出す。
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") else "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 640, 480


def run_cpu(model, stride, nframes):
    d = mujoco.MjData(model)
    out = []
    for _ in range(nframes):
        for _ in range(stride):
            mujoco.mj_step(model, d)
        out.append(d.qpos.copy())
    return np.array(out), int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)


def run_gpu(test_bin, xml, seconds, fps, log):
    """GPU列のqpos[n,nq]を返す。失敗時は(None, 理由)。"""
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td) / "t.bin"
        cmd = [test_bin, xml, "--seconds", str(seconds), "--fps", str(fps), "--dump", str(dump), "--tol-joint", "99", "--tol-pos", "99", "--tol-rot", "99"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except Exception as e:  # noqa: BLE001
            log.append(f"exception: {e!r}")
            return None, repr(e)
        log.append(p.stdout + p.stderr + f"\n[rc={p.returncode}]")
        if not dump.exists():  # 終了時クラッシュ等でrc!=0でもdumpが書けていれば使う(rcはlogに残す)
            return None, f"rc={p.returncode}, see flex_*.log"  # 負のrcはシグナル死(-11=SEGV)
        raw = dump.read_bytes()
        nq, n = np.frombuffer(raw[:8], np.int32)
        q = np.frombuffer(raw[12:], np.float32).reshape(2, n, nq)
        return q[1].astype(np.float64), ""


def positions(model, data, qpos):
    """誤差評価用: 全flex頂点とbodyのワールド位置。"""
    out = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        out.append(np.concatenate([data.flexvert_xpos.ravel(), data.xpos.ravel()]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("test_bin")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=20)

    for xml in a.models:
        name = Path(xml).stem
        model = mujoco.MjModel.from_xml_path(xml)
        stride = max(1, round(1.0 / (a.fps * model.opt.timestep)))
        total = round(a.seconds / model.opt.timestep)
        n = total // stride  # test_gpu_vs_cpuは t%stride==0 のtでdump(末尾にt==Tも入りうるので後で切る)
        fps = 1.0 / (stride * model.opt.timestep)
        cpu, bad = run_cpu(model, stride, n)
        log = []
        gpu, reason = (None, "--cpu-only") if a.cpu_only else run_gpu(a.test_bin, xml, a.seconds, a.fps, log)
        if gpu is not None:
            n = min(n, len(gpu))
            cpu, gpu = cpu[:n], gpu[:n]
        d = mujoco.MjData(model)
        pc = positions(model, d, cpu)
        err = np.abs(positions(model, d, gpu) - pc).max(axis=1) if gpu is not None else None
        # カメラ: CPU軌道全体のbboxに固定(床planeは除く)
        pts = pc.reshape(n, -1, 3).reshape(-1, 3)
        lo, hi = pts.min(0), pts.max(0)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (lo + hi) / 2
        cam.distance = 1.6 * max(float((hi - lo).max()), 0.3)
        cam.azimuth, cam.elevation = 135, -25
        ren = mujoco.Renderer(model, H, W)
        opt = mujoco.MjvOption()
        opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = True

        def tile(q, label, extra):
            d.qpos[:] = q
            mujoco.mj_forward(model, d)
            ren.update_scene(d, cam, opt)
            im = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(im)
            text = f"{name} | {label} | {extra}"
            dr.rectangle([0, 0, dr.textlength(text, font=font) + 16, 30], fill=(0, 0, 0))
            dr.text((8, 4), text, fill=(255, 255, 255), font=font)
            return np.asarray(im)

        mp4 = out / f"flex_{name}.mp4"
        cols = 2
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cols * W}x{H}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
            stdin=subprocess.PIPE,
        )
        last = None
        for f in range(n):
            t = f"t={(f + 1) * stride * model.opt.timestep:.2f}s"
            left = tile(cpu[f], f"CPU MuJoCo {mujoco.__version__}", t)
            if gpu is not None:
                right = tile(gpu[f], "GPU (this repo)", f"{t} maxerr={err[: f + 1].max() * 1e3:.2f}mm (now {err[f] * 1e3:.2f}mm)")
            else:
                right = np.zeros_like(left)
                im = Image.fromarray(right)
                ImageDraw.Draw(im).text((20, H // 2), f"GPU: not run ({reason[:60]})", fill=(255, 255, 255), font=font)
                right = np.asarray(im)
            last = np.hstack([left, right])
            ff.stdin.write(last.tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            sys.exit("ffmpeg failed")
        Image.fromarray(last).save(out / f"flex_{name}_last.png")
        (out / f"flex_{name}.log").write_text("\n".join(log) + (f"\nGPU skipped/failed: {reason}\n" if gpu is None else ""))
        print(f"{name}: wrote {mp4} ({n} frames, {fps:.1f} fps) cpu_badqacc={bad} " + (f"gpu_maxerr={err.max() * 1e3:.3f}mm" if err is not None else f"GPU: {reason}"))


if __name__ == "__main__":
    main()
