#!/usr/bin/env python3
"""平行光源の影(castshadow)をMuJoCo標準レンダラ(mujoco.Renderer, GL要)と比較する。

指標: (a) 影あり画像のRGB平均絶対差(両者がシーンを描いた画素, 0-255)
      (b) 影マスク(同じレンダラのcastshadow=false画像より輝度が20以上落ちた画素)のIoU
      (c) castshadow=false のとき影なし(=従来経路)と一致すること(影が出ない)

usage: test_camera_shadow.py BUILD_DIR [OUT_DIR]
"""

import os
import sys
import tempfile

os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") else "egl")
sys.path.insert(0, sys.argv[1])
import mujoco
import numpy as np
import vkmujoco
from PIL import Image

OUT = sys.argv[2] if len(sys.argv) > 2 else None
W = H = 128
fails = []


def check(name, ok, msg):
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)
    if not ok:
        fails.append(name)


def render_both(xml, cam="c", n_env=1):
    path = os.path.join(tempfile.mkdtemp(), "m.xml")
    open(path, "w").write(xml)
    model = vkmujoco.load_model(path)
    sim = vkmujoco.create_batched(model, n_env, use_gpu=True)
    c = vkmujoco.create_camera(sim, W, H)
    c.render()
    rgb, dep = c.rgb()[0, 0], c.depth()[0, 0]
    assert all(np.array_equal(c.rgb()[e, 0], rgb) for e in range(n_env)), "env間でRGBが一致しない"
    m = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    r = mujoco.Renderer(m, H, W)
    r.update_scene(data, camera=cam)
    rgb_m = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(data, camera=cam)
    dep_m = r.render().copy()
    return rgb, dep, rgb_m, dep_m


def scene(shadow, ldir="0.4 0.3 -1"):
    return f"""<mujoco><option gravity="0 0 0"/>
<visual><headlight ambient="0.2 0.2 0.2" diffuse="0 0 0" specular="0 0 0"/></visual>
<worldbody>
  <light pos="0 0 5" dir="{ldir}" directional="true" castshadow="{shadow}" diffuse="0.8 0.8 0.8" specular="0 0 0"/>
  <geom type="plane" size="4 4 0.1" rgba="0.8 0.8 0.8 1"/>
  <geom type="box" size="0.5 0.5 0.5" pos="0 0 0.5" rgba="0.8 0.3 0.2 1"/>
  <geom type="sphere" size="0.4" pos="-1.3 0.8 1.0" rgba="0.2 0.4 0.9 1"/>
  <geom type="capsule" size="0.15 0.6" pos="1.4 -0.6 0.8" euler="0 40 0" rgba="0.3 0.8 0.3 1"/>
  <camera name="c" pos="0 -5.5 4.5" xyaxes="1 0 0 0 0.62 0.78" fovy="45"/>
</worldbody></mujoco>"""


def dilate(m, r=2):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def lum(x):
    return x.astype(float) @ np.array([0.3, 0.59, 0.11])


def run(name, ldir, thr_rgb, thr_iou, n_env=1):
    rgb, dep, rgb_m, dep_m = render_both(scene("true", ldir), n_env=n_env)
    rgb0, dep0, rgb0_m, _ = render_both(scene("false", ldir))
    both = (dep < 99) & (dep_m < 50)
    err = np.abs(rgb.astype(int) - rgb_m.astype(int))[both].mean()
    sm_mine = (lum(rgb0) - lum(rgb) > 20) & both
    sm_ref = (lum(rgb0_m) - lum(rgb_m) > 20) & both
    # MuJoCoの影はacne(点状のノイズ)を含むので、IoUでなく2px膨張した相手マスクに対する適合率/再現率で見る。
    prec = (sm_mine & dilate(sm_ref)).sum() / max(sm_mine.sum(), 1)
    rec = (sm_ref & dilate(sm_mine)).sum() / max(sm_ref.sum(), 1)
    iou = min(prec, rec)
    print(f"{name}: mean|RGB diff|={err:.2f} shadow px mine={sm_mine.sum()} mujoco={sm_ref.sum()} precision={prec:.3f} recall={rec:.3f}")
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        Image.fromarray(np.concatenate([rgb, rgb_m], axis=1)).save(f"{OUT}/shadow_{name}.png")
    check(f"{name}_rgb", err < thr_rgb, f"{err:.2f} < {thr_rgb}")
    check(f"{name}_shadow_px", sm_mine.sum() > 300 and prec > thr_iou[0] and rec > thr_iou[1], f"precision {prec:.3f} > {thr_iou[0]}, recall {rec:.3f} > {thr_iou[1]}")
    # castshadow=false は影なし(従来経路)のRGBがMuJoCoと一致
    err0 = np.abs(rgb0.astype(int) - rgb0_m.astype(int))[both].mean()
    check(f"{name}_noshadow_rgb", err0 < 3.0, f"{err0:.2f} < 3.0")
    return sm_mine.sum()


run("dir_a", "0.4 0.3 -1", 12.0, (0.8, 0.3))
run("dir_b", "-0.8 0.2 -1", 6.0, (0.8, 0.6))
run("dir_multi_env", "-0.8 0.2 -1", 6.0, (0.8, 0.6), n_env=3)

print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
