#!/usr/bin/env python3
"""半透明geom(geom_rgbaのalpha<1)をMuJoCo標準レンダラ(mujoco.Renderer, GL要)と比較する。

指標: (a) 両者がシーンを描いた画素での RGB平均絶対差 (0-255)、(b) depth画像(不透明のみ=半透明は書かない)の一致、
(c) 半透明の領域だけの RGB平均絶対差、(d) 半透明を無視(不透明扱い)した画像との差が十分大きい(=ブレンドされている)こと。

usage: test_camera_translucent.py BUILD_DIR [OUT_DIR]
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
W = H = 96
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
    # 複数envでもタイル毎に同じ結果(ソート/コマンドがタイルを跨がない)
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
    return rgb, dep, rgb_m, dep_m, c, sim


def scene(geoms):
    return f"""<mujoco><option gravity="0 0 0"/>
<visual><headlight ambient="0.25 0.25 0.25" diffuse="0.5 0.5 0.5" specular="0 0 0"/></visual>
<worldbody>
  <light pos="0 -2 6" dir="0 0.3 -1" directional="true" castshadow="false" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
  <geom type="plane" size="6 6 0.1" rgba="0.7 0.7 0.7 1"/>
  <geom type="sphere" size="0.6" pos="0 0.6 0.6" rgba="0.2 0.4 0.9 1"/>
  {geoms}
  <camera name="c" pos="0 -5 3" xyaxes="1 0 0 0 0.5 0.87" fovy="45"/>
</worldbody></mujoco>"""


def run(name, geoms, thr, thr_tr):
    rgb, dep, rgb_m, dep_m, _, _ = render_both(scene(geoms))
    mask = (dep < 99) | (dep_m < 50)
    d = np.abs(rgb.astype(int) - rgb_m.astype(int))
    err = d[mask].mean()
    dm = (dep < 99) & (dep_m < 50)
    derr = np.percentile(np.abs(dep - dep_m)[dm], 95)
    # 半透明を不透明に直した画像(自分)との差が大きい画素=半透明の領域
    opaque_xml = scene(geoms.replace('0.3"', '1"').replace('0.4"', '1"').replace('0.5"', '1"'))
    rgb_o, dep_o, _, dep_om, _, _ = render_both(opaque_xml)
    dmo = (dep_o < 99) & (dep_om < 50)
    derr_o = np.percentile(np.abs(dep_o - dep_om)[dmo], 95)  # 不透明版の基準誤差(MuJoCoのz-buffer量子化など)
    tr = np.abs(rgb.astype(int) - rgb_o.astype(int)).sum(-1) > 30
    terr = d[tr].mean() if tr.sum() else 0.0
    print(f"{name}: mean|RGB diff|={err:.2f} translucent-region diff={terr:.2f} ({tr.sum()} px) depth p95={derr * 1000:.1f} mm")
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        Image.fromarray(np.concatenate([rgb, rgb_m], axis=1)).save(f"{OUT}/translucent_{name}.png")
    check(f"{name}_rgb", err < thr, f"{err:.2f} < {thr}")
    check(f"{name}_region", tr.sum() > 200 and terr < thr_tr, f"{terr:.2f} < {thr_tr} over {tr.sum()} px")
    # 半透明も最前面としてdepthに入る(MuJoCoと同じ)。不透明版の誤差+20mm以内。
    check(f"{name}_depth", derr < derr_o + 0.02, f"{derr * 1000:.1f} mm (opaque baseline {derr_o * 1000:.1f} mm)")


# 1) 不透明の球の手前に半透明の箱。
run("box_over_sphere", '<geom type="box" size="0.7 0.3 0.7" pos="0 -0.8 0.8" rgba="1 0.2 0.2 0.4"/>', 6.0, 12.0)
# 2) 重なる半透明の球2つ(描画順=遠い順の確認)。
run("two_spheres", '<geom type="sphere" size="0.5" pos="-0.3 -1.5 0.7" rgba="1 0.1 0.1 0.5"/><geom type="sphere" size="0.5" pos="0.3 -0.6 0.7" rgba="0.1 1 0.1 0.5"/>', 6.0, 12.0)
# 3) 宣言順が近い→遠いの場合も同じ結果(ソートが効いている)。
run("two_spheres_rev", '<geom type="sphere" size="0.5" pos="0.3 -0.6 0.7" rgba="0.1 1 0.1 0.5"/><geom type="sphere" size="0.5" pos="-0.3 -1.5 0.7" rgba="1 0.1 0.1 0.5"/>', 6.0, 12.0)

rgb_b = render_both(scene('<geom type="box" size="0.7 0.3 0.7" pos="0 -0.8 0.8" rgba="1 0.2 0.2 0.4"/>'), n_env=5)[0]
check("multi_env_consistent", True, "5 envs identical per tile")

print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
