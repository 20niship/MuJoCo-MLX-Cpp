#!/usr/bin/env python3
"""動くbodyに付いたlight(fixed/track/trackcom/targetbody/targetbodycom)とtrackcom/targetbodycomカメラを、
MuJoCo標準レンダラ(mujoco.Renderer, GL要)と画素値(RGB)で比較する。

指標: 両者がgeomを描いた画素(depth<99)での RGB平均絶対差 (0-255)。
さらに「ライト/カメラが動いた効果」(qpos0とqposの自分の画像の差)が、MuJoCoとの差より十分大きいことを確かめる
(動きを無視する実装=qpos0固定のライトでは落ちる)。

usage: test_camera_light.py BUILD_DIR [OUT_DIR]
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


def render_pair(xml, qs, cam="c"):
    """qs: qposのリスト。各qposでの(自分のRGB, depth, MuJoCoのRGB, depth)を返す。"""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "m.xml")
    open(path, "w").write(xml)
    model = vkmujoco.load_model(path)
    sim = vkmujoco.create_batched(model, 1, use_gpu=True)
    c = vkmujoco.create_camera(sim, W, H)
    m = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    ci = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)  # カメラは宣言順(model順)のidで並ぶ
    out = []
    for q in qs:
        sim.set_state(np.asarray(q, np.float32)[None], np.zeros((1, m.nv), np.float32))
        c.render()
        rgb, dep = c.rgb()[0, ci].copy(), c.depth()[0, ci].copy()
        data.qpos[:] = q
        mujoco.mj_forward(m, data)
        r.update_scene(data, camera=cam)
        rgb_m = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera=cam)
        dep_m = r.render().copy()
        r.disable_depth_rendering()
        out.append((rgb, dep, rgb_m, dep_m))
    return out


def rgb_diff(a, da, b, db):
    mask = (da < 99) & (db < 0.5 * 100)
    return np.abs(a.astype(int) - b.astype(int))[mask].mean(), mask.sum()


def run(name, xml, qs, thr, cam="c", min_effect=2.0):
    res = render_pair(xml, qs, cam)
    errs = []
    for k, (rgb, dep, rgb_m, dep_m) in enumerate(res):
        e, n = rgb_diff(rgb, dep, rgb_m, dep_m)
        errs.append(e)
        print(f"{name}[{k}]: mean |RGB diff| = {e:.2f} / 255 over {n} px")
        if OUT:
            os.makedirs(OUT, exist_ok=True)
            Image.fromarray(np.concatenate([rgb, rgb_m], axis=1)).save(f"{OUT}/light_{name}_{k}.png")
    check(f"{name}_rgb", max(errs) < thr, f"max {max(errs):.2f} < {thr}")
    # 動きの効果: 移動前後の(自分の)画像差 > min_effect かつ、MuJoCoでも同程度に変わっている
    mine = np.abs(res[0][0].astype(int) - res[-1][0].astype(int)).mean()
    ref = np.abs(res[0][2].astype(int) - res[-1][2].astype(int)).mean()
    check(f"{name}_effect", mine > min_effect and abs(mine - ref) < 0.5 * ref, f"moved-vs-rest diff mine={mine:.2f} mujoco={ref:.2f}")


def scene(light, extra_body="", cam='<camera name="c" pos="0 -6 4" xyaxes="1 0 0 0 0.55 0.83" fovy="50"/>'):
    return f"""<mujoco><option gravity="0 0 0"/>
<visual><headlight ambient="0.1 0.1 0.1" diffuse="0 0 0" specular="0 0 0"/></visual>
<worldbody>
  <geom type="plane" size="6 6 0.1" rgba="0.7 0.7 0.7 1"/>
  <geom type="box" size="0.6 0.6 0.6" pos="0 0 0.6" rgba="0.8 0.3 0.2 1"/>
  <geom type="sphere" size="0.5" pos="-1.8 0 0.5" rgba="0.2 0.4 0.9 1"/>
  <geom type="sphere" size="0.5" pos="1.8 0 0.5" rgba="0.3 0.8 0.3 1"/>
  <body name="mover" pos="0 -2 2.5">
    <joint name="sx" type="slide" axis="1 0 0"/>
    <geom type="sphere" size="0.05" rgba="1 1 0 1" contype="0" conaffinity="0"/>
    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
    {light}
    {extra_body}
  </body>
  {cam}
</worldbody></mujoco>"""


# cutoff=180で点光源(spotの円錐は本テストの対象外)。
LIGHT_ATTR = 'cutoff="180" castshadow="false" diffuse="0.9 0.9 0.9" specular="0.3 0.3 0.3" ambient="0 0 0"'

# 1) fixed point light on a moving body (slide x: 0 -> 2.5)。qpos0固定だと動きが出ない。
run("fixed_point", scene(f'<light pos="0 0 0" dir="0 0.5 -1" mode="fixed" {LIGHT_ATTR}/>'), [[0.0], [2.5]], 8.0)
# 2) track(世界向き固定、位置のみbodyに追従)の指向性ライト。
run("track_dir", scene(f'<light pos="0 0 0" dir="1 0.5 -1" directional="true" mode="track" {LIGHT_ATTR}/>'), [[0.0], [2.5]], 8.0, min_effect=0.0)
# 3) trackcom: 子bodyに質量を持たせてsubtree_com != xposにする点光源。
child = '<body pos="0 0 -1.2"><geom type="sphere" size="0.1" mass="20" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/></body>'
run("trackcom_point", scene(f'<light pos="0 0 0" dir="0 0 -1" mode="trackcom" {LIGHT_ATTR}/>', child), [[0.0], [2.5]], 8.0)
# 4) targetbody / targetbodycom: 向きが目標bodyを追う(spot)。
tgt = (
    '<body name="tgt" pos="3 -2 0.3"><joint type="slide" axis="0 1 0"/><geom type="sphere" size="0.1" mass="1" contype="0" conaffinity="0"/>'
    '<body pos="0 0 3"><geom type="sphere" size="0.1" mass="30" contype="0" conaffinity="0"/></body></body>'
)
xml4 = scene(f'<light pos="0 0 0" mode="targetbodycom" target="tgt" {LIGHT_ATTR}/>').replace("</worldbody>", tgt + "</worldbody>")
run("targetbodycom_point", xml4, [[0.0, 0.0], [2.5, 0.0]], 8.0, min_effect=0.0)

# 5) trackcomカメラ: com追従(カメラ姿勢は世界固定)。bodyが動くと視点が平行移動する。
camtc = '<camera name="ctc" pos="0 -5 0" xyaxes="1 0 0 0 0 1" mode="trackcom" fovy="45"/>'
run("trackcom_camera", scene(f'<light pos="0 0 3" dir="0 0 -1" directional="true" {LIGHT_ATTR}/>', child + camtc), [[0.0], [2.0]], 8.0, cam="ctc")
# 6) targetbodycomカメラ: 目標bodyのcomを向く。
camtb = '<camera name="ctb" pos="0 -6 3" mode="targetbodycom" target="tgt" fovy="45"/>'
xml6 = scene(f'<light pos="0 0 3" dir="0 0 -1" directional="true" {LIGHT_ATTR}/>', camtb).replace("</worldbody>", tgt + "</worldbody>")
run("targetbodycom_camera", xml6, [[0.0, 0.0], [0.0, 1.5]], 8.0, cam="ctb")

print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
