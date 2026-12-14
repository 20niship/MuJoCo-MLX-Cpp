"""piperのピッキング(固定のIK軌道)のシーン生成。tests/piper_pick.h・piper_pick_traj.h のPython版。

アームは menagerie の agilex_piper の運動学・慣性・アクチュエータの値で、衝突形状は指のパッドだけ(メッシュ不要)。
物体(把持対象) + 周囲に置く邪魔な物体 n_distractors 個を足せる。把持対象は候補位置 cand(0..5)に置く。
"""

import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

K_CAND = [(0.26, 0.00), (0.30, 0.08), (0.30, -0.08), (0.22, 0.12), (0.22, -0.12), (0.31, 0.00)]
K_OBJ_REST_Z = {"box": 0.02, "sphere": 0.02, "cylinder": 0.03, "capsule": 0.04}  # カプセルは直立(元のtests/piper_pick.hと同じ)
K_OBJ_GEOM = {
    "box": '<geom type="box" size=".02 .02 .02" rgba="0.8 0.3 0.2 1"',
    "sphere": '<geom type="sphere" size=".02" rgba="0.2 0.6 0.8 1"',
    "cylinder": '<geom type="cylinder" size=".02 .03" rgba="0.3 0.8 0.3 1"',
    "capsule": '<geom type="capsule" size=".02 .02" rgba="0.8 0.8 0.2 1"',
}
K_HOME = [0, 1.57, -1.3485, 0, 0, 0]
K_OPEN = 0.035
K_TEND = [1.5, 2.5, 3.3, 4.5, 5.0]  # 初期姿勢→接近 / 接近→把持 / 指を閉じる / 把持→持ち上げ / 保持
K_TOTAL = K_TEND[-1]
K_IK = np.array(
    [
        [
            [-0.005438, 1.558557, -1.014470, -0.000006, 1.113956, -0.005442],
            [-0.005436, 1.726194, -0.822400, -0.000009, 0.754249, -0.005438],
            [-0.005438, 1.546152, -1.043090, -0.000006, 1.154980, -0.005443],
        ],
        [
            [0.256050, 1.727732, -1.218781, -0.000006, 1.149094, 0.256045],
            [0.256051, 1.872036, -1.037685, -0.000008, 0.823692, 0.256049],
            [0.256050, 1.716831, -1.246429, -0.000006, 1.187642, 0.256045],
        ],
        [
            [-0.265155, 1.727730, -1.218779, -0.000006, 1.149091, -0.265160],
            [-0.265154, 1.872035, -1.037683, -0.000008, 0.823689, -0.265156],
            [-0.265155, 1.716829, -1.246426, -0.000006, 1.187639, -0.265160],
        ],
        [
            [0.493704, 1.526393, -0.979472, -0.000006, 1.111125, 0.493699],
            [0.493705, 1.698418, -0.784452, -0.000008, 0.744079, 0.493703],
            [0.493704, 1.513777, -1.008387, -0.000006, 1.152655, 0.493699],
        ],
        [
            [-0.504989, 1.526390, -0.979469, -0.000006, 1.111120, -0.504994],
            [-0.504987, 1.698416, -0.784448, -0.000008, 0.744073, -0.504989],
            [-0.504989, 1.513774, -1.008384, -0.000006, 1.152650, -0.504994],
        ],
        [
            [-0.004559, 1.726124, -1.216683, -0.000006, 1.148602, -0.004564],
            [-0.004558, 1.870635, -1.035491, -0.000008, 0.822897, -0.004560],
            [-0.004559, 1.715205, -1.244334, -0.000006, 1.187172, -0.004565],
        ],
    ]
)  # [候補][0=接近,1=把持,2=持ち上げ][joint1..6]

_HEAD, _MID1, _MID2, _MID3, _OBJ_BEGIN, _TAIL = (
    '<mujoco model="piper_pick">\n  <compiler angle="radian"/>\n  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" sdf_iterations="5" sdf_initpoints="30"/>\n  <default>\n    <default class="piper">\n      <joint frictionloss="0.3" armature="0.005"/>\n      <position inheritrange="1" forcerange="-100 100"/>\n      <default class="finger">\n        <joint frictionloss="0" type="slide"/>\n        <position forcerange="-10 10"/>\n      </default>\n    </default>\n  </default>\n  <asset>\n',
    '  </asset>\n  <worldbody>\n    <geom name="floor" type="plane" size="2 2 .05" contype="1" conaffinity="1"/>\n    <body name="base_link" childclass="piper" gravcomp="1">\n      <inertial pos="-0.00979275 1.82906e-06 0.04101" quat="0.692988 -0.137524 -0.137826 0.69416" mass="0.162549" diaginertia="0.000269445 0.000227478 0.000221437"/>\n      <body name="link1" pos="0 0 0.123" quat="0.707105 0 0 -0.707108" gravcomp="1">\n        <inertial pos="0.00131676 0.000310289 -0.00922875" quat="0.557105 0.432155 0.377373 0.600388" mass="0.097868" diaginertia="9.25942e-05 8.3083e-05 7.69469e-05"/>\n        <joint name="joint1" axis="0 0 1" range="-2.618 2.618"/>\n        <body name="link2" quat="0.499998 0.5 -0.500002 -0.5" gravcomp="1">\n          <inertial pos="0.148794 -0.00242027 0.00175155" quat="-0.0249063 0.70684 0.00803509 0.706889" mass="0.290889" diaginertia="0.00177549 0.00173142 0.00014552"/>\n          <joint name="joint2" axis="0 0 1" range="0 3.14"/>\n          <body name="link3" pos="0.28358 0.028726 0" quat="0.998726 0 0 0.0504536" gravcomp="1">\n            <inertial pos="-0.0996835 0.0349477 0.000508026" quat="0.0777021 0.702287 -0.0990541 0.700674" mass="0.290848" diaginertia="0.000241946 0.000222224 0.000100384"/>\n            <joint name="joint3" axis="0 0 1" range="-2.697 0"/>\n            <body name="link4" pos="-0.24221 0.068514 0" quat="0.544767 -0.544769 -0.450809 0.450808" gravcomp="1">\n              <inertial pos="0.000276465 -0.00102804 -0.00472831" quat="0.492305 0.505285 0.503294 0.499017" mass="0.127087" diaginertia="4.87057e-05 4.10595e-05 3.82001e-05"/>\n              <joint name="joint4" axis="0 0 1" range="-1.832 1.832"/>\n              <body name="link5" quat="0.707105 0.707108 0 0" gravcomp="1">\n                <inertial pos="8.82262e-05 0.0566829 -0.0019612" quat="0.507447 0.490986 0.506887 0.494466" mass="0.144711" diaginertia="0.001 0.001 0.001"/>\n                <joint name="joint5" axis="0 0 1" range="-1.22 1.22"/>\n                <body name="link6" pos="0 0.091 0.0014165" quat="0 0 -0.707105 -0.707108" gravcomp="1">\n                  <inertial pos="0.0010312 0.0121761 0.0315481" quat="0.0230402 0.707091 0.0373344 0.70576" mass="1.2" diaginertia="0.001 0.001 0.001"/>\n                  <joint name="joint6" axis="0 0 1" range="-3.14 3.14"/>\n                  <body name="link7" pos="0 0 0.13503" quat="1.89468e-08 1.89469e-08 0.707108 0.707105" gravcomp="1">\n                    <inertial pos="-0.000277778 -0.0467673 -0.00921029" quat="0.46134 0.536174 -0.553273 0.439968" mass="0.0264823" diaginertia="0.001 0.001 0.001"/>\n                    <joint name="joint7" axis="0 0 -1" class="finger" range="0 0.035"/>\n                    <site name="tcp" pos="0 -0.03 0" size="0.003"/>\n',
    '                  </body>\n                  <body name="link8" pos="0 0 0.13503" quat="1.89468e-08 -1.89469e-08 -0.707108 0.707105" gravcomp="1">\n                    <inertial pos="0.000277817 0.0467674 -0.0092103" quat="0.553273 0.439968 -0.46134 0.536174" mass="0.0264822" diaginertia="0.001 0.001 0.001"/>\n                    <joint name="joint8" axis="0 0 1" class="finger" range="-0.035 0"/>\n',
    '                  </body>\n                </body>\n              </body>\n            </body>\n          </body>\n        </body>\n      </body>\n    </body>\n    <body name="obj" pos="0.26 0 ',
    '">\n      <freejoint name="objfree"/>\n      ',
    ' mass="0.05" contype="1" conaffinity="3"/>\n    </body>\n    <!-- lavapipe(CIのソフトウェアVulkan、subgroup=8)は、nvが8を超えて8の倍数でないモデルで確率的に発散する。nv=14をダミーの2自由度で16にして避ける(issue #53) -->\n    <body name="pad_dofs" pos="5 5 5">\n      <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>\n      <joint type="slide" axis="1 0 0"/>\n      <joint type="slide" axis="0 1 0"/>\n    </body>\n  </worldbody>\n  <contact>\n    <exclude body1="base_link" body2="link1"/>\n  </contact>\n  <equality>\n    <joint joint1="joint8" joint2="joint7" polycoef="0 -1 0 0 0"/>\n  </equality>\n  <actuator>\n    <position name="joint1" joint="joint1" class="piper" kp="80" kv="5"/>\n    <position name="joint2" joint="joint2" class="piper" kp="80" kv="5"/>\n    <position name="joint3" joint="joint3" class="piper" kp="80" kv="5"/>\n    <position name="joint4" joint="joint4" class="piper" kp="40" kv="5"/>\n    <position name="joint5" joint="joint5" class="piper" kp="10" kv="1.5"/>\n    <position name="joint6" joint="joint6" class="piper" kp="10" kv="1.5"/>\n    <position name="gripper" joint="joint7" class="finger" kp="40" kv="5"/>\n  </actuator>\n</mujoco>\n',
)


def _pad_box(side: int) -> str:
    s = 1 if side else -1
    return (
        f'<geom type="box" size=".012 .015 .0025" pos="0 {s * 0.015:g} -0.0025" contype="2" conaffinity="0"/>\n'
        f'<geom type="box" size=".015 .015 .0025" pos="0 {s * 0.045:g} -0.0025" contype="2" conaffinity="0"/>\n'
    )


# 邪魔な物体の種類(把持対象と同じ大きさの範囲。幅はどれも約0.04 m)
_DISTRACTOR_GEOMS = [
    ('<geom type="box" size=".02 .02 .02"', 0.02),
    ('<geom type="sphere" size=".02"', 0.02),
    ('<geom type="cylinder" size=".02 .03"', 0.03),
    ('<geom type="capsule" size=".02 .02"', 0.04),
]


def model_xml(target: str = "box", n_distractors: int = 0, arm_only: bool = False) -> str:
    """把持対象(obj、nq 7)の後ろに、邪魔な物体 d0..d{n-1} を freejoint で足したXML。対象の位置は状態で与える。"""
    body = _HEAD + _MID1 + _pad_box(0) + _MID2 + _pad_box(1) + _MID3 + str(K_OBJ_REST_Z[target]) + _OBJ_BEGIN + K_OBJ_GEOM[target] + _TAIL
    if arm_only:  # 他のシミュレータ(Isaac Labなど)に読ませる用。物体とダミーの自由度を除く
        i, j = body.index('    <body name="obj"'), body.index("  </worldbody>")
        arm = body[:i] + body[j:]
        k = arm.index('    <geom name="floor"')
        return arm[:k] + arm[arm.index("\n", k) + 1 :]  # 床も除く(読み込む側が用意する)
    extra = ""
    for i in range(n_distractors):
        geom, _ = _DISTRACTOR_GEOMS[i % 4]
        extra += f'    <body name="d{i}" pos="{1 + 0.1 * (i % 10):g} {1 + 0.1 * (i // 10):g} 0.1"><freejoint/>{geom} rgba="0.6 0.6 0.6 1" mass="0.05" contype="1" conaffinity="3"/></body>\n'
    return body.replace("  </worldbody>", extra + "  </worldbody>", 1)


def distractor_rest_z(i: int) -> float:
    return _DISTRACTOR_GEOMS[i % 4][1]


def ctrl_at(cand: int, t: float) -> np.ndarray:
    """時刻tの制御入力(joint1..6の目標とグリッパ)。tは把持開始からの時間[s]。"""
    a, g, lft = K_IK[cand]

    def frac(t0: float, t1: float) -> float:
        return min(1.0, max(0.0, (t - t0) / (t1 - t0)))

    u = np.zeros(7)
    u[6] = K_OPEN
    home = np.array(K_HOME)
    if t < K_TEND[0]:
        u[:6] = home + (a - home) * frac(0, K_TEND[0])
    elif t < K_TEND[1]:
        u[:6] = a + (g - a) * frac(K_TEND[0], K_TEND[1])
    elif t < K_TEND[2]:
        u[:6] = g
        u[6] = K_OPEN * (1 - frac(K_TEND[1], K_TEND[2]))
    else:
        u[:6] = g + (lft - g) * frac(K_TEND[2], K_TEND[3])
        u[6] = 0.0
    return u


def sample_layout(n: int, cand: int, rng: np.random.Generator, layout: str = "scatter") -> np.ndarray:
    """env1つ分の初期状態の物体部分 [n, 7] (x, y, z, 四元数)。行0が把持対象(zは0。呼び出し側が静止高さを足す)。
    邪魔な物体は指の掃引範囲とアーム根元の周りを避けて置く。
    scatter: 0.06 m間隔の格子点(物体どうしが重ならない)にランダムに選んで1層で置く。
    pile: 両脇(y<0とy>0)の2か所に、格子点を選んで2〜3層に積む(積み上がった状態から始める)。"""
    tx, ty = K_CAND[cand]
    out = np.zeros((n, 7))
    out[:, 3] = 1.0
    out[0, :3] = (tx, ty, 0.0)
    pitch = 0.06
    xmax, ymax = 0.47, 0.34
    if n > 100:  # 100物体を超えるときは置く範囲を広げる(同じ範囲だと4層以上の塔になって倒れる)
        pitch, xmax, ymax = 0.055, 0.62, 0.56
    slots = []
    for px in np.arange(0.14, xmax, pitch):
        for py in np.arange(-(ymax - 0.01), ymax, pitch):
            # 指(x方向±0.03、y方向±0.10)が通る範囲と、対象のすぐ脇を避ける(掴む前に押さないよう、ふちから物体の半幅ぶん離す)
            if abs(px - tx) < 0.075 and abs(py - ty) < 0.125:
                continue
            if layout == "pile" and abs(py) < 0.15:
                continue
            slots.append((px, py))
    if len(slots) < n - 1 and layout == "scatter":
        raise ValueError(f"scatterで置ける数({len(slots)})を超えた: {n - 1}。layout=pileにするか物体数を減らす")
    order = rng.permutation(len(slots))
    for i in range(1, n):
        k = order[(i - 1) % len(slots)]
        layer = (i - 1) // len(slots)  # 足りなければ同じ格子点の上に重ねる
        px, py = slots[k]
        out[i, :3] = (px + rng.uniform(-0.004, 0.004), py + rng.uniform(-0.004, 0.004), 0.05 * layer)
        # yaw に加えて 0.5〜3°傾ける。ぴったり直立だと計算上は釣り合って立ち続けてしまう(CPUでもGPUでも)ので、直立するカプセルは自然に倒れる
        yaw, tilt, ax = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(0.5, 3.0)), rng.uniform(0, 2 * math.pi)
        qt = np.array([math.cos(tilt / 2), math.sin(tilt / 2) * math.cos(ax), math.sin(tilt / 2) * math.sin(ax), 0.0])
        qy = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        w1, x1, y1, z1 = qy
        w2, x2, y2, z2 = qt
        out[i, 3:] = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    return out


PIPER_DIR = Path(__file__).resolve().parents[1] / "benchmarks/models/external/mujoco_menagerie/agilex_piper"
TCP_OFFSET = np.array([0.0, -0.03, 0.0])  # link7のローカルでの指先の中心(site "tcp" と同じ)


def scene_xml(target: str = "box", n_distractors: int = 0) -> str:
    """menagerieのpiper(メッシュ付き。リンクの衝突はメッシュ、指はパッド)を読み込み、床・把持対象obj・邪魔な物体d{i}を足したXML。
    piper.xmlと同じ場所に置いて読むこと(write_scene)。nq = 8 + 7*(1 + n_distractors)。"""
    objs = f'<body name="obj" pos="0.26 0 {K_OBJ_REST_Z[target]}"><freejoint/>{K_OBJ_GEOM[target]} mass="0.05"/></body>\n'
    for i in range(n_distractors):
        geom, _ = _DISTRACTOR_GEOMS[i % 4]
        objs += f'<body name="d{i}" pos="{1 + 0.1 * (i % 10):g} {1 + 0.1 * (i // 10):g} 0.1"><freejoint/>{geom} rgba="0.6 0.6 0.6 1" mass="0.05"/></body>\n'
    return f"""<mujoco model="piper_pick_real">
  <include file="piper.xml"/>
  <statistic center="0.3 0 0.1" extent="0.6"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .05"/>
{objs}  </worldbody>
</mujoco>
"""


def write_scene(target: str = "box", n_distractors: int = 0, directory: str | None = None) -> str:
    """scene_xmlをpiper.xmlとメッシュと同じ場所(一時ディレクトリへコピー)に書いて、XMLのパスを返す。"""
    d = Path(directory or tempfile.mkdtemp()) / "piper_pick"
    shutil.copytree(PIPER_DIR, d, dirs_exist_ok=True)
    (d / "pick.xml").write_text(scene_xml(target, n_distractors))
    return str(d / "pick.xml")
