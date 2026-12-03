"""Go2 envの actuator_model オプションのスモーク。usage: python tests/test_go2_actuator_env.py [build_dir]
- 'dc' / 'net' が数十step落ちず有限、
- PDを模したダミーMLPのnetはXMLのposition actuator(ideal)に近い軌道になる、
- 既定('ideal')は従来のコードパスのまま(torque_modeでXMLを変えない)。
Go2モデル(scripts/fetch_models.py)が無ければskip(77)。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
sys.path[:0] = [os.path.join(HERE, "..", "scripts", "examples", "go2")]
import numpy as np
import torch
import vkmujoco  # noqa: E402
import mjmlx_go2_env as E  # noqa: E402
from mjmlx_actuators import NumpyMLP  # noqa: E402

if not os.path.exists(os.path.abspath(E._go2_xml_path())):
    print("Go2 model not found: skip")
    sys.exit(77)

N, STEPS = 16, 40


def run(**kw):
    env = E.MjmlxGo2Env(N, 0.3, 1.0, seed=0, terrain_seed=0, flat_terrain=True, device="cpu", generated_xml_path=f"/tmp/go2_act_{os.getpid()}.xml", **kw)
    env.reset()
    act = torch.zeros(N, 12)
    rs = []
    for _ in range(STEPS):
        o, r, d, _ = env.step(act)
        rs.append(r)
    assert torch.isfinite(o["policy"]).all() and torch.isfinite(torch.stack(rs)).all()
    return env, o["policy"].numpy()


_, o_ideal = run()
assert o_ideal.shape == (N, 48)
env_dc, o_dc = run(actuator_model="dc")
assert o_dc.shape == o_ideal.shape and env_dc._act is not None

# PD(kp=50,kd=0.5)を再現するダミーMLP: 入力[err(t..t-2),vel(t..t-2)] -> 50*err - 0.5*vel(23.5でクリップ)
pd = NumpyMLP([(np.array([[E.ACT_KP, 0, 0, -E.ACT_KD, 0, 0]]), np.zeros(1))])
env_net, o_net = run(actuator_model="net", actuator_net=pd)
# 関節角(観測の18:30)が従来の陽的PDと数cm以内(トルク飽和23.5 vs 24、1step遅れで厳密一致はしない)
d = np.abs(o_net[:, 18:30] - o_ideal[:, 18:30]).mean()
print("mean |dq| net-PD vs ideal:", d)
assert d < 0.05, d

try:
    run(actuator_model="net")
    raise SystemExit("net without actuator_net should fail")
except ValueError:
    pass
print("PASS")
