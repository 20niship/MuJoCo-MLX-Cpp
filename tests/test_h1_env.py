"""H1 envのスモーク。usage: python tests/test_h1_env.py [build_dir]
menagerieのunitree_h1(scripts/fetch_models.py)が無ければskip(77)。ゼロ行動・ランダム行動で観測69次元・報酬が有限、
リセット後も有限、既定姿勢で足が床に付いていること(init_height)を確認する。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
sys.path[:0] = [os.path.join(HERE, "..", "scripts", "examples", "h1")]
import numpy as np
import torch

import mjmlx_h1_env as E  # noqa: E402

if not E.h1_available():
    print("unitree_h1 model not found: skip")
    sys.exit(77)

N = 32
env = E.MjmlxH1Env(N, seed=0, device="cpu", generated_xml_path=f"/tmp/h1_test_{os.getpid()}.xml")
obs, _ = env.reset()
assert obs["policy"].shape == (N, 69), obs["policy"].shape
assert 0.9 < env.init_height < 1.2, env.init_height  # Isaac LabのH1_CFGはz=1.05

g = torch.Generator().manual_seed(0)
dones_total = 0
for i in range(100):
    a = torch.zeros(N, E.NJ) if i < 50 else torch.randn(N, E.NJ, generator=g)
    obs, r, d, extras = env.step(a)
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(r).all(), i
    dones_total += int(d.sum())
log = extras["log"]
assert all(np.isfinite(v) for v in log.values())
# 開始直後の足接触: 零行動で最初の数stepは立っていて(胴体が接触しない)、足は接地している
env2 = E.MjmlxH1Env(N, seed=1, device="cpu", generated_xml_path=f"/tmp/h1_test_{os.getpid()}.xml", obs_noise=False)
env2.reset()
for _ in range(5):
    _, _, d, ex = env2.step(torch.zeros(N, E.NJ))
assert ex["log"]["Metrics/foot_contact_frac"] > 0.5 and ex["log"]["Termination/base_contact"] == 0.0, ex["log"]
print("dones in 100 steps:", dones_total, "reward terms:", {k: round(float(v.mean()), 5) for k, v in env.last_reward_terms.items()})
print("PASS")
