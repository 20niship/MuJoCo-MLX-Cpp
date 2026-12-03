"""mjmlx_actuators.py(IdealPD/DCMotor/DelayedPD/ActuatorNetMLP)の単体テスト。物理simは不要。usage: python tests/test_actuator_models.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from mjmlx_actuators import ActuatorNetMLP, DCMotor, DelayedPDActuator, IdealPDActuator, NumpyMLP

N, J = 4, 3
z = np.zeros((N, J), np.float32)


def test_ideal():
    a = IdealPDActuator(N, J, stiffness=50.0, damping=0.5, effort_limit=[10, 20, 30])
    tau = a.compute(z + 0.1, z, z + 1.0)  # kp*0.1 - kd*1 = 4.5
    assert np.allclose(tau[:, 0], 4.5) and tau.shape == (N, J)
    big = a.compute(z + 5.0, z, z)  # 250 -> effort_limit
    assert np.allclose(big, [10, 20, 30])


def test_dc_motor():
    sat, vmax = 20.0, 10.0
    a = DCMotor(N, J, stiffness=1000.0, damping=0.0, saturation_effort=sat, velocity_limit=vmax, effort_limit=15.0)
    big = z + 100.0  # 目標誤差を大きくして常に飽和させる
    # スタール(qd=0): saturation=20だがeffort_limit=15で頭打ち
    assert np.allclose(a.compute(big, z, z), 15.0)
    # qd=v/2: tau_max = 20*(1-0.5)=10。逆向き(減速側)は20*(-1-0.5)=-30 -> -15
    assert np.allclose(a.compute(big, z, z + 5.0), 10.0)
    assert np.allclose(a.compute(-big, z, z + 5.0), -15.0)
    # 無負荷速度qd=vmax: 正方向トルク0
    assert np.allclose(a.compute(big, z, z + vmax), 0.0)
    # vmaxを超えても負にならない(0でクリップ)
    assert np.allclose(a.compute(big, z, z + 2 * vmax), 0.0)
    # 範囲内ならPDそのまま
    assert np.allclose(a.compute(z + 0.001, z, z), 1.0)


def test_delay():
    a = DelayedPDActuator(N, J, stiffness=1.0, damping=0.0, min_delay=2, max_delay=2)
    outs = [a.compute(z + float(k), z, z)[0, 0] for k in range(1, 7)]  # 目標 1..6
    assert outs == [1, 1, 1, 2, 3, 4], outs  # 立ち上がりは最古の値、その後2step遅れ
    a.reset()
    assert np.allclose(a.compute(z + 9.0, z, z), 9.0)  # reset後は履歴を持たない
    b = DelayedPDActuator(1000, 1, 1.0, 0.0, min_delay=0, max_delay=3, seed=0)
    assert set(np.unique(b.delay)) == {0, 1, 2, 3}


def test_actuator_net():
    # 入力 [err(t), err(t-1), vel(t), vel(t-1)] -> 1層の線形MLP(W=[2,0,-0.5,0], b=0.1)
    w = np.array([[2.0, 0.0, -0.5, 0.0]])
    net = NumpyMLP([(w, np.array([0.1]))])
    a = ActuatorNetMLP(N, J, net, input_idx=(0, 1), pos_scale=1.0, vel_scale=1.0, torque_scale=2.0, effort_limit=5.0)
    tau = a.compute(z + 0.5, z, z + 1.0)
    assert tau.shape == (N, J)
    assert np.allclose(tau, (2.0 * 0.5 - 0.5 * 1.0 + 0.1) * 2.0)  # 1.2
    # 履歴: 2回目のerr(t-1)は前回のerr=0.5だが重み0なので影響しない。入力が大きければクリップ
    assert np.allclose(a.compute(z + 10.0, z, z), 5.0)
    # 隠れ層ありでも形状が合う
    net2 = NumpyMLP([(np.ones((8, 4)), np.zeros(8)), (np.ones((1, 8)), np.zeros(1))], "softsign")
    assert ActuatorNetMLP(N, J, net2, input_idx=(0, 1)).compute(z + 0.1, z, z).shape == (N, J)


def test_torch_matches_numpy():
    try:
        import torch
    except ImportError:
        print("torch無し: skip")
        return
    rng = np.random.default_rng(0)
    q, qd, qt = (rng.normal(size=(N, J)).astype(np.float32) for _ in range(3))
    mk = lambda: DCMotor(N, J, 40.0, 0.5, 23.5, 30.0, 23.5)
    assert np.allclose(mk().compute(qt, q, qd * 20), mk().compute(*(torch.from_numpy(x) for x in (qt, q, qd * 20))).numpy(), atol=1e-5)
    d_np, d_t = DelayedPDActuator(N, J, 1.0, 0.0, min_delay=1, max_delay=1), DelayedPDActuator(N, J, 1.0, 0.0, min_delay=1, max_delay=1)
    for _ in range(3):
        qt = rng.normal(size=(N, J)).astype(np.float32)
        assert np.allclose(d_np.compute(qt, q, qd), d_t.compute(torch.from_numpy(qt), torch.from_numpy(q), torch.from_numpy(qd)).numpy())
    w = rng.normal(size=(1, 4)).astype(np.float32)
    n_np = ActuatorNetMLP(N, J, NumpyMLP([(w, np.zeros(1))]), input_idx=(0, 1))
    n_t = ActuatorNetMLP(N, J, torch.nn.Sequential(torch.nn.Linear(4, 1, bias=False)), input_idx=(0, 1))
    n_t.net[0].weight.data = torch.from_numpy(w)
    for _ in range(3):
        assert np.allclose(n_np.compute(qt, q, qd), n_t.compute(*(torch.from_numpy(x) for x in (qt, q, qd))).detach().numpy(), atol=1e-5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
