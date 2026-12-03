"""Isaac Lab `ActuatorBase` 系相当のアクチュエータモデル(numpy / torch 両対応)。

バッチsimの`step`へ渡す`ctrl`の前段で、関節状態(q, qd)と目標から関節トルクを計算する。
XML側のアクチュエータをトルク直接入力(gain=1, bias=0)にしておけば、ここで求めたトルクをそのままctrlに渡せる。

    act = DCMotor(num_envs, 12, stiffness=50, damping=0.5, saturation_effort=23.5, velocity_limit=30, effort_limit=23.5)
    tau = act.compute(q_des, q, qd)   # (N, J)
    sim.step(tau, 1)

入力は全て(N, J)の同型配列(numpy.ndarray か torch.Tensor)。戻り値は入力と同じ型。
Isaac Labは物理stepごとにcomputeするので、decimationが>1ならstepごとに呼ぶこと。
"""

from __future__ import annotations

import numpy as np

try:  # torchは任意
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _is_torch(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _clip(x, lo, hi):
    if _is_torch(x):
        lo = torch.as_tensor(lo, dtype=x.dtype, device=x.device)
        hi = torch.as_tensor(hi, dtype=x.dtype, device=x.device)
        return torch.minimum(torch.maximum(x, lo), hi)
    return np.clip(x, lo, hi)


class IdealPDActuator:
    """tau = kp (q_des - q) + kd (qd_des - qd) + tau_ff を effort_limit でクリップ(Isaac Lab `IdealPDActuator`)。

    stiffness/damping/effort_limitはスカラまたは(J,)。effort_limit=Noneで無制限。
    """

    def __init__(self, num_envs: int, num_joints: int, stiffness, damping, effort_limit=None):
        self.num_envs, self.num_joints = num_envs, num_joints
        self.stiffness = np.broadcast_to(np.asarray(stiffness, np.float32), (num_joints,)).copy()
        self.damping = np.broadcast_to(np.asarray(damping, np.float32), (num_joints,)).copy()
        self.effort_limit = None if effort_limit is None else np.broadcast_to(np.asarray(effort_limit, np.float32), (num_joints,)).copy()

    def reset(self, env_ids=None) -> None:
        """状態を持つモデル(Delay/Net)が上書きする。"""

    def _pd(self, q_des, q, qd, qd_des, tau_ff):
        kp, kd = _like(self.stiffness, q), _like(self.damping, q)
        tau = kp * (q_des - q) + kd * (qd_des - qd)
        return tau if tau_ff is None else tau + tau_ff

    def _limits(self, qd):
        """速度に依存するトルク範囲(lo, hi)。"""
        e = _like(self.effort_limit, qd)
        return -e, e

    def compute(self, q_des, q, qd, qd_des=None, tau_ff=None):
        qd_des = 0.0 if qd_des is None else qd_des
        tau = self._pd(q_des, q, qd, qd_des, tau_ff)
        if self.effort_limit is None:
            return tau
        lo, hi = self._limits(qd)
        return _clip_t(tau, lo, hi)


class DCMotor(IdealPDActuator):
    """速度-トルク特性の直線飽和を持つPD(Isaac Lab `DCMotor`)。

    tau_max = clip(tau_sat (1 - qd/v_max), 0, effort_limit)
    tau_min = clip(tau_sat (-1 - qd/v_max), -effort_limit, 0)
    スタールトルク(qd=0)は +-tau_sat(effort_limitで頭打ち)、qd=v_maxでtau_max=0(無負荷速度)。
    """

    def __init__(self, num_envs, num_joints, stiffness, damping, saturation_effort, velocity_limit, effort_limit=None):
        sat = np.broadcast_to(np.asarray(saturation_effort, np.float32), (num_joints,)).copy()
        super().__init__(num_envs, num_joints, stiffness, damping, sat if effort_limit is None else effort_limit)
        self.saturation_effort = sat
        self.velocity_limit = np.broadcast_to(np.asarray(velocity_limit, np.float32), (num_joints,)).copy()

    def _limits(self, qd):
        sat, vmax, e = (_like(a, qd) for a in (self.saturation_effort, self.velocity_limit, self.effort_limit))
        hi = _clip_t(sat * (1.0 - qd / vmax), 0.0, e)
        lo = _clip_t(sat * (-1.0 - qd / vmax), -e, 0.0)
        return lo, hi


class DelayedPDActuator(IdealPDActuator):
    """目標(q_des, qd_des, tau_ff)を整数step遅らせてからIdealPDを適用する(Isaac Lab `DelayedPDActuator`)。

    遅延はenvごとに[min_delay, max_delay]から`reset`時にサンプルする(単位=compute呼び出し回数)。
    """

    def __init__(self, num_envs, num_joints, stiffness, damping, effort_limit=None, min_delay: int = 0, max_delay: int = 0, seed: int | None = None):
        super().__init__(num_envs, num_joints, stiffness, damping, effort_limit)
        self.min_delay, self.max_delay = min_delay, max_delay
        self._rng = np.random.default_rng(seed)
        self.delay = self._rng.integers(min_delay, max_delay + 1, size=num_envs)
        self._buf = None  # (max_delay+1, N, 3, J)のリング。_head が最新の書き込み位置
        self._head = 0
        self._count = np.zeros(num_envs, np.int64)  # 履歴が溜まるまで(先頭では)最古の値を使う

    def reset(self, env_ids=None) -> None:
        ids = np.arange(self.num_envs) if env_ids is None else np.asarray(env_ids)
        if ids.dtype == bool:
            ids = np.nonzero(ids)[0]
        self.delay[ids] = self._rng.integers(self.min_delay, self.max_delay + 1, size=len(ids))
        self._count[ids] = 0

    def compute(self, q_des, q, qd, qd_des=None, tau_ff=None):
        qd_des = q_des * 0.0 if qd_des is None else qd_des
        tau_ff = q_des * 0.0 if tau_ff is None else tau_ff
        cur = _stack([q_des, qd_des, tau_ff], 1)  # (N, 3, J)
        D = self.max_delay + 1
        if self._buf is None:
            self._buf = _stack([cur] * D)
        self._head = (self._head + 1) % D
        self._buf[self._head] = cur
        self._count += 1
        d = np.minimum(self.delay, self._count - 1)  # 履歴不足のenvは最古の有効値
        idx = (self._head - d) % D
        sel = self._buf[_ix(idx, cur), _ix(np.arange(self.num_envs), cur)]  # (N, 3, J)
        return super().compute(sel[:, 0], q, qd, sel[:, 1], sel[:, 2])


class ActuatorNetMLP(IdealPDActuator):
    """学習済みMLPで関節トルクを推定する(Isaac Lab `ActuatorNetMLP`)。

    入力は関節ごとに [pos_error履歴 * pos_scale, vel履歴 * vel_scale](各len(input_idx)個、input_idx[i]=iステップ前)、
    出力 = net(入力) * torque_scale をeffort_limitでクリップ。`net`は(N*J, 2*len(input_idx)) -> (N*J, 1)の呼び出し可能オブジェクト
    (torch.nn.Module / torch.jit.load、またはnumpyのMLP)。全関節で重みを共有する。
    """

    def __init__(self, num_envs, num_joints, net, input_idx=(0, 1, 2), pos_scale=1.0, vel_scale=1.0, torque_scale=1.0, effort_limit=None):
        super().__init__(num_envs, num_joints, 0.0, 0.0, effort_limit)
        self.net, self.input_idx = net, tuple(input_idx)
        self.pos_scale, self.vel_scale, self.torque_scale = pos_scale, vel_scale, torque_scale
        self._hist = max(self.input_idx) + 1
        self._pos_hist = self._vel_hist = None  # (hist, N, J)、[0]が最新

    def reset(self, env_ids=None) -> None:
        if self._pos_hist is None:
            return
        ids = slice(None) if env_ids is None else env_ids
        self._pos_hist[:, ids] = 0.0
        self._vel_hist[:, ids] = 0.0

    def compute(self, q_des, q, qd, qd_des=None, tau_ff=None):
        err = q_des - q
        if self._pos_hist is None:
            self._pos_hist = _stack([err * 0.0] * self._hist)
            self._vel_hist = _stack([err * 0.0] * self._hist)
        # 履歴をずらして最新を先頭へ(コピーを挟み、numpy/torchでエイリアスしないようにする)
        self._pos_hist[1:] = self._pos_hist[:-1].clone() if _is_torch(err) else self._pos_hist[:-1].copy()
        self._vel_hist[1:] = self._vel_hist[:-1].clone() if _is_torch(err) else self._vel_hist[:-1].copy()
        self._pos_hist[0], self._vel_hist[0] = err, qd
        ix = list(self.input_idx)
        x = _cat([self._pos_hist[ix] * self.pos_scale, self._vel_hist[ix] * self.vel_scale])  # (2K, N, J)
        N, J = err.shape
        x = x.reshape(2 * len(ix), N * J).T  # (N*J, 2K)
        tau = self.net(x).reshape(N, J) * self.torque_scale
        if tau_ff is not None:
            tau = tau + tau_ff
        if self.effort_limit is None:
            return tau
        e = _like(self.effort_limit, tau)
        return _clip_t(tau, -e, e)


class NumpyMLP:
    """重み配列だけで動く小さなMLP(テスト/torch無し環境用)。layers=[(W(out,in), b(out))...]。活性化は隠れ層のみ。"""

    ACTS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0), "softsign": lambda x: x / (1.0 + np.abs(x)), "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))}

    def __init__(self, layers, activation: str = "tanh"):
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]
        self.act = self.ACTS[activation]

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x


def _like(a, ref):
    """numpyの(J,)定数をrefと同じ型/デバイス/dtypeへ。"""
    return torch.as_tensor(a, dtype=ref.dtype, device=ref.device) if _is_torch(ref) else a.astype(ref.dtype, copy=False)


def _clip_t(x, lo, hi):
    return _clip(x, lo, hi)


def _ix(a, ref):
    return torch.as_tensor(a, device=ref.device) if _is_torch(ref) else a


def _stack(xs, axis=0):
    return torch.stack(xs, axis) if _is_torch(xs[0]) else np.stack(xs, axis)


def _cat(xs):
    return torch.cat(xs) if _is_torch(xs[0]) else np.concatenate(xs)
