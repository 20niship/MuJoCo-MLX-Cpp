"""H1平地速度追従のPPO学習(rsl_rl)。設定はIsaac Lab v2.3.2のH1FlatPPORunnerCfg(config/h1/agents/rsl_rl_ppo_cfg.py)。"""

import argparse
import os
import sys

from rsl_rl.runners import OnPolicyRunner

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))]  # このディレクトリ、examples/(common.py)、scripts/
from common import make_train_cfg  # noqa: E402


def make_h1_train_cfg(seed: int, max_iterations: int, experiment_name: str = "h1_flat") -> dict:
    """共通のPPO設定から、H1FlatPPORunnerCfgとの差(ネットワーク[128,128,128])だけ変える。entropy_coef 0.01、lr 1e-3、24 steps/envは共通と同じ。"""
    cfg = make_train_cfg(seed, max_iterations, experiment_name)
    cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [128, 128, 128]
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--logdir", type=str, default="runs/h1_flat")
    parser.add_argument("--cpu", action="store_true", help="use CPU physics instead of GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="PPO更新のデバイス(cuda可)")
    parser.add_argument("--self-collision", action="store_true", help="自己衝突を入れる(Isaac LabのH1_CFGは無効。既定は無効)")
    parser.add_argument("--max-condim", type=int, default=0, help="簡略化オプション: ロボットのgeomのcondim上限")
    parser.add_argument("--solver-iters", type=int, default=16)
    parser.add_argument("--resume", type=str, default=None, help="チェックポイントから学習を続ける")
    parser.add_argument("--no-obs-noise", action="store_true", help="観測ノイズ(Isaac LabのUnoise)を切る")
    args = parser.parse_args()

    from mjmlx_h1_env import MjmlxH1Env

    env = MjmlxH1Env(
        args.envs,
        use_gpu=not args.cpu,
        seed=args.seed,
        device=args.device,
        self_collision=args.self_collision,
        max_condim=args.max_condim,
        obs_noise=not args.no_obs_noise,
        solver_iterations=args.solver_iters,
    )
    train_cfg = make_h1_train_cfg(args.seed, args.max_iterations)
    train_cfg["device"] = args.device
    runner = OnPolicyRunner(env, train_cfg, log_dir=args.logdir, device=train_cfg["device"])
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=train_cfg["init_at_random_ep_len"])


if __name__ == "__main__":
    main()
