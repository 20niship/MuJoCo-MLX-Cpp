"""Go2用の階段状ボックス地形(IsaacLab pyramid_stairsの1D簡易版)を生成する。"""

from __future__ import annotations

import numpy as np

CORRIDOR_WIDTH = 3.0  # 通路の全幅[m]
STEP_HEIGHT_RANGE = (0.03, 0.05)  # 段差の高さ[m]
STEP_DEPTH_RANGE = (0.20, 0.50)  # 段の奥行き(進行方向の幅)[m]
NUM_STEPS_UP = 10  # 片側の段数(上り。下りは折り返しで同数)
FLAT_MARGIN = 1.5  # 地形の両端に付ける平坦部の奥行き[m]


class StairsTerrain:
    """階段の box 形状リストと、x座標から段の天面高さを引く関数を持つ。"""

    def __init__(
        self, seed: int | None = None, flat: bool = False, step_height_range: tuple[float, float] = STEP_HEIGHT_RANGE, y_offset: float = 0.0, num_steps: int = NUM_STEPS_UP, up_only: bool = False
    ):
        rng = np.random.default_rng(seed)
        self.y_offset = y_offset  # 通路の中心y(カリキュラム地形で通路を並べるときに使う。既定0)

        depths = rng.uniform(*STEP_DEPTH_RANGE, size=num_steps)
        heights = np.cumsum(rng.uniform(*step_height_range, size=num_steps))
        if flat:  # 再生/評価用: 段差なしの平地
            heights = np.zeros(num_steps)

        # edges[i]..edges[i+1] が区間iの境界、tops[i] がその区間の天面高さ(平坦->上り->頂上平坦->下り->平坦)
        edges = [0.0]
        tops = []
        edges.append(edges[-1] + FLAT_MARGIN)
        tops.append(0.0)
        for d, h in zip(depths, heights):
            edges.append(edges[-1] + d)
            tops.append(h)
        top_height = heights[-1]
        edges.append(edges[-1] + FLAT_MARGIN)
        tops.append(top_height)
        if not up_only:  # up_only: 上りと頂上の平坦部だけ(カリキュラムの通路。箱の数を減らす)
            for d, h in zip(reversed(depths), reversed(heights[:-1].tolist() + [0.0])):
                edges.append(edges[-1] + d)
                tops.append(h)
            edges.append(edges[-1] + FLAT_MARGIN)
            tops.append(0.0)

        self.edges = np.array(edges)
        self.tops = np.array(tops)
        self.total_length = self.edges[-1]

    def height_at(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, self.total_length)
        idx = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.tops) - 1)
        return self.tops[idx]

    def max_height_within(self, x: np.ndarray, radius: float) -> np.ndarray:
        """x±radius に重なる区間の天面高さの最大値。胴体の足元が全て地面より上になる高さの下限に使う。"""
        lo = np.clip(x - radius, 0.0, self.total_length)[:, None]
        hi = np.clip(x + radius, 0.0, self.total_length)[:, None]
        overlap = (self.edges[None, :-1] <= hi) & (self.edges[None, 1:] >= lo)
        return np.where(overlap, self.tops[None, :], 0.0).max(axis=1)

    def sample_spawn_xy(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        margin = 0.3
        edge_margin = 0.08  # 段差の継ぎ目ちょうどに立たせると足がすり抜けることがある(実測で確認)ので避ける
        x = np.empty(n)
        need = np.ones(n, dtype=bool)
        while need.any():
            cand = rng.uniform(margin, self.total_length - margin, size=need.sum())
            near_edge = np.min(np.abs(cand[:, None] - self.edges[None, :]), axis=1) < edge_margin
            idx = np.nonzero(need)[0]
            x[idx[~near_edge]] = cand[~near_edge]
            need[idx[~near_edge]] = False
        y = rng.uniform(-CORRIDOR_WIDTH / 2 + margin, CORRIDOR_WIDTH / 2 - margin, size=n)
        return x, y

    def to_mjcf_bodies(self) -> str:
        """区間ごとのboxをworldbody直下のgeomとして書き出す(高さ0の区間は素通りできる薄い床にする)。天面高さが同じ隣り合う区間は1つのboxにまとめる(衝突ペア数がboxの数に比例するため。平地は1個になる)。"""
        parts = []
        spans: list[list[float]] = []
        for i in range(len(self.tops)):
            top = max(float(self.tops[i]), 0.005)
            if spans and spans[-1][2] == top:
                spans[-1][1] = float(self.edges[i + 1])
            else:
                spans.append([float(self.edges[i]), float(self.edges[i + 1]), top])
        for x0, x1, top in spans:
            cx = (x0 + x1) / 2.0
            hx = (x1 - x0) / 2.0
            parts.append(f'<geom type="box" pos="{cx:.4f} {self.y_offset:.4f} {top / 2:.4f}" size="{hx:.4f} {CORRIDOR_WIDTH / 2:.4f} {top / 2:.4f}" friction="0.8 0.02 0.01" rgba="0.5 0.5 0.55 1"/>')
        return "\n    ".join(parts)


CURRICULUM_NUM_STEPS = 6  # 通路あたりの段数(上りのみ)。箱が増えると衝突が急に遅くなる(64 envsで22箱8ms、60箱240ms/step)ので、通路4本x(6段+床+頂上)=32箱にする
LANE_PITCH = CORRIDOR_WIDTH + 0.4  # 隣り合う通路の中心間隔[m](間の0.4mは地形なし。出ると通路外で終了する)


class StairsCurriculumTerrain:
    """難度レベルごとに段差の高さが違う階段通路をy方向に並べた地形(Isaac Labの`terrain_levels_vel`カリキュラム用)。

    通路kの中心はy = k * LANE_PITCH、段差の高さは(height_lo + k*height_step, +height_span)の一様分布。段の奥行きは全通路で共通
    (同じseedから引くため)なので、通路の長さ・境界は同じでxだけで高さを引ける。
    """

    def __init__(self, seed: int | None = None, num_levels: int = 4, height_lo: float = 0.02, height_step: float = 0.035, height_span: float = 0.02, num_steps: int = CURRICULUM_NUM_STEPS):
        self.num_levels = num_levels
        seed = int(np.random.default_rng(seed).integers(2**31))  # 全通路で同じ奥行きにする
        self.lanes = [
            StairsTerrain(seed, step_height_range=(height_lo + k * height_step, height_lo + k * height_step + height_span), y_offset=k * LANE_PITCH, num_steps=num_steps, up_only=True)
            for k in range(num_levels)
        ]
        self.total_length = self.lanes[0].total_length
        self.edges = self.lanes[0].edges

    def lane_y(self, levels: np.ndarray) -> np.ndarray:
        return np.asarray(levels) * LANE_PITCH

    def max_height_within(self, x: np.ndarray, radius: float, levels: np.ndarray) -> np.ndarray:
        out = np.zeros(len(x))
        for k in np.unique(levels):
            m = levels == k
            out[m] = self.lanes[k].max_height_within(x[m], radius)
        return out

    def sample_spawn_xy(self, rng: np.random.Generator, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """通路の入口の平坦部(x in [0.3, FLAT_MARGIN-0.3])に置く。歩いた距離をスポーン位置からの距離で測るため。"""
        n = len(levels)
        x = rng.uniform(0.3, FLAT_MARGIN - 0.3, size=n)
        y = self.lane_y(levels) + rng.uniform(-CORRIDOR_WIDTH / 2 + 0.3, CORRIDOR_WIDTH / 2 - 0.3, size=n)
        return x, y

    def to_mjcf_bodies(self) -> str:
        return "\n    ".join(lane.to_mjcf_bodies() for lane in self.lanes)
