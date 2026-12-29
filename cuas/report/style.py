"""그림 스타일(논문·슬라이드 공통).

- 범주 색은 고정 순서(검증된 기본 팔레트)로, 같은 모델은 모든 그림에서 같은 색을 쓴다(색은 순위가 아니라 대상을 따른다).
- 선 2px, 마커 ≥8px + 바탕색 테두리, 격자·축은 가는 실선 회색, 글자는 잉크색(데이터 색으로 칠하지 않음).
- 이중 y축은 쓰지 않는다(다른 척도는 그림을 나눈다).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# 대상 → 색(전 그림 공통)
MODEL_COLOR = {"transformer": SLOTS[0], "gru": SLOTS[1], "meanpool": SLOTS[2], "vote": SLOTS[3], "frame": SLOTS[4]}
MODEL_LABEL = {"transformer": "Track Transformer", "gru": "GRU", "meanpool": "Mean-pool", "vote": "Frame vote",
               "frame": "Single frame"}
SENSOR_COLOR = {"IR": SLOTS[0], "V": SLOTS[1]}
FC_COLOR = {"kalman": SLOTS[0], "det": SLOTS[1], "cvae": SLOTS[2], "gan": SLOTS[3], "ddpm": SLOTS[4],
            "flow_1step": SLOTS[5], "flow_10step": SLOTS[6], "cv_last": SLOTS[7], "ca": MUTED}
FC_LABEL = {"cv_last": "CV (last step)", "ca": "Const. accel.", "kalman": "CV Kalman", "det": "Deterministic",
            "cvae": "CVAE", "gan": "GAN", "ddpm": "DDPM (DDIM 20)", "flow_1step": "Flow (1 step)",
            "flow_10step": "Flow (10 steps)"}


def setup():
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
        "legend.fontsize": 8, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 200,
    })


def line(ax, x, y, color, label=None, marker="o", **kw):
    """선 2px + 마커 8px(바탕색 2px 테두리)."""
    return ax.plot(x, y, color=color, label=label, marker=marker, markersize=5.5, markeredgecolor=SURFACE,
                   markeredgewidth=1.2, **kw)


def save(fig, path_stem):
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)
