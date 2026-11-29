"""
Nikolozi Gagua - C00303433

Plot helpers: one consistent style, a half pitch with goal-rate zones, a calibration chart and a score grid.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Rectangle
from sklearn.calibration import calibration_curve

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# colour-blind checked order, always handed out in this order
SERIES_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SERIES_MARKERS = ["o", "s", "^", "D"]

# single-hue ramp for "more = darker" maps
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)

# 4x4 yard zones covering the attacking half (x runs towards goal, y across the pitch)
ZONE_X_EDGES = np.arange(60, 121, 4)
ZONE_Y_EDGES = np.arange(0, 81, 4)


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    })


def draw_half_pitch(ax: plt.Axes | None = None) -> plt.Axes:
    """Attacking half of a StatsBomb pitch, turned on its side so the goal is at the top.

    Because of the rotation, plot points as ax.scatter(y, x).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    line = {"edgecolor": MUTED, "linewidth": 1.2, "fill": False, "zorder": 3}
    ax.add_patch(Rectangle((0, 60), 80, 60, **line))
    ax.add_patch(Rectangle((18, 102), 44, 18, **line))  # penalty box
    ax.add_patch(Rectangle((30, 114), 20, 6, **line))  # six-yard box
    ax.add_patch(Rectangle((36, 120), 8, 1.5, **line))  # goal
    ax.add_patch(Arc((40, 108), 20, 20, theta1=216.87, theta2=323.13, edgecolor=MUTED, linewidth=1.2, zorder=3))
    ax.add_patch(Arc((40, 60), 20, 20, theta1=0, theta2=180, edgecolor=MUTED, linewidth=1.2, zorder=3))
    ax.scatter([40], [108], color=MUTED, s=6, zorder=3)

    ax.set_xlim(-1, 81)
    ax.set_ylim(59, 123)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def zone_goal_rate(x, y, scored, min_shots: int = 15) -> np.ndarray:
    """Share of shots scored in each zone. Zones with fewer than `min_shots` shots are left empty (NaN)."""
    bins = [ZONE_X_EDGES, ZONE_Y_EDGES]
    shot_counts, _, _ = np.histogram2d(x, y, bins=bins)
    goal_counts, _, _ = np.histogram2d(x, y, bins=bins, weights=scored)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(shot_counts >= min_shots, goal_counts / shot_counts, np.nan)


def zone_centres() -> tuple[np.ndarray, np.ndarray]:
    """Pitch coordinates of the middle of every zone, shaped like zone_goal_rate's output."""
    x_mid = (ZONE_X_EDGES[:-1] + ZONE_X_EDGES[1:]) / 2
    y_mid = (ZONE_Y_EDGES[:-1] + ZONE_Y_EDGES[1:]) / 2
    return np.meshgrid(x_mid, y_mid, indexing="ij")


def draw_zone_map(ax: plt.Axes, rates: np.ndarray, title: str, vmax: float = 0.5):
    """Half pitch with each zone shaded by its goal rate. Returns the mesh so a colour bar can be added."""
    draw_half_pitch(ax)
    mesh = ax.pcolormesh(ZONE_Y_EDGES, ZONE_X_EDGES, rates, cmap=SEQUENTIAL, vmin=0, vmax=vmax, zorder=1)
    ax.set_title(title)
    return mesh


def plot_calibration(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    ax: plt.Axes | None = None,
    n_bins: int = 10,
) -> plt.Axes:
    """Reliability curve - if a model says 0.2, roughly 20% of those shots should go in."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6))

    upper = 0
    for i, (name, probabilities) in enumerate(predictions.items()):
        observed, predicted = calibration_curve(y_true, probabilities, n_bins=n_bins, strategy="quantile")
        ax.plot(
            predicted,
            observed,
            color=SERIES_COLOURS[i],
            marker=SERIES_MARKERS[i],
            markersize=7,
            markeredgecolor=SURFACE,
            label=name,
        )
        upper = max(upper, predicted.max(), observed.max())

    upper = min(1.0, upper * 1.05)
    ax.plot([0, upper], [0, upper], linestyle="--", color=MUTED, linewidth=1, label="Perfect calibration")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Average predicted xG in bin")
    ax.set_ylabel("Actual share of shots scored")
    ax.legend(loc="upper left")
    return ax


def plot_score_grid(
    scores: np.ndarray,
    home_team: str,
    away_team: str,
    ax: plt.Axes | None = None,
    max_shown: int = 5,
) -> plt.Axes:
    """Chance of every score line in one match, with home goals down the side and away goals along the top."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.2))

    shown = scores[: max_shown + 1, : max_shown + 1]
    ax.imshow(shown, cmap=SEQUENTIAL, vmin=0)
    for home_goals in range(max_shown + 1):
        for away_goals in range(max_shown + 1):
            chance = shown[home_goals, away_goals]
            # anything under half a percent would just print as 0%
            if chance >= 0.005:
                colour = SURFACE if chance > 0.6 * shown.max() else TEXT
                ax.text(away_goals, home_goals, f"{chance:.0%}", ha="center", va="center", color=colour)

    ax.set_xticks(range(max_shown + 1))
    ax.set_yticks(range(max_shown + 1))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(f"{away_team} goals")
    ax.set_ylabel(f"{home_team} goals")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax
