import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

LED_CMAP = LinearSegmentedColormap.from_list(
    "led", [(0, "black"), (1e-5, (0.1, 0, 0)), (0.1, (0.3, 0, 0)), (1, "red")]
)


def normalize(x, vmin=None, vmax=None):
    """Scale x to [0, 1], using its own range by default."""
    vmin = x.min() if vmin is None else vmin
    vmax = x.max() if vmax is None else vmax
    return ((x - vmin) / (vmax - vmin)).clamp(0, 1)


def quantize(x, levels):
    """Uniformly quantize x to the given number of levels over its range."""
    step = (x.max() - x.min()).clamp(min=1e-12) / (levels - 1)
    return torch.round((x - x.min()) / step) * step + x.min()


def plot_led_patterns(led_weights, led_list):
    """Render each row of led_weights as an LED illumination pattern."""
    patterns = np.atleast_2d(led_weights.detach().cpu().numpy())
    cols = min(6, len(patterns))
    rows = int(np.ceil(len(patterns) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, pattern in zip(axes.flat, patterns):
        ax.add_patch(plt.Circle((0, 0), 0.45, color="k"))
        ax.add_patch(plt.Circle((0, 0), 0.4, alpha=0.2, facecolor="w", zorder=3))
        ax.add_patch(plt.Circle((0, 0), 0.13, alpha=0.3, facecolor="w", zorder=4))
        ax.scatter(*led_list, c=pattern, cmap=LED_CMAP, vmin=0, vmax=1, zorder=4)
        ax.axis("equal")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, transparent=True)
    plt.close(fig)
    return Image.open(buf)
