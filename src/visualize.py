"""Visualization utilities for floor plan detections."""

from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def class_color_map() -> dict[str, str]:
    """Return a consistent color for each detection class."""
    return {
        "wall": "#e74c3c",      # red
        "door": "#3498db",      # blue
        "window": "#2ecc71",    # green
        "room": "#f39c12",      # orange
        "stair": "#9b59b6",     # purple
    }


def draw_detections(
    image: Image.Image | np.ndarray,
    boxes: list[list[float]],
    labels: list[str],
    scores: Optional[list[float]] = None,
    figsize: tuple[int, int] = (12, 10),
    linewidth: float = 2.0,
) -> plt.Figure:
    """Draw detection boxes on a floor plan image.

    Args:
        image: PIL Image or numpy array.
        boxes: List of [x_min, y_min, x_max, y_max] in pixel coords.
        labels: Class name for each box.
        scores: Optional confidence scores.
        figsize: Figure size.
        linewidth: Box border width.

    Returns:
        matplotlib Figure with detections drawn.
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    colors = class_color_map()
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(image)

    for i, (box, label) in enumerate(zip(boxes, labels)):
        x_min, y_min, x_max, y_max = box
        w = x_max - x_min
        h = y_max - y_min
        color = colors.get(label, "#95a5a6")

        rect = patches.Rectangle(
            (x_min, y_min), w, h,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        text = label
        if scores is not None:
            text = f"{label} {scores[i]:.2f}"

        ax.text(
            x_min, y_min - 4,
            text,
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.8),
        )

    ax.set_axis_off()
    plt.tight_layout()
    return fig


def plot_comparison(
    image: Image.Image | np.ndarray,
    gt_boxes: list[list[float]],
    gt_labels: list[str],
    pred_boxes: list[list[float]],
    pred_labels: list[str],
    pred_scores: Optional[list[float]] = None,
    figsize: tuple[int, int] = (20, 10),
) -> plt.Figure:
    """Side-by-side comparison of ground truth vs predictions.

    Args:
        image: The floor plan image.
        gt_boxes: Ground truth boxes [x_min, y_min, x_max, y_max].
        gt_labels: Ground truth class labels.
        pred_boxes: Predicted boxes.
        pred_labels: Predicted class labels.
        pred_scores: Optional prediction confidence scores.
        figsize: Figure size.

    Returns:
        matplotlib Figure with two panels.
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    colors = class_color_map()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Ground truth
    ax1.imshow(image)
    ax1.set_title("Ground Truth", fontsize=14, fontweight="bold")
    for box, label in zip(gt_boxes, gt_labels):
        x_min, y_min, x_max, y_max = box
        color = colors.get(label, "#95a5a6")
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax1.add_patch(rect)
    ax1.set_axis_off()

    # Predictions
    ax2.imshow(image)
    ax2.set_title("Predictions", fontsize=14, fontweight="bold")
    for i, (box, label) in enumerate(zip(pred_boxes, pred_labels)):
        x_min, y_min, x_max, y_max = box
        color = colors.get(label, "#95a5a6")
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax2.add_patch(rect)

        text = label
        if pred_scores is not None:
            text = f"{label} {pred_scores[i]:.2f}"
        ax2.text(
            x_min, y_min - 4, text,
            color="white", fontsize=7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.8),
        )
    ax2.set_axis_off()

    plt.tight_layout()
    return fig
