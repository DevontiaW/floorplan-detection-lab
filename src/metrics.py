"""Evaluation metrics for object detection on floor plans."""

from collections import defaultdict

import numpy as np


def _iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute intersection-over-union between two boxes.

    Boxes are [x_min, y_min, x_max, y_max].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    if union == 0:
        return 0.0
    return inter / union


def compute_ap(
    predictions: list[dict],
    ground_truths: list[dict],
    iou_threshold: float = 0.5,
) -> float:
    """Compute Average Precision for a single class.

    Args:
        predictions: List of dicts with keys: bbox, score.
        ground_truths: List of dicts with key: bbox.
        iou_threshold: IoU threshold for a match.

    Returns:
        Average Precision (area under precision-recall curve).
    """
    if not ground_truths:
        return 0.0 if predictions else 1.0
    if not predictions:
        return 0.0

    # Sort predictions by score descending
    preds_sorted = sorted(predictions, key=lambda p: p["score"], reverse=True)
    n_gt = len(ground_truths)
    matched = [False] * n_gt

    tp = []
    fp = []

    for pred in preds_sorted:
        best_iou = 0.0
        best_idx = -1
        for i, gt in enumerate(ground_truths):
            iou = _iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_iou >= iou_threshold and not matched[best_idx]:
            tp.append(1)
            fp.append(0)
            matched[best_idx] = True
        else:
            tp.append(0)
            fp.append(1)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)

    # 11-point interpolation
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        prec_at_recall = precision[recall >= t]
        if len(prec_at_recall) > 0:
            ap += np.max(prec_at_recall)
    ap /= 11.0

    return float(ap)


def compute_map(
    predictions: list[dict],
    ground_truths: list[dict],
    class_names: list[str],
    iou_threshold: float = 0.5,
) -> dict:
    """Compute mean Average Precision across all classes.

    Args:
        predictions: List of dicts with keys: bbox, score, class_name.
        ground_truths: List of dicts with keys: bbox, class_name.
        class_names: List of class names to evaluate.
        iou_threshold: IoU threshold.

    Returns:
        Dict with 'mAP' and per-class 'AP' values.
    """
    # Group by class
    pred_by_class = defaultdict(list)
    gt_by_class = defaultdict(list)

    for p in predictions:
        pred_by_class[p["class_name"]].append(p)
    for g in ground_truths:
        gt_by_class[g["class_name"]].append(g)

    aps = {}
    for cls in class_names:
        aps[cls] = compute_ap(
            pred_by_class.get(cls, []),
            gt_by_class.get(cls, []),
            iou_threshold,
        )

    valid_aps = [v for v in aps.values() if v is not None]
    mAP = float(np.mean(valid_aps)) if valid_aps else 0.0

    return {"mAP": mAP, "AP": aps}


def per_class_metrics(
    predictions: list[dict],
    ground_truths: list[dict],
    class_names: list[str],
    iou_threshold: float = 0.5,
) -> dict:
    """Compute precision, recall, and AP per class.

    Returns:
        Dict mapping class_name -> {precision, recall, AP, n_predictions, n_ground_truths}.
    """
    pred_by_class = defaultdict(list)
    gt_by_class = defaultdict(list)

    for p in predictions:
        pred_by_class[p["class_name"]].append(p)
    for g in ground_truths:
        gt_by_class[g["class_name"]].append(g)

    results = {}
    for cls in class_names:
        cls_preds = pred_by_class.get(cls, [])
        cls_gts = gt_by_class.get(cls, [])

        ap = compute_ap(cls_preds, cls_gts, iou_threshold)

        # Compute final precision and recall
        tp = 0
        matched = [False] * len(cls_gts)
        for pred in sorted(cls_preds, key=lambda p: p["score"], reverse=True):
            for i, gt in enumerate(cls_gts):
                if not matched[i] and _iou(pred["bbox"], gt["bbox"]) >= iou_threshold:
                    tp += 1
                    matched[i] = True
                    break

        precision = tp / len(cls_preds) if cls_preds else 0.0
        recall = tp / len(cls_gts) if cls_gts else 0.0

        results[cls] = {
            "precision": precision,
            "recall": recall,
            "AP": ap,
            "n_predictions": len(cls_preds),
            "n_ground_truths": len(cls_gts),
        }

    return results


def confusion_matrix(
    predictions: list[dict],
    ground_truths: list[dict],
    class_names: list[str],
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Build a confusion matrix for detections.

    Rows = ground truth classes, Columns = predicted classes.
    Last row = false positives (background predicted as class).
    Last column = false negatives (class missed entirely).

    Returns:
        numpy array of shape (n_classes + 1, n_classes + 1).
    """
    n = len(class_names)
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    matrix = np.zeros((n + 1, n + 1), dtype=int)

    # Match predictions to ground truths
    gt_matched = [False] * len(ground_truths)
    preds_sorted = sorted(predictions, key=lambda p: p.get("score", 0), reverse=True)

    for pred in preds_sorted:
        pred_idx = name_to_idx.get(pred["class_name"])
        if pred_idx is None:
            continue

        best_iou = 0.0
        best_gt_i = -1
        for i, gt in enumerate(ground_truths):
            if gt_matched[i]:
                continue
            iou = _iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_i = i

        if best_iou >= iou_threshold and best_gt_i >= 0:
            gt_idx = name_to_idx.get(ground_truths[best_gt_i]["class_name"])
            if gt_idx is not None:
                matrix[gt_idx, pred_idx] += 1
                gt_matched[best_gt_i] = True
        else:
            # False positive: background row
            matrix[n, pred_idx] += 1

    # False negatives: unmatched ground truths
    for i, gt in enumerate(ground_truths):
        if not gt_matched[i]:
            gt_idx = name_to_idx.get(gt["class_name"])
            if gt_idx is not None:
                matrix[gt_idx, n] += 1

    return matrix
