"""TuSimple lane benchmark (Accuracy / FP / FN).

Re-implementation of the official LaneEval
(https://github.com/TuSimple/tusimple-benchmark/blob/master/evaluate/lane.py),
with the GT-lane angle fitted by np.polyfit instead of sklearn (same least squares).
"""
import json

import numpy as np

PIXEL_THRESH = 20
PT_THRESH = 0.85


def _angle(xs, ys):
    valid = xs >= 0
    xs, ys = xs[valid], ys[valid]
    if len(xs) > 1:
        return np.arctan(np.polyfit(ys, xs, 1)[0])
    return 0.0


def _line_accuracy(pred, gt, thresh):
    return np.sum(np.abs(pred - gt) < thresh) / len(gt)


def bench(pred, gt, y_samples):
    """Score one image. Returns (accuracy, fp_rate, fn_rate, matched)."""
    if any(len(p) != len(y_samples) for p in pred):
        raise ValueError("Every predicted lane must have one x per h_sample.")
    if len(gt) + 2 < len(pred):
        return 0.0, 0.0, 1.0, 0
    ys = np.array(y_samples, dtype=float)
    pred = [np.array(p, dtype=float) for p in pred]
    gt = [np.array(g, dtype=float) for g in gt]
    threshs = [PIXEL_THRESH / np.cos(_angle(g, ys)) for g in gt]
    line_accs, fn, matched = [], 0.0, 0
    for g, thresh in zip(gt, threshs):
        accs = [_line_accuracy(p, g, thresh) for p in pred]
        max_acc = max(accs) if accs else 0.0
        if max_acc < PT_THRESH:
            fn += 1
        else:
            matched += 1
        line_accs.append(max_acc)
    fp = len(pred) - matched
    if len(gt) > 4 and fn > 0:
        fn -= 1
    s = sum(line_accs)
    if len(gt) > 4:
        s -= min(line_accs)
    return (
        s / max(min(4.0, len(gt)), 1.0),
        fp / len(pred) if pred else 0.0,
        fn / max(min(len(gt), 4.0), 1.0),
        matched,
    )


def eval_predictions(pred_list, gt_file, logger=None):
    """
    Args:
        pred_list (List[dict]): {"raw_file", "lanes"} per image, lanes sampled at the GT h_samples
            with -2 where a lane is absent.
        gt_file (str): TuSimple label json (one json object per line).
    Returns:
        dict: Accuracy, FP, FN (official benchmark, in [0, 1]) and F1.
            F1 = 2(1-FP)(1-FN) / ((1-FP)+(1-FN)), the form used for the F1 column in
            TuSimple tables (e.g. CondLane / CANet numbers in the paper's Table 2 follow it).
    """
    gts = {g["raw_file"]: g for g in (json.loads(line) for line in open(gt_file))}
    preds = {p["raw_file"]: p for p in pred_list}
    if set(preds) != set(gts):
        missing = len(set(gts) - set(preds))
        raise ValueError(f"Predictions do not cover the GT set ({missing} images missing).")
    accuracy = fp = fn = 0.0
    n_pred = n_gt = n_matched = 0
    for raw_file, gt in gts.items():
        gt_lanes = gt["lanes"]
        pred_lanes = preds[raw_file]["lanes"]
        a, p, n, m = bench(pred_lanes, gt_lanes, gt["h_samples"])
        accuracy, fp, fn = accuracy + a, fp + p, fn + n
        n_pred, n_gt, n_matched = n_pred + len(pred_lanes), n_gt + len(gt_lanes), n_matched + m
    num = len(gts)
    accuracy, fp, fn = accuracy / num, fp / num, fn / num
    precision, recall = 1 - fp, 1 - fn
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    results = dict(Accuracy=accuracy, FP=fp, FN=fn, F1=f1)
    if logger is not None:
        logger.info(
            f"TuSimple: Accuracy {accuracy * 100:.2f}, F1 {f1 * 100:.2f}, "
            f"FP {fp * 100:.2f}, FN {fn * 100:.2f} "
            f"(images {num}, pred lanes {n_pred}, gt lanes {n_gt}, matched {n_matched})"
        )
    return results
