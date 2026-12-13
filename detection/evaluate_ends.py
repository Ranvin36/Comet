
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from detect_video import detect_video, write_csv
from datasets.tabletennis import load_csv
from ends import add_ends, streak_ends
from filters import remove_static
from model import REPO_ROOT, load_blurball

TEST_MATCHES = ("22", "23", "24", "25")
ERROR_FIELDS = [
    "frame",
    "pred_half_length",
    "start_error_px",
    "finish_error_px",
    "start_along_px",
    "start_across_px",
    "finish_along_px",
    "finish_across_px",
    "order_correct",
    "label_conflict",
    "status",
]
STATUSES = ("hit", "wrong_blob", "miss", "false_detection", "empty")
TRUST_FIELDS = [
    "end",
    "length_bin",
    "n",
    "along_bias_px",
    "sigma_along_px",
    "sigma_across_px",
    "wrong_order_excluded",
    "wrong_blob_excluded",
]
# Upper edge of each predicted half-length bin, in px.
LENGTH_BINS = (("<=4", 4), ("4-10", 10), (">10", math.inf))
GROSS_ERROR_PX = 20
BOOL_FIELDS = {"detected", "order_known"}


def median_or_nan(values):
    return statistics.median(values) if values else float("nan")


def describe(values):
    """n, median, mean, p90 and max of a list of pixel errors."""
    if not values:
        return "n=0"
    v = np.asarray(values)
    return (
        f"n={len(v):>6} | median {np.median(v):5.2f} | mean {v.mean():5.2f} | "
        f"p90 {np.percentile(v, 90):5.2f} | max {v.max():6.2f} px"
    )


def summarise(errors):
    """Print the overall trust table for error rows pooled across all videos."""
    start_errors = [e["start_error_px"] for e in errors if e["start_error_px"] is not None]
    finish_errors = [e["finish_error_px"] for e in errors if e["finish_error_px"] is not None]
    order_judged = [e["order_correct"] for e in errors if e["order_correct"] is not None]
    videos = {(e["match"], e["rally"]) for e in errors}

    print(f"\n=== Trust table: {len(videos)} videos, {len(errors)} frames ===")
    print(f"start  | {describe(start_errors)}")
    print(f"finish | {describe(finish_errors)}")
    if order_judged:
        correct = sum(order_judged)
        print(f"order  | {correct}/{len(order_judged)} correct ({100 * correct / len(order_judged):.1f}%) raw")
        consistent = [
            e["order_correct"] for e in errors
            if e["order_correct"] is not None and e["label_conflict"] is False
        ]
        if consistent:
            print(
                f"order  | {sum(consistent)}/{len(consistent)} correct "
                f"({100 * sum(consistent) / len(consistent):.1f}%) on labels that agree with their own motion"
            )
    else:
        print("order  | none judged")

    counts = {status: sum(e["status"] == status for e in errors) for status in STATUSES}
    visible = counts["hit"] + counts["wrong_blob"] + counts["miss"]
    not_visible = counts["false_detection"] + counts["empty"]
    both_detected = counts["hit"] + counts["wrong_blob"]
    print("frames | " + " | ".join(f"{status} {counts[status]}" for status in STATUSES))
    if visible:
        print(f"miss rate            | {counts['miss']}/{visible} visible frames ({100 * counts['miss'] / visible:.1f}%)")
    if not_visible:
        print(f"false detection rate | {counts['false_detection']}/{not_visible} empty frames ({100 * counts['false_detection'] / not_visible:.1f}%)")
    if both_detected:
        print(f"wrong blob rate      | {counts['wrong_blob']}/{both_detected} detected frames ({100 * counts['wrong_blob'] / both_detected:.1f}%)")


def _parse_float(text):
    return float(text) if text != "" else None


def _parse_bool(text):
    # bool("False") is True, so compare the text instead.
    return {"True": True, "False": False}.get(text)


def load_rows(csv_path):
    """Read a saved predictions or labels CSV back into typed rows."""
    rows = []
    with Path(csv_path).open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            typed = {}
            for field, text in row.items():
                if field == "frame":
                    typed[field] = int(text)
                elif field in BOOL_FIELDS:
                    typed[field] = _parse_bool(text)
                else:
                    typed[field] = _parse_float(text)
            rows.append(typed)
    return rows


def recompute_saved_errors(output_dir):
    """Re-run compare_ends on the saved predictions and labels (no detector needed).

    Rewrites each <rally>_errors.csv with the current ERROR_FIELDS.
    """
    errors = []
    for labels_path in sorted(Path(output_dir).glob("*/*_labels.csv")):
        match = labels_path.parent.name
        rally = labels_path.stem.removesuffix("_labels")
        detections = load_rows(labels_path.with_name(f"{rally}.csv"))
        true_labels = load_rows(labels_path)
        rally_errors = compare_ends(detections, true_labels)
        write_csv(rally_errors, labels_path.with_name(f"{rally}_errors.csv"), fieldnames=ERROR_FIELDS)
        errors.extend({"match": match, "rally": rally, **e} for e in rally_errors)
    return errors


def length_bin(half_length):
    for name, upper in LENGTH_BINS:
        if half_length <= upper:
            return name


def robust_sigma(values):
    """1.4826 x median absolute deviation: equals the std for Gaussian noise, ignores outliers."""
    v = np.asarray(values)
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def trust_table(errors):
    """sigma along and across the streak, per end and predicted half-length bin.

    Failures, not noise, are left out of sigma and counted instead:
    frames with a known but wrong order, and gross errors (status "wrong_blob").
    """
    rows = []
    for end in ("start", "finish"):
        for name, _ in LENGTH_BINS:
            in_bin = [
                e for e in errors
                if e[f"{end}_along_px"] is not None and length_bin(e["pred_half_length"]) == name
            ]
            wrong_order = [e for e in in_bin if e["order_correct"] is False]
            wrong_blob = [e for e in in_bin if e["status"] == "wrong_blob"]
            usable = [
                e for e in in_bin
                if e["order_correct"] is not False and e["status"] != "wrong_blob"
            ]
            along = [e[f"{end}_along_px"] for e in usable]
            across = [e[f"{end}_across_px"] for e in usable]
            rows.append({
                "end": end,
                "length_bin": name,
                "n": len(usable),
                "along_bias_px": float(np.median(along)) if along else None,
                "sigma_along_px": robust_sigma(along) if along else None,
                "sigma_across_px": robust_sigma(across) if across else None,
                "wrong_order_excluded": len(wrong_order),
                "wrong_blob_excluded": len(wrong_blob),
            })
    return rows


def print_trust_table(rows):
    print("\n=== Trust table (predicted half-length bins, robust sigma) ===")
    print(f"{'end':<7}{'bin':<6}{'n':>7}{'bias along':>12}{'σ along':>10}{'σ across':>10}{'wrong order':>13}{'wrong blob':>12}")
    for r in rows:
        if r["n"] == 0:
            print(f"{r['end']:<7}{r['length_bin']:<6}{0:>7}")
            continue
        print(
            f"{r['end']:<7}{r['length_bin']:<6}{r['n']:>7}"
            f"{r['along_bias_px']:>12.2f}{r['sigma_along_px']:>10.2f}{r['sigma_across_px']:>10.2f}"
            f"{r['wrong_order_excluded']:>13}{r['wrong_blob_excluded']:>12}"
        )


def load_dataset(test_directory):
    test_directory = Path(test_directory)
    for match in TEST_MATCHES:
        match_video_dir = test_directory / match / "rallies_videos"
        for video_path in sorted(match_video_dir.glob("*.mp4")):
            yield match, video_path.stem, video_path


def compute_ends_true_values(labels):
    """Build prediction-shaped rows; label `detected` means visible and `angle` is theta."""
    true_labels = []
    for frame, label in labels.items():
        center = label["center"]
        if center.is_visible:
            start, finish = streak_ends(
                center.x, center.y, center.l, center.theta
            )
            true_labels.append({
                "frame": frame,
                "detected": True,
                "cx": center.x,
                "cy": center.y,
                "half_length": center.l,
                "angle": center.theta,
                "confidence": None,
                "start_x": float(start[0]),
                "start_y": float(start[1]),
                "finish_x": float(finish[0]),
                "finish_y": float(finish[1]),
                "order_known": True,
            })
        else:
            true_labels.append({
                "frame": frame,
                "detected": False,
                "cx": None,
                "cy": None,
                "half_length": None,
                "angle": None,
                "confidence": None,
                "start_x": None,
                "start_y": None,
                "finish_x": None,
                "finish_y": None,
                "order_known": False,
            })
    return true_labels


def split_error(our_end, true_end, direction):
    """Split (our_end - true_end) into along and across the unit streak direction."""
    dx = our_end[0] - true_end[0]
    dy = our_end[1] - true_end[1]
    ux, uy = direction
    return dx * ux + dy * uy, -dx * uy + dy * ux


def streak_direction(our_start, our_finish, angle_deg):
    """Unit vector from our start to our finish; falls back to the angle for a zero-length streak."""
    dx = our_finish[0] - our_start[0]
    dy = our_finish[1] - our_start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        angle = math.radians(angle_deg)
        return math.cos(angle), math.sin(angle)
    return dx / length, dy / length


def label_conflict(labels_by_frame, frame):
    """True if the label's theta points against the label's own centre motion.

    Motion runs from the previous to the next visible label (or to one neighbour if
    only one is visible). None if neither neighbour is visible.
    """
    label = labels_by_frame[frame]
    prev = labels_by_frame.get(frame - 1)
    nxt = labels_by_frame.get(frame + 1)
    prev = prev if prev is not None and prev["detected"] else None
    nxt = nxt if nxt is not None and nxt["detected"] else None
    if prev is None and nxt is None:
        return None
    before = prev if prev is not None else label
    after = nxt if nxt is not None else label
    motion_x = after["cx"] - before["cx"]
    motion_y = after["cy"] - before["cy"]
    axis_x = label["finish_x"] - label["start_x"]
    axis_y = label["finish_y"] - label["start_y"]
    return motion_x * axis_x + motion_y * axis_y < 0


def compare_ends(detections, true_labels):
    if len(detections) != len(true_labels):
        raise ValueError(
            f"{len(detections)} predicted frames vs {len(true_labels)} labelled frames"
        )

    labels_by_frame = {label["frame"]: label for label in true_labels}
    comparisons = []

    for pred in detections:
        row = {field: None for field in ERROR_FIELDS}
        row["frame"] = pred["frame"]
        true_label = labels_by_frame.get(pred["frame"])
        label_visible = true_label is not None and true_label["detected"]
        if not label_visible or not pred["detected"]:
            if label_visible:
                row["status"] = "miss"
            elif pred["detected"]:
                row["status"] = "false_detection"
            else:
                row["status"] = "empty"
            comparisons.append(row)
            continue

        row["label_conflict"] = label_conflict(labels_by_frame, pred["frame"])
        our_start = (pred["start_x"], pred["start_y"])
        our_finish = (pred["finish_x"], pred["finish_y"])
        true_start = (true_label["start_x"], true_label["start_y"])
        true_finish = (true_label["finish_x"], true_label["finish_y"])

        if pred["order_known"] and true_label["half_length"] > 4:
            row["order_correct"] = (
                math.dist(our_start, true_start)
                < math.dist(our_start, true_finish)
            )

        if not pred["order_known"]:
            # No neighbour to give the order: pair our ends with whichever true ends fit best.
            direct = math.dist(our_start, true_start) + math.dist(our_finish, true_finish)
            swapped = math.dist(our_finish, true_start) + math.dist(our_start, true_finish)
            if swapped < direct:
                our_start, our_finish = our_finish, our_start

        direction = streak_direction(our_start, our_finish, pred["angle"])
        row["pred_half_length"] = pred["half_length"]
        row["start_error_px"] = math.dist(our_start, true_start)
        row["finish_error_px"] = math.dist(our_finish, true_finish)
        row["start_along_px"], row["start_across_px"] = split_error(our_start, true_start, direction)
        row["finish_along_px"], row["finish_across_px"] = split_error(our_finish, true_finish, direction)
        # Both say "ball", but if the ends are far off whichever way round we pair
        # them, we picked the wrong blob. Trying the swap first stops a long streak
        # with start and finish swapped (right blob, wrong order) counting as one.
        worst_direct = max(row["start_error_px"], row["finish_error_px"])
        worst_swapped = max(
            math.dist(our_start, true_finish), math.dist(our_finish, true_start)
        )
        is_wrong_blob = min(worst_direct, worst_swapped) > GROSS_ERROR_PX
        row["status"] = "wrong_blob" if is_wrong_blob else "hit"

        comparisons.append(row)

    return comparisons


if __name__ == "__main__":
    with (REPO_ROOT / "configs" / "paths.yaml").open(encoding="utf-8") as config_file:
        paths = yaml.safe_load(config_file)

    output_dir = REPO_ROOT / "outputs" / "test_predictions"

    # Summarise saved results without running the detector again.
    if "--summary-only" in sys.argv:
        errors = recompute_saved_errors(output_dir)
        summarise(errors)
        table = trust_table(errors)
        print_trust_table(table)
        write_csv(table, REPO_ROOT / "outputs" / "trust_table.csv", fieldnames=TRUST_FIELDS)
        sys.exit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blurball = load_blurball(paths["blurball_weights"], device)
    test_directory = Path(paths["test_directory"])
    skipped = []
    all_errors = []

    for match, rally, video_path in load_dataset(test_directory):
        if match == "22" and rally == "001":
            continue

        detections = detect_video(video_path, device, blurball)
        detections = remove_static(detections, R=5, K=5, N=3)
        detected_count = sum(result["detected"] for result in detections)
        detections = add_ends(detections)
        labels = load_csv(test_directory / match / "csv" / f"{rally}.csv")
        true_labels = compute_ends_true_values(labels)

        rally_output_dir = output_dir / match
        rally_output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(detections, rally_output_dir / f"{rally}.csv")
        write_csv(true_labels, rally_output_dir / f"{rally}_labels.csv")

        try:
            errors = compare_ends(detections, true_labels)
        except ValueError as error:
            skipped.append((match, rally, str(error)))
            print(f"Match {match}, rally {rally}: SKIPPED ({error})")
            continue

        write_csv(errors, rally_output_dir / f"{rally}_errors.csv", fieldnames=ERROR_FIELDS)
        all_errors.extend({"match": match, "rally": rally, **e} for e in errors)

        start_errors = [e["start_error_px"] for e in errors if e["start_error_px"] is not None]
        finish_errors = [e["finish_error_px"] for e in errors if e["finish_error_px"] is not None]
        order_judged = [e["order_correct"] for e in errors if e["order_correct"] is not None]
        print(
            f"Match {match}, rally {rally}: "
            f"{detected_count}/{len(detections)} detected | "
            f"start median {median_or_nan(start_errors):.2f} px | "
            f"finish median {median_or_nan(finish_errors):.2f} px | "
            f"order {sum(order_judged)}/{len(order_judged)}"
        )

    print(f"\n{len(skipped)} video(s) skipped")
    for match, rally, reason in skipped:
        print(f"  {match}/{rally}: {reason}")

    summarise(all_errors)
    table = trust_table(all_errors)
    print_trust_table(table)
    write_csv(table, REPO_ROOT / "outputs" / "trust_table.csv", fieldnames=TRUST_FIELDS)