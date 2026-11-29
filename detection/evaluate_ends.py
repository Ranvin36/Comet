
import math
import statistics
from pathlib import Path

import torch
import yaml

from detect_video import detect_video, write_csv
from datasets.tabletennis import load_csv
from ends import add_ends, streak_ends
from filters import remove_static
from model import REPO_ROOT, load_blurball

TEST_MATCHES = ("22", "23", "24", "25")
ERROR_FIELDS = ["frame", "start_error_px", "finish_error_px", "order_correct"]


def median_or_nan(values):
    return statistics.median(values) if values else float("nan")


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


def compare_ends(detections, true_labels):
    if len(detections) != len(true_labels):
        raise ValueError(
            f"{len(detections)} predicted frames vs {len(true_labels)} labelled frames"
        )

    labels_by_frame = {label["frame"]: label for label in true_labels}
    comparisons = []

    for pred in detections:
        row = {
            "frame": pred["frame"],
            "start_error_px": None,
            "finish_error_px": None,
            "order_correct": None,
        }
        true_label = labels_by_frame.get(pred["frame"])
        if true_label is None or not true_label["detected"] or not pred["detected"]:
            comparisons.append(row)
            continue

        our_start = (pred["start_x"], pred["start_y"])
        our_finish = (pred["finish_x"], pred["finish_y"])
        true_start = (true_label["start_x"], true_label["start_y"])
        true_finish = (true_label["finish_x"], true_label["finish_y"])

        if pred["order_known"] and true_label["half_length"] > 4:
            row["order_correct"] = (
                math.dist(our_start, true_start)
                < math.dist(our_start, true_finish)
            )

        if pred["order_known"]:
            row["start_error_px"] = math.dist(our_start, true_start)
            row["finish_error_px"] = math.dist(our_finish, true_finish)
        else:
            direct_errors = (
                math.dist(our_start, true_start),
                math.dist(our_finish, true_finish),
            )
            swapped_errors = (
                math.dist(our_start, true_finish),
                math.dist(our_finish, true_start),
            )
            if sum(direct_errors) <= sum(swapped_errors):
                row["start_error_px"], row["finish_error_px"] = direct_errors
            else:
                row["start_error_px"], row["finish_error_px"] = swapped_errors

        comparisons.append(row)

    return comparisons


if __name__ == "__main__":
    with (REPO_ROOT / "configs" / "paths.yaml").open(encoding="utf-8") as config_file:
        paths = yaml.safe_load(config_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blurball = load_blurball(paths["blurball_weights"], device)
    output_dir = REPO_ROOT / "outputs" / "test_predictions"
    test_directory = Path(paths["test_directory"])
    skipped = []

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