from model import load_blurball, REPO_ROOT
from preprocess import preprocess
from postprocess import heatmap_to_detection
from filters import remove_static
from ends import add_ends
from collections import deque
import yaml
import torch
import cv2
import csv

def _video_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


def detect_frames(frames, device, blurball, threshold=0.7, step=1):
    window = deque(maxlen=3)
    candidates = {}
    frame_index = -1
    width = height = 0

    for frame in frames:
        frame_index += 1
        height, width = frame.shape[:2]
        window.append(frame)
        first = frame_index - 2

        if len(window) == 3 and first >= 0 and first % step == 0:
            x = preprocess(list(window)).to(device)

            with torch.no_grad():
                y = blurball(x)

            heatmaps = y[0].sigmoid()[0]

            for i in range(3):
                detection = heatmap_to_detection(
                    heatmaps[i].detach().cpu().numpy(),
                    threshold
                )
                if detection is not None:
                    candidates.setdefault(first + i, []).append(detection)

    results = []
    previous_center = None
    scale_x = width / 512
    scale_y = height / 288

    for frame_number in range(frame_index + 1):
        frame_candidates = candidates.get(frame_number, [])
        selected = None

        if previous_center is not None:
            nearby = []
            for candidate in frame_candidates:
                dx = candidate["cx"] - previous_center[0]
                dy = candidate["cy"] - previous_center[1]

                if ((dx * scale_x) ** 2 + (dy * scale_y) ** 2) <= 300 ** 2:
                    nearby.append(candidate)
            frame_candidates = nearby

        if frame_candidates:
            selected = max(frame_candidates, key=lambda candidate: candidate["score"])
            previous_center = (selected["cx"], selected["cy"])
        else:
            previous_center = None

        if selected is None:
            results.append({
                "frame": frame_number,
                "detected": False,
                "cx": None,
                "cy": None,
                "half_length": None,
                "angle": None,
                "confidence": None
            })
        else:
            results.append({
                "frame": frame_number,
                "detected": True,
                "cx": selected["cx"] * scale_x,
                "cy": selected["cy"] * scale_y,
                "half_length": selected["half_length"],
                "angle": selected["angle"],
                "confidence": selected["confidence"]
            })

    return results


def detect_video(video_path, device, blurball, threshold=0.7, step=1):
    cap = cv2.VideoCapture(str(video_path))
    try:
        return detect_frames(_video_frames(cap), device, blurball, threshold, step)
    finally:
        cap.release()


DETECTION_FIELDS = [
    "frame",
    "detected",
    "cx",
    "cy",
    "half_length",
    "angle",
    "confidence",
    "start_x",
    "start_y",
    "finish_x",
    "finish_y",
    "order_known"
]


def write_csv(results, csv_path, fieldnames=DETECTION_FIELDS):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    paths = yaml.safe_load(open(REPO_ROOT / "configs" / "paths.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blurball = load_blurball(paths["blurball_weights"], device)

    detections = detect_video(paths["test_video"], device, blurball)
    detections = remove_static(detections, R=5, K=5, N=3)
    detected_count = sum(result["detected"] for result in detections)
    detections = add_ends(detections)
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    write_csv(detections, out_dir / "22_001.csv")

    print(f"{detected_count} of {len(detections)} frames detected")