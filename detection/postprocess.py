import cv2
import numpy as np
import torch
import yaml
from model import load_blurball, REPO_ROOT
from preprocess import read_frames, preprocess


def heatmap_to_detection(heatmap, threshold = 0.7):
    # Convert the heatmap to actual details of the streak -> angle, half-length, confidence and score.
    heatmap_max = heatmap.max()
    # reject the weak heatmaps
    if heatmap_max <= threshold:
        return None

    # Apply threshold to the heatmap to create a binary mask 
    _, mask = cv2.threshold(heatmap, threshold, 1, cv2.THRESH_BINARY)
    # Find connected components in the binary mask to identify distinct blobs
    n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    best_k = 0
    max_score = 0

    # Iterate through each blob to find the one with the highest score based on the heatmap values
    for k in range(1, n_labels):
        ys, xs = np.where(labels == k)  
        score = heatmap[ys, xs].sum()
        if score > max_score:
            max_score = score
            best_k = k

    #  Calculate the center of mass (cx, cy) of the best blob using the heatmap values as weights
    ys, xs = np.where(labels == best_k)
    w = heatmap[ys, xs]
    cx = (xs * w).sum() / w.sum()
    cy = (ys * w).sum() / w.sum()

    blob = (labels == best_k).astype(np.uint8)
    m = cv2.moments(blob, binaryImage=True)
    #  compares the left–right spread, the up–down spread and the tilt, and works out which direction the blob is stretched in
    # a blob tilted at exactly 45 degrees (mu20 = mu02, mu11 != 0) gives 45.
    # BlurBall's own code forces 0 whenever mu20 = mu02, which is wrong for the 45-degree case.
    angle = np.degrees(0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))

    coords = np.column_stack((ys, xs)).astype(np.float32)
    mean, vecs = cv2.PCACompute(coords, mean=None)
    projected = (coords - mean) @ vecs[0]
    half_length = (projected.max() - projected.min())/2

    return {
    "cx": cx,                     
    "cy": cy,
    "angle": angle,               
    "half_length": half_length,   
    "confidence": w.max(),        
    "score": max_score,        
}


if __name__ == "__main__":
    # Load configuration paths from the YAML file
    paths = yaml.safe_load(open(REPO_ROOT / "configs" / "paths.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   
    # Load the BlurBall model with the specified weights and device
    blurball = load_blurball(paths["blurball_weights"], device)

    frames = read_frames(paths["test_video"], first_frame=395, num_frames=3)
    x = preprocess(frames).to(device)

    with torch.no_grad():
        y = blurball(x)
    
    heatmap = y[0].sigmoid()[0,1].cpu().numpy()
    detection = heatmap_to_detection(heatmap)
    video_x = detection["cx"] * 2.5
    video_y = detection["cy"] * 2.5
    print(f"Center: ({video_x}, {video_y}), angle : {detection['angle']}, half_length : {detection['half_length']}, confidence : {detection['confidence']}, score : {detection['score']}")

