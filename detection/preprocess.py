import torchvision.transforms as T
import cv2
import torch
import numpy as np
import yaml
from model import load_blurball, REPO_ROOT

TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def read_frames(video_path,first_frame, num_frames=3):
    frames = []
    # Open the video file 
    cap = cv2.VideoCapture(str(video_path))
    # Moves to the requested frame in the video
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    # Read three frames from the starting position since blurball's model is configured for 3 input frames
    for i in range(num_frames):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Could not read frame {first_frame + i} from video {video_path}")
        frames.append(frame)
    
    cap.release()
    return frames


def preprocess(frames):
    if not frames:
        raise ValueError("No frames were provided")

    height, width = frames[0].shape[:2]
    if width * 9 != height * 16:
        raise ValueError(
            f"Frame must have a 16:9 aspect ratio, got {width}x{height}"
        )

    # Scale the frames to the required size
    scale_x = 512 / width
    scale_y = 288 / height
    # The transformation matrix for resizing the frames to 512x288 pixels.
    matrix = np.array([
        [scale_x, 0, 0],
        [0, scale_y, 0]
    ], dtype=np.float32)

    preprocessed_frames = []
    for frame in frames:
        # Convert the frame from BGR to RGB color space since OpenCV reads images in BGR format.
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize the frame to 512x288 pixels using the transformation matrix. 
        frame = cv2.warpAffine(
            frame,  
            matrix,
            (512, 288), 
            flags=cv2.INTER_LINEAR)
        frame = TRANSFORM(frame)
        preprocessed_frames.append(frame)

    return torch.cat(preprocessed_frames, dim=0).unsqueeze(0)


if __name__ == "__main__":
    # Load configuration paths from the YAML file
    paths = yaml.safe_load(open(REPO_ROOT / "configs" / "paths.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load the BlurBall model with the specified weights and device
    blurball = load_blurball(paths["blurball_weights"], device)

    frames = read_frames(paths["test_video"], first_frame=395, num_frames=3)
    x = preprocess(frames).to(device)
    with torch.no_grad():
        # Run the preprocessed frames through the BlurBall model to get the output heatmap
        y = blurball(x)
    print(y[0].shape)
    # Get the heatmap for the second channel (index 1) and apply the sigmoid function to get values between 0 and 1
    heatmap = y[0].sigmoid()[0,1]
    print(heatmap.max().item())
    # Find the coordinates of the maximum value in the heatmap, which indicates the most likely location of the detected object
    row, col = divmod(heatmap.argmax().item(), 512)
    print(col, row)

    # Convert the heatmap to a numpy array and resize it to the original video resolution
    hm = heatmap.detach().cpu().numpy()
    hm = cv2.resize(hm, (1280, 720))
    hm = (hm * 255).astype(np.uint8)

    # Create a color map from the heatmap and overlay it on the original frame for visualization
    coloured = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(frames[1], 0.6, coloured, 0.4, 0)

    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / "heatmap_396.png"), overlay)