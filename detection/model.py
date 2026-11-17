import sys
from pathlib import Path
import yaml
from omegaconf import OmegaConf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BLURBALL_SRC = REPO_ROOT / "third-party" / "blurball" / "src"
PATHS_CONFIG_FILE = REPO_ROOT / "configs" / "paths.yaml"

# sys.path -> A python list of directories that it uses to search for modules
sys.path.insert(0, str(BLURBALL_SRC))

from models.blurball import BlurBall

with PATHS_CONFIG_FILE.open("r") as f:
    paths_config = yaml.safe_load(f)


def load_blurball(device):
    print(BLURBALL_SRC, BLURBALL_SRC.exists())
    config = OmegaConf.load(BLURBALL_SRC / "configs" / "model" / "blurball.yaml")
    
    model = BlurBall(config)
    checkpoint = torch.load(paths_config["blurball_weights"], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blurball = load_blurball(device)
    # Creates a PyTorch tensor with:
    #   1    -> batch size
    #   9    -> number of channels (3 frames x 3 channels = 9)
    #   288  -> height of the image
    #   512  -> width of the image
    x = torch.zeros(1,9,288,512,device=device)
    with torch.no_grad():
        y = blurball(x)
    print(y[0].shape)