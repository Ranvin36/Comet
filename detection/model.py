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



def load_blurball(weights_path, device):
    # Load the blurball configuration , blurball expects  a nested config object with both dictionary style and attribute style access to the configuration values
    config = OmegaConf.load(BLURBALL_SRC / "configs" / "model" / "blurball.yaml")

    model = BlurBall(config)
    # Load the models weights from the checkpoint file, copies the values into the blurball model
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model


if __name__ == "__main__":
    with PATHS_CONFIG_FILE.open("r") as f:
        paths_config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blurball = load_blurball(paths_config["blurball_weights"],device)
    # Creates a PyTorch tensor with:
    #   1    -> batch size
    #   9    -> number of channels (3 frames x 3 channels = 9)
    #   288  -> height of the image
    #   512  -> width of the image
    x = torch.zeros(1,9,288,512,device=device)
    with torch.no_grad():
        y = blurball(x)
    print(y[0].shape)