import importlib.util
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from .preprocess import image_batch


@cache
def architecture():
    path = Path(__file__).resolve().parents[2] / "models" / "comparison" / "AdaFace" / "net.py"
    spec = importlib.util.spec_from_file_location("adaface_net", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(weights, backbone="ir_18", checkpoint="AdaFace-IR18-WebFace4M.safetensors", *, device="cpu"):
    folder = weights / "comparison"
    network = architecture().build_model(backbone)
    state = load_file(str(folder / checkpoint))
    prefix = "model.net."
    network.load_state_dict({key.removeprefix(prefix): value
                             for key, value in state.items() if key.startswith(prefix)})
    network.to(device).eval()

    def embed(images):
        pixels = torch.from_numpy(image_batch(images, rgb=False)).to(device)
        with torch.inference_mode():
            features, _ = network(pixels)
            return features.cpu().numpy()

    return embed
