import sys

import torch
from safetensors.torch import load_file

from .preprocess import image_batch


def load(weights):
    folder = weights / "comparison"
    sys.path.insert(0, str(folder / "AdaFace"))
    try:
        from net import build_model
    finally:
        sys.path.pop(0)

    network = build_model("ir_18")
    state = load_file(str(folder / "AdaFace-IR18-WebFace4M.safetensors"))
    prefix = "model.net."
    network.load_state_dict({key.removeprefix(prefix): value
                             for key, value in state.items() if key.startswith(prefix)})
    network.eval()

    def embed(images):
        pixels = image_batch(images, rgb=False)
        with torch.inference_mode():
            features, _ = network(torch.from_numpy(pixels))
        return features.numpy()

    return embed
