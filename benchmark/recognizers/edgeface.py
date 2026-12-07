import sys

import torch

from .preprocess import image_batch


def load(weights):
    folder = weights / "comparison"
    sys.path.insert(0, str(folder / "EdgeFace"))
    try:
        from backbones import get_model
    finally:
        sys.path.pop(0)

    network = get_model("edgeface_xs_gamma_06")
    checkpoint = folder / "edgeface_xs_gamma_06.pt"
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network.eval()

    def embed(images):
        with torch.inference_mode():
            return network(torch.from_numpy(image_batch(images))).numpy()

    return embed
