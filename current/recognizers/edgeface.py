import sys

import torch

from .preprocess import image_batch


def load_network(weights, device="cpu"):
    folder = weights / "comparison"
    sys.path.insert(0, str(folder / "EdgeFace"))
    try:
        from backbones import get_model
    finally:
        sys.path.pop(0)

    network = get_model("edgeface_xs_gamma_06")
    checkpoint = folder / "edgeface_xs_gamma_06.pt"
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return network.to(device).eval()


def load(weights, device="cpu"):
    network = load_network(weights, device)

    def embed(images):
        pixels = torch.from_numpy(image_batch(images)).to(device)
        with torch.inference_mode():
            return network(pixels).cpu().numpy()

    return embed
