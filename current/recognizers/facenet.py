import torch

from .inception_resnet_v1 import InceptionResnetV1
from .preprocess import image_batch


def load(weights, device="cpu"):
    network = InceptionResnetV1()
    checkpoint = weights / "comparison" / "20180402-114759-vggface2.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict({key: value for key, value in state.items()
                             if not key.startswith("logits.")})
    network.to(device).eval()

    def embed(images):
        pixels = torch.from_numpy(image_batch(images, size=160, scale=128.0)).to(device)
        with torch.inference_mode():
            return network(pixels).cpu().numpy()

    return embed
