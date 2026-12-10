import torch
from facenet_pytorch import InceptionResnetV1

from .preprocess import image_batch


def load(weights):
    network = InceptionResnetV1(pretrained=None)
    checkpoint = weights / "comparison" / "20180402-114759-vggface2.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict({key: value for key, value in state.items()
                             if not key.startswith("logits.")})
    network.eval()

    def embed(images):
        pixels = image_batch(images, size=160, scale=128.0)
        with torch.inference_mode():
            return network(torch.from_numpy(pixels)).numpy()

    return embed
