from .adaface import load as load_adaface


def load(weights, device="cpu"):
    return load_adaface(weights, "ir_101", "AdaFace-IR101-WebFace4M.safetensors", device=device)
