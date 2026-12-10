"""InsightFace buffalo_l recognition encoder, ArcFace R50 WebFace600K."""
from .auraface import load_onnx


def load(weights, device="cpu"):
    return load_onnx(weights / "comparison" / "ArcFace-R50-buffalo_l.onnx", device)
