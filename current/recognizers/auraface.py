import numpy as np
import onnxruntime as ort

from .preprocess import image_batch


def load_onnx(path, device="cpu"):
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDA provider is unavailable")
        providers.insert(0, "CUDAExecutionProvider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=providers,
    )
    if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime fell back to CPU")
    model_input = session.get_inputs()[0]

    def embed(images):
        pixels = image_batch(images)
        if model_input.shape[0] == 1:
            return np.concatenate([session.run(None, {model_input.name: image[None]})[0]
                                   for image in pixels])
        return session.run(None, {model_input.name: pixels})[0]

    return embed

def load(weights, device="cpu"):
    return load_onnx(weights / "comparison" / "AuraFace-v1.onnx", device)
