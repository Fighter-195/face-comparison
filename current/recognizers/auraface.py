import numpy as np
import onnxruntime as ort

from .preprocess import image_batch


def load(weights):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(weights / "comparison" / "AuraFace-v1.onnx"), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    model_input = session.get_inputs()[0]

    def embed(images):
        pixels = image_batch(images)
        if model_input.shape[0] == 1:
            return np.concatenate([session.run(None, {model_input.name: image[None]})[0]
                                   for image in pixels])
        return session.run(None, {model_input.name: pixels})[0]

    return embed
