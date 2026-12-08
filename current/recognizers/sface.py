import cv2
import numpy as np


def load(weights):
    network = cv2.FaceRecognizerSF.create(
        str(weights / "face_recognition_sface_2021dec.onnx"), ""
    )

    def embed(images):
        return np.concatenate([network.feature(cv2.resize(image, (112, 112))).copy()
                               for image in images])

    return embed
