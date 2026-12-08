import cv2
import numpy as np


def image_batch(images, size=112, rgb=True, scale=127.5):
    batch = np.stack([cv2.resize(image, (size, size)) for image in images])
    if rgb:
        batch = batch[..., ::-1]
    pixels = batch.transpose(0, 3, 1, 2).astype(np.float32)
    return np.ascontiguousarray((pixels - 127.5) / scale)
