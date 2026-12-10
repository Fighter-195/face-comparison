import cv2
import numpy as np

from detect_face import count_faces


def face_vectors(recognizer, image, faces):
    vectors = []
    for face in faces:
        crop = recognizer.alignCrop(image, face)
        vector = recognizer.feature(crop).reshape(-1).copy()
        vectors.append(vector / np.linalg.norm(vector))
    return np.array(vectors)


def similarity_matrix(image_path1, image_path2):
    image1, faces1 = count_faces(image_path1)
    image2, faces2 = count_faces(image_path2)
    if faces1 is None or faces2 is None:
        return None

    recognizer = cv2.FaceRecognizerSF.create(
        "models/face_recognition_sface_2021dec.onnx", ""
    )
    vectors1 = face_vectors(recognizer, image1, faces1)
    vectors2 = face_vectors(recognizer, image2, faces2)
    return vectors1 @ vectors2.T


def compare_faces_vectorized(image_path1, image_path2, threshold=0.30):
    scores = similarity_matrix(image_path1, image_path2)
    if scores is None:
        return None

    row, column = np.unravel_index(scores.argmax(), scores.shape)
    best_score = float(scores[row, column])
    best_pair = (int(row) + 1, int(column) + 1)
    return best_score, best_pair if best_score >= threshold else None
