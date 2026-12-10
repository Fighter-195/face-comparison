import numpy as np

from compare_faces_vectorized import similarity_matrix


def choose_pair(scores, threshold=0.30, margin=0.05):
    if scores is None:
        return "no_face_detected", None, None

    row, column = np.unravel_index(scores.argmax(), scores.shape)
    best = float(scores[row, column])
    if best < threshold:
        return "no_match", best, None

    alternatives = np.concatenate((np.delete(scores[row, :], column),
                                   np.delete(scores[:, column], row)))
    if alternatives.size and best - float(alternatives.max()) < margin:
        return "ambiguous", best, None

    return "potential_match", best, (int(row) + 1, int(column) + 1)


def compare_faces_conservative(image_path1, image_path2, threshold=0.30, margin=0.05):
    scores = similarity_matrix(image_path1, image_path2)
    return choose_pair(scores, threshold, margin)
