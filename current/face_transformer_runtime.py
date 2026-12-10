"""CPU inference shared by the FaceTransformer study and local API."""

import hashlib

import cv2
import numpy as np

DETECTOR = "face-detection-retail-0004"
LANDMARKS = "landmarks-regression-retail-0009"
CHECKSUMS = {
    f"{DETECTOR}.xml": "1933e7a49baafaf809c4d4c89d6380f018cccdd3be9f96360bc5de3f3008412fbb262236e06fddb3ecdbb5a6a990d010",
    f"{DETECTOR}.bin": "a2b4fa6dc07a37fb70d3ff11c207e19c167d45b6db5392e7e759b924df8ce16dbcdb8edff682c38820cc2e54bf6fdabf",
    f"{LANDMARKS}.xml": "f551a3f78308205aee2b921b1127d6a085414bcdd2dbc525c19acf70e88aa84033dc3f97ec16cd363d4cba12a461983c",
    f"{LANDMARKS}.bin": "ea8afdd4f0eec7273b21bd55c439d3255dd476411175675646e75349241ff81e50bf8f30fbced3f9d683bdc32bfa3db2",
}
CANDIDATES = (.50, .65, .75, .85, .90)


class IntelAligner:
    def __init__(self, aligner, model_dir):
        from openvino import Core

        for filename, checksum in CHECKSUMS.items():
            if hashlib.sha384((model_dir / filename).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Intel model checksum mismatch: {filename}")
        core = Core()
        options = {"INFERENCE_NUM_THREADS": 2, "PERFORMANCE_HINT": "LATENCY"}
        self.detect_model = core.compile_model(model_dir / f"{DETECTOR}.xml", "CPU", options)
        self.landmark_model = core.compile_model(model_dir / f"{LANDMARKS}.xml", "CPU", options)
        self.aligner = aligner

    def proposals(self, image):
        blob = cv2.dnn.blobFromImage(image, size=(300, 300))
        rows = next(iter(self.detect_model([blob]).values())).reshape(-1, 7)
        rows = rows[(rows[:, 0] == 0) & (rows[:, 1] == 1) & (rows[:, 2] >= CANDIDATES[0])]
        return rows[np.argsort(-rows[:, 2])]

    def align(self, image, proposal):
        height, width = image.shape[:2]
        left, top, right, bottom = np.clip(
            (proposal[3:7] * [width, height, width, height]).round().astype(int),
            [0, 0, 0, 0], [width, height, width, height])
        crop = image[top:bottom, left:right]
        if not crop.size:
            return None
        box = np.array([left, top, right-left, bottom-top], dtype=np.float32)
        blob = cv2.dnn.blobFromImage(crop, size=(48, 48))
        points = next(iter(self.landmark_model([blob]).values())).reshape(5, 2)
        points = points * box[2:] + box[:2]
        # Both templates expect eyes, nose and mouth corners in image-left order.
        points[:2] = points[:2][np.argsort(points[:2, 0])]
        points[3:] = points[3:][np.argsort(points[3:, 0])]
        face = np.r_[box, points.ravel(), proposal[2]].astype(np.float32)
        return self.aligner.alignCrop(image, face)


CHECKPOINT_SHA256 = "aa995cce8b137ccdc65b394cc57c6b1fdafc7012ce5197e62a4cf8d8e61db4f2"
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]])


def align_points(image, points):
    x, y = points.T
    zeros, ones = np.zeros(len(points)), np.ones(len(points))
    design = np.vstack((np.column_stack((x, -y, ones, zeros)),
                        np.column_stack((y, x, zeros, ones))))
    a, b, tx, ty = np.linalg.lstsq(design, TEMPLATE.T.ravel(), rcond=None)[0]
    transform = np.array([[a, -b, tx], [b, a, ty]])
    return cv2.warpAffine(image, transform, (112, 112))


def mesh_alignment(image, mesh):
    faces = mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).multi_face_landmarks
    if not faces or len(faces) != 1:
        return None
    points = [faces[0].landmark[i] for i in (470, 475, 1, 57, 287)]
    height, width = image.shape[:2]
    landmarks = np.array([(point.x * width, point.y * height) for point in points])
    return align_points(image, landmarks)


def align_with_backups(image, mesh, yunet, intel, aligner):
    crop = mesh_alignment(image, mesh)
    if crop is not None:
        return crop, True
    faces = detected(yunet, image)
    if faces is not None and len(faces) == 1:
        return aligner.alignCrop(image, faces[0]), False
    proposals = intel.proposals(image)
    accepted = proposals[proposals[:, 2] >= .75]
    return (intel.align(image, accepted[0]), False) if len(accepted) == 1 else (None, False)


def retry_image(image):
    height, width = image.shape[:2]
    x, y = round(width * .1), round(height * .1)
    return cv2.resize(image[y:height-y, x:width-x], None, fx=2, fy=2,
                      interpolation=cv2.INTER_CUBIC)


def normalize(feature, name):
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 0:
        raise ValueError(f"{name} returned an invalid embedding.")
    return vector / length


def center_crop(image):
    height, width = image.shape[:2]
    size = min(height, width)
    top, left = (height - size) // 2, (width - size) // 2
    return image[top:top + size, left:left + size]


def detected(detector, image):
    detector.setInputSize((image.shape[1], image.shape[0]))
    return detector.detect(image)[1]


class FaceTransformer:
    def __init__(self, model_dir, intel_dir, checkpoint):
        from openvino import Core

        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("FaceTransformer checkpoint SHA-256 differs from the publisher manifest")
        cv2.setNumThreads(2)
        yunet = str(model_dir / "face_detection_yunet_2023mar.onnx")
        self.primary = cv2.FaceDetectorYN.create(yunet, "", (320, 320), .85)
        self.retry = cv2.FaceDetectorYN.create(yunet, "", (320, 320), .65)
        self.aligner = cv2.FaceRecognizerSF.create(
            str(model_dir / "face_recognition_sface_2021dec.onnx"), "")
        self.intel = IntelAligner(self.aligner, intel_dir)
        core = Core()
        graph = core.read_model(checkpoint)
        graph.reshape({graph.input(0): [1, 3, 112, 112]})
        self.network = core.compile_model(graph, "CPU", {
            "INFERENCE_NUM_THREADS": 4, "PERFORMANCE_HINT": "LATENCY",
        })

    @staticmethod
    def make_mesh():
        from mediapipe import solutions

        return solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                             max_num_faces=2, min_detection_confidence=.5)

    def embedding(self, crop):
        # The model card specifies RGB bytes scaled within the ONNX graph.
        array = np.ascontiguousarray(crop[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        return normalize(next(iter(self.network([array]).values())), "FaceTransformer")

    def compare(self, images, mesh, cutoffs):
        vectors, aligned = [], []
        for image in images:
            crop, _ = align_with_backups(image, mesh, self.primary, self.intel, self.aligner)
            if crop is None:
                crop, _ = align_with_backups(retry_image(image), mesh, self.retry, self.intel, self.aligner)
            aligned.append(crop is not None)
            if crop is None:
                crop = cv2.resize(center_crop(image), (112, 112))
            vectors.append(self.embedding(crop))
        route = "aligned" if all(aligned) else "raw_fallback"
        cutoff = cutoffs[route]
        score = float(np.clip(np.einsum("i,i->", vectors[0], vectors[1]), -1, 1))
        return route, score, cutoff, score >= cutoff
