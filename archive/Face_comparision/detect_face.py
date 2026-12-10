import cv2
def count_faces(image_path):
    image=cv2.imread(image_path)
    print(type(image))
    height,width=image.shape[:2]
    print(f"Image size: {width} × {height} pixels")
    detector = cv2.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (width, height),
    )
    detector.setInputSize((width,height))
    detector.setScoreThreshold(0.85)
    _, faces = detector.detect(image)
    return image,faces
