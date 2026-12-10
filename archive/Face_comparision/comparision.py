import cv2
from detect_face import count_faces
def compare_faces(image_path1, image_path2):

    recognizer = cv2.FaceRecognizerSF.create(
            "models/face_recognition_sface_2021dec.onnx",
            "",
    )


    image1,faces1=count_faces(image_path1)
    image2,faces2=count_faces(image_path2)
    count1 = 0 if faces1 is None else len(faces1)
    count2 = 0 if faces2 is None else len(faces2)
    if(count1==0 or count2==0):
        print("No faces detected in one or both images.")
    else:
        embeddings1=[]
        embeddings2=[]
        for face in faces1:
            crop = recognizer.alignCrop(image1, face)
            embeddings1.append(recognizer.feature(crop))
        for face in faces2:
            crop = recognizer.alignCrop(image2, face)
            embeddings2.append(recognizer.feature(crop))
        best_score = float("-inf")
        best_pair = None

        for i, embedding1 in enumerate(embeddings1, start=1):
            for j, embedding2 in enumerate(embeddings2, start=1):
                score = recognizer.match(
                    embedding1, embedding2, cv2.FaceRecognizerSF_FR_COSINE
                )
                print(f"Photo 1 face {i} vs photo 2 face {j}: {score:.3f}")

                if score > best_score:
                    best_score = score
                    best_pair = (i, j)
        threshold=0.3
        if best_score >= threshold:
           return best_score, best_pair

        return best_score, None
