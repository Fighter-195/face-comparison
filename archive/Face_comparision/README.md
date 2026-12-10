## Original prototype

The original script checks every possible pairing. If the first photo has two faces and the second has three, it calculates six scores and picks the highest. The matrix version calculates those same six scores together. Both methods produced the same results in the pilot.

```text
Face_comparision/
  detect_face.py                   YuNet detector
  comparision.py                   Compare each possible face pair with SFace
  compare_faces_vectorized.py      Calculate the same scores together with NumPy
  compare_faces_conservative.py    Rule for ambiguous group-photo matches
  test_detection.py                YuNet confidence sweep
  test_matching.py                 Labeled pair benchmark
  test_sface_thresholds.py          SFace similarity sweep
  compare_for_langflow.py           Calls the baseline and returns JSON
  langflow_face_input.py           Chat Input with the OpenCV comparison
  face_comparison_ollama.json       Langflow flow with a visible Ollama block
```

## Run the prototype

Run the commands below from the repository root.

From the repository root, create a Python virtual environment named `.venv` and install `requirements.txt`. Download `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` into a `models` folder at the repo root. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Face_comparision\compare_for_langflow.py path\to\first.jpg path\to\second.jpg
```

## Original prototype tests

- **AFW** for detection. Put its JPG files and `anno.mat` in `testimages`. [AFW download page](https://www.cs.cmu.edu/~deva/papers/face/)
- **LFW development test split** for matching. Download the archive and pair labels, then point the scripts at the pair labels and a directory containing the JPG files. [LFW photos](https://figshare.com/articles/dataset/lfw/1419681) · [LFW development test labels](https://ndownloader.figshare.com/files/5976009)

| Test | Result |
| --- | --- |
| YuNet at 0.90 on AFW | 388/468 labeled faces detected, 155/205 exact photo counts |
| YuNet at 0.85 on AFW | 452/468 labeled faces detected, 176/205 exact photo counts |
| Nested-loop comparison on the LFW development split | 985/1,000 correct, 8 false matches, 7 missed matches |
| Matrix calculation on the same LFW pairs | 985/1,000 correct, with similar end-to-end runtime |

A detected box counts as a match when the overlap covers at least half of the total area covered by the two boxes. The group-photo rule flags close scores for review and still needs a labeled test.

```powershell
.\.venv\Scripts\python.exe Face_comparision\test_detection.py 0.80 0.85 0.90
.\.venv\Scripts\python.exe Face_comparision\test_matching.py pairsDevTest.txt lfw-images
.\.venv\Scripts\python.exe Face_comparision\test_sface_thresholds.py pairsDevTest.txt lfw-images --method baseline
```

For the LFW commands, `lfw-images` can contain the extracted JPG files directly or retain the dataset's per-person folders.

## Langflow

Start Ollama with a local Qwen3 model, then import `Face_comparision/face_comparison_ollama.json` into Langflow 1.13. In **Chat Input**, set **Project Folder** to this repo's absolute path. In the middle **Ollama** block, select the model shown by `ollama list`. The export defaults to `qwen3-ey:latest`, the name used in the local demo.

Open **Playground**, attach two photos to one message, and type `Compare these photos.` **Chat Input** runs OpenCV and adds the verdict to the text prompt. The **Instructions** field controls how Qwen explains the result. The middle block runs Qwen in Ollama and passes the reply to **Chat Output**. [Langflow Chat Input and Output](https://docs.langflow.org/chat-input-and-output)
