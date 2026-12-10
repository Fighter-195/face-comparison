"""Run the local face verification benchmark from a prepared workspace."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "current"
AUDIT = ROOT / "runs/verification-audit"

ORIGINAL_MODELS = ("SFace", "FaceNet", "AdaFace", "EdgeFace", "AuraFace", "AdaFaceIR101", "ArcFace")
DATASETS = ("CALFW", "XQLFW")
TIMING_ARTIFACTS = (
    "cpu_profile.csv",
    "queue_profile.csv",
    "api_http_bursts.csv",
    "api_http_requests.csv",
    "XQLFW_preprocessing_ablation.csv",
    "XQLFW_preprocessing_timing.csv",
)
SCORE_ARTIFACTS = ("metrics.csv", "fold_metrics.csv", "fixed_CALFW_to_XQLFW.csv",
                   "fixed_CALFW_to_XQLFW_evidence.npz")
TRANSFORMER_ARTIFACTS = tuple(
    f"{name}_face_transformer_{suffix}" for name in DATASETS
    for suffix in ("center_retry.csv", "vectors_center_retry.npz")
)


def require(paths, action):
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"{action}. Missing files:\n  " + "\n  ".join(missing))


def verify_checkpoints():
    require([AUDIT / "model_manifest.csv"], "Restore the benchmark's checkpoint manifest")
    with (AUDIT / "model_manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["model"] for row in rows} != set(ORIGINAL_MODELS) | {"YuNet"}:
        raise SystemExit("The checkpoint manifest does not list the seven encoders and YuNet.")
    paths = [ROOT / "models" / row["checkpoint"] for row in rows]
    require(paths, "Restore the benchmark checkpoints")
    for path, row in zip(paths, rows):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != int(row["bytes"]) or digest != row["sha256"]:
            raise SystemExit(f"Checkpoint differs from recorded manifest: {path}")
    print(f"Verified {len(paths)} checkpoint files against the recorded SHA-256 manifest.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="verify",
                        choices=("verify", "scores", "face-transformer", "latency"),
                        help="verify cached results (default), rebuild scores, rerun FaceTransformer, or refresh CPU/API timing")
    args = parser.parse_args()
    python = ROOT / ".venv-cuda/Scripts/python.exe"
    require([python], "Set up the Python workspace environment first")
    require([ROOT / "datasets" / dataset / "pairs.csv" for dataset in DATASETS],
            "Prepare the CALFW and XQLFW pair lists first")
    env = dict(os.environ, FACE_STUDY_OUT=str(AUDIT))

    def run(script, *options):
        print(f"Running {script} {' '.join(options)}", flush=True)
        try:
            subprocess.run([str(python), "-u", str(CURRENT / script), *options],
                           cwd=ROOT, env=env, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"{script} failed with exit code {error.returncode}") from error

    verify_checkpoints()
    checkpoint = AUDIT / "face-transformer/FaceTransformerOctupletLoss.onnx"
    require([checkpoint], "Restore the published FaceTransformer checkpoint")
    with checkpoint.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if source_hash != "aa995cce8b137ccdc65b394cc57c6b1fdafc7012ce5197e62a4cf8d8e61db4f2":
        raise SystemExit("FaceTransformer differs from the published checkpoint manifest.")
    if args.mode == "scores":
        for name in DATASETS:
            require([ROOT / "runs" / f"{name}-fresh/detections.csv"],
                    f"Prepare the reference crops for {name} first")
        require([ROOT / "models/comparison/ArcFace-R50-buffalo_l.onnx"],
                "Restore the ArcFace checkpoint before rebuilding the seven-model comparison")
        run("study_embeddings.py", "--models", *ORIGINAL_MODELS)
        run("study_evaluate.py")
        run("study_fixed_transfer.py")
        run("study_score_ensemble.py")
        run("study_plots.py")
    elif args.mode == "face-transformer":
        runtimes = (AUDIT / "intel-detector/runtime", AUDIT / "face-transformer/facemesh")
        if not all(path.is_dir() for path in runtimes):
            raise SystemExit("Restore the isolated OpenVINO and FaceMesh runtimes. See README.md.")
        env["PYTHONPATH"] = os.pathsep.join([*(str(path) for path in runtimes),
                                           *filter(None, [env.get("PYTHONPATH")])])
        for name in DATASETS:
            run("study_face_transformer.py", "--dataset", name)
            run("study_face_transformer.py", "--dataset", name, "--center-retry")
        run("study_face_transformer.py", "--timing-only")
    elif args.mode == "latency":
        run("study_profile.py")
        run("study_preprocessing_ablation.py", "--timing-only")
        run("study_api_audit.py")
        run("study_plots.py")

    require([AUDIT / path for path in (*SCORE_ARTIFACTS, *TRANSFORMER_ARTIFACTS, *TIMING_ARTIFACTS)],
            "Restore the prepared benchmark artifacts or run the corresponding rebuild mode")
    run("study_integrity.py")
    for name in DATASETS:
        run("study_verify_face_transformer.py", "--dataset", name)
    run("study_mentor_report.py")
    print(ROOT / "reports/Face verification project and benchmark.md", flush=True)


if __name__ == "__main__":
    main()
