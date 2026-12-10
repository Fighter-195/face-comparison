"""Join held-out decisions and measured processing profiles for the mentor report."""

import csv
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[1] / "runs/verification-audit"
LABELS = {
    "AdaFace": "AdaFace IR-18", "AdaFaceIR101": "AdaFace IR-101",
    "ArcFace": "ArcFace R50", "AuraFace": "AuraFace", "EdgeFace": "EdgeFace",
    "FaceNet": "FaceNet", "SFace": "SFace",
    "AdaFaceIR101 + FaceNet fallback": "IR-101 + FaceNet fallback",
    "AdaFaceIR101 + EdgeFace review + FaceNet fallback": "IR-101 + EdgeFace review + FaceNet fallback",
    "FaceTransformer": "FaceTransformer + landmark retry + crop fallback",
}
BASELINES = tuple(LABELS)[:7]
CASCADE_FILES = ("legacy_cascade_processing_fallback.csv", "legacy_cascade_processing_review.csv")


def read(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def model_stats():
    profiles = {row["model"]: row for row in read("cpu_profile.csv")}
    return {
        **{name: (int(profiles[name]["parameters"]), float(profiles[name]["checkpoint_mib"]))
           for name in BASELINES},
        "AdaFaceIR101 + FaceNet fallback": (
            int(profiles["AdaFaceIR101 with FaceNet fallback route"]["parameters"]),
            float(profiles["AdaFaceIR101 with FaceNet fallback route"]["checkpoint_mib"]),
        ),
        "AdaFaceIR101 + EdgeFace review + FaceNet fallback": (
            sum(int(profiles[name]["parameters"]) for name in ("AdaFaceIR101", "EdgeFace", "FaceNet")),
            sum(float(profiles[name]["checkpoint_mib"]) for name in ("AdaFaceIR101", "EdgeFace", "FaceNet")),
        ),
        "FaceTransformer": (63_218_176, 265_588_954 / (1024 ** 2)),
    }


def processing_profiles():
    original = {
        ("both", r["model"]): dict(p50=r["processing_p50_ms"], p95=r["processing_p95_ms"],
                                 cpu_ms=r["cpu_mean_ms"], core_pct=float(r["effective_cpu_cores"]) * 100,
                                 rss=r["process_peak_rss_mib"], samples=r["timed_pairs"],
                                 timing_source="A: CALFW aligned CPU profile")
        for r in read("cpu_profile.csv") if r["model"] in BASELINES
    }
    for filename in CASCADE_FILES:
        for r in read(filename):
            original[(r["dataset"], r["model"])] = dict(
                p50=r["processing_p50_ms"], p95=r["processing_p95_ms"], cpu_ms=r["cpu_mean_ms"],
                core_pct=r["process_core_pct"], rss=r["rss_max_mib"], samples=r["attempts"],
                timing_source="B: full held-out cascade on the row dataset",
            )
    latest = next(r for r in read("face_transformer_http_summary.csv")
                  if (r["workers"], r["concurrent"]) == ("1", "1"))
    original[("both", "FaceTransformer")] = dict(
        p50=latest["processing_p50_ms"], p95=latest["processing_p95_ms"], cpu_ms=latest["cpu_mean_ms"],
        core_pct=float(latest["effective_cores"]) * 100, rss=latest["worker_rss_max_mib"],
        samples=latest["accepted"], timing_source="C: XQLFW one-worker localhost API",
    )
    return original


def final_metrics(dataset):
    row = next(r for r in read(f"{dataset}_face_transformer_verified.csv") if r["route"] == "total")
    tp, tn, fp, fn = (int(row[key]) for key in ("tp", "tn", "fp", "fn"))
    return dict(row, coverage=1, correct_per_attempt=(tp + tn) / int(row["pairs"]),
                precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                fmr=fp / (fp + tn), fnmr=fn / (fn + tp))


def comparison_rows():
    stats, timing = model_stats(), processing_profiles()
    recorded = {(r["dataset"], r["model"]): r for r in read("metrics.csv")
                if r["protocol"] == "identity_disjoint" and r["operating"] == "balanced"
                and r["variant"] in {"frozen", "cascade"}}
    for dataset in ("CALFW", "XQLFW"):
        for key, name in LABELS.items():
            row = final_metrics(dataset) if key == "FaceTransformer" else recorded[(dataset, key)]
            profile = timing[(dataset, key)] if (dataset, key) in timing else timing[("both", key)]
            tp, tn, fp, fn = (int(row[k]) for k in ("tp", "tn", "fp", "fn"))
            parameters, weights = stats[key]
            yield dict(dataset=dataset, configuration=name, correct=tp + tn, attempts=int(row["pairs"]),
                       **{field: float(row[field]) for field in
                          ("correct_per_attempt", "coverage", "precision", "recall", "f1", "fmr", "fnmr")},
                       tp=tp, tn=tn, fp=fp, fn=fn, **profile,
                       effective_cpu_cores=float(profile["core_pct"]) / 100,
                       encoder_parameters_or_initializers=parameters, encoder_weights_mib=weights)


def export():
    rows = list(comparison_rows())
    with (AUDIT / "mentor_combined_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    export()
