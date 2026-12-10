"""Prespecified fit-only routing with a globally calibrated score for each policy."""

import numpy as np


# Gates are in impostor-standard-deviation units. A zero band represents fusion
# on every scored pair. The raw route is kept separate from manual review.
POLICIES = (
    ("EdgeFace fast path + IR-101 review", "EdgeFace", "AdaFaceIR101", 0.65, False),
    ("EdgeFace fast path + ArcFace review", "EdgeFace", "ArcFace", 0.65, False),
    ("ArcFace + IR-101 fusion", "ArcFace", "AdaFaceIR101", 0.0, False),
    ("ArcFace + raw FaceNet fallback", "ArcFace", None, 0.0, True),
    ("EdgeFace + IR-101 review + raw fallback", "EdgeFace", "AdaFaceIR101", 0.65, True),
    ("SFace fast path + AuraFace review", "SFace", "AuraFace", 0.65, False),
)


def standardize(scores, fit, labels):
    negative = scores[fit & ~labels & np.isfinite(scores)]
    if len(negative) < 2 or np.std(negative) < 1e-8:
        raise ValueError("Insufficient fit impostor scores for normalization")
    return (scores - negative.mean()) / negative.std()


def policy_scores(variants, raw, fit, labels, threshold):
    normalized = {name: standardize(scores, fit, labels) for name, scores in variants.items()}
    normalized_raw = standardize(raw, fit, labels)
    for policy, first, second, band, fallback in POLICIES:
        if first not in normalized or (second is not None and second not in normalized):
            continue
        primary = normalized[first]
        combined = primary.copy()
        route = np.full(len(primary), "abstain", dtype="U16")
        route[np.isfinite(primary)] = "primary"
        if second is not None:
            secondary = normalized[second]
            review = np.isfinite(primary) & np.isfinite(secondary)
            if band:
                available = fit & np.isfinite(primary)
                center = threshold(primary[available], labels[available])
                review &= np.abs(primary - center) <= band
            combined[review] = (primary[review] + secondary[review]) / 2
            route[review] = "review"
        if fallback:
            use_raw = ~np.isfinite(primary) & np.isfinite(normalized_raw)
            combined[use_raw] = normalized_raw[use_raw]
            route[use_raw] = "raw_fallback"
        yield policy, combined, route
