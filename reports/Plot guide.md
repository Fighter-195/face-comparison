## Reading the plots

### XQLFW scores by pair and cutoff

![FaceTransformer XQLFW test scores by route and class](../runs/verification-audit/XQLFW-final-cosine-cutoffs.png)

Each dot is one held-out pair. Cosine similarity is on the vertical axis. Its full range is −1 to 1. This figure zooms to 0.60–1.00 and contains every test score. The horizontal position groups the pairs by their known label and orders scores within each group. It has no time meaning. Dark rings mark errors. The two panels distinguish pairs with two aligned images and pairs that needed a center crop.

The dotted line is the route's cutoff, fixed using the calibration split. A dot on or above the line is accepted as the same person. An impostor dot on or above the line is a false match. A genuine dot below it is a missed match. The aligned route made 4 false matches and 32 missed matches. The smaller fallback route made 2 false matches and no missed matches. Only six impostor pairs used fallback, so each additional false match would move its observed false-match rate by about 17 percentage points.

### What the other figures show

| Figure | How to read it |
| --- | --- |
| Score distributions ([CALFW](../runs/verification-audit/CALFW-similarities.png) · [XQLFW](../runs/verification-audit/XQLFW-similarities.png)) | Cosine similarity is horizontal. The vertical axis is the percentage of each scored class in a bin (0%–100%, e.g., up to ~25%, rather than a 0–1 fraction). Where the two distributions overlap, a threshold trades one kind of error for the other. |
| Threshold sweep ([CALFW](../runs/verification-audit/CALFW-threshold-sweep.png) · [XQLFW](../runs/verification-audit/XQLFW-threshold-sweep.png)) | The horizontal axis is a proposed cosine cutoff. The vertical axis gives error rates. Raising the cutoff generally reduces false matches and increases missed matches. The curves describe the scored cohort. Use the fixed calibration cutoff to read the reported test decision. |
| ROC and error trade-off ([CALFW](../runs/verification-audit/CALFW-operating-curves.png) · [XQLFW](../runs/verification-audit/XQLFW-operating-curves.png)) | ROC plots genuine acceptance against false matches. The error trade-off plots missed matches against false matches. Each point comes from a cutoff. These curves summarize the scored pairs. Read pair coverage alongside them. |
| HTTP concurrency ([IR-101 API](../runs/verification-audit/api-http-concurrency.png)) | Horizontal values count simultaneous requests. Vertical values are elapsed time. Solid lines are client p95. Dashed lines are server p50. The earlier API's shared model lock causes requests to wait during bursts. |
