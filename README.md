# Face verification benchmark

CPU-based one-to-one face verification on CALFW and XQLFW. The local study separates identities for fitting, threshold calibration and final testing. Each held-out pair counts once toward accuracy, including abstentions.

| Dataset | Highest observed configuration | Correct / attempts | Accuracy |
| --- | --- | ---: | ---: |
| CALFW | AdaFace IR-101 + EdgeFace review + FaceNet fallback | 856/914 | 93.65% |
| XQLFW | FaceTransformer + landmark retry + center-crop fallback | 836/874 | 95.65% |

Both test cohorts were reused during development, so the headline results are exploratory. The older 95.23% result is from CALFW's 6,000-pair fold protocol with a fresh threshold per fold. The mentor report explains the distinction and gives the model-by-model metrics, runtime conditions, plots and data limitations.

- [Mentor report (PDF)](reports/Face%20verification%20benchmark%20-%20Mentor%20report.pdf)
- [One-table model comparison](runs/verification-audit/mentor_combined_metrics.csv)
- [Matched API processing times](runs/verification-audit/matched_api_summary.csv)
- [Final API concurrency results](runs/verification-audit/face_transformer_http_summary.csv)
- [Benchmark methods and detailed audit](reports/Face%20verification%20benchmark%20audit.md)
- [Final cutoff and score plot](runs/verification-audit/XQLFW-final-cosine-cutoffs.png)
- [Repository layout and reproduction steps](reports/Reproducibility%20and%20local%20API.md)

## Run the final CPU API

Download the [FaceTransformer Windows ZIP](dist/face-transformer-local-api.zip) using GitHub's Download raw file button. Extract it, run `Setup.cmd`, then run `Start.cmd`. Open [the local upload page](http://127.0.0.1:8000/). Setup requires 64-bit Python 3.11 and internet access. It fetches the exact weights from their publishers and checks their hashes. The installed app runs on loopback and can work offline. [API instructions](local_api/README.md)

The API reports warm processing time, queue wait and CPU used by the serving process. Each process accepts one active comparison and a bounded queue. For a second replica, start the app on port 8001 and distribute requests across both ports. See the load results before choosing a replica count.

## Replay the final evaluation

From PowerShell at the checkout root:

```powershell
py -3.11 current/replay_final.py
```

The command recomputes the final FaceTransformer cutoffs and confusion counts from the saved calibration and test scores on both datasets. It uses only Python's standard library. For fresh inference, restore the public source datasets, exact checkpoints and benchmark environment described in the [reproduction guide](reports/Reproducibility%20and%20local%20API.md).

| Folder | Contents |
| --- | --- |
| `current/` | Current study and reproducibility scripts |
| `reports/` | Mentor PDF, editable Markdown source and supporting audit |
| `runs/verification-audit/` | Published aggregate metrics, final scalar scores and plots |
| `local_api/` | Standalone Windows API source and setup instructions |
| `dist/` | Installer ZIP |
| `archive/` | Prior project and benchmark snapshot |
