# Final data drop zone

Place uploaded final-result data here when using external traces.

Required files:

| File | Required | Purpose |
|---|---:|---|
| `users.csv` | Yes | User IDs, target label, and train/calibration/eval split |
| `events.csv` | Yes | User-campaign interaction records |
| `campaigns.csv` | No | Human-readable campaign metadata |

The external-data runner reads `users.csv` and `events.csv` directly:

```bash
iao-run-final --config configs/final.json --data-dir data/final --output-dir outputs/final_external
```
