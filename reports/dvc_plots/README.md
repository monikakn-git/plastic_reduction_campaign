# DVC YOLO training-history plots

These small CSVs normalize selected columns from existing Ultralytics `results.csv` artifacts. They contain no images, labels, checkpoints, or newly trained metrics.

| Plot series file | Model/run | Original source | Epochs | Dataset/split provenance |
|---|---|---|---:|---|
| `training_history/yolo11n_plitterstreet.csv` | YOLO11n, MLflow run `5dab3164f43d4bae9070e87daa2f24c7` | `mlruns/2/5dab3164f43d4bae9070e87daa2f24c7/artifacts/training_source/results.csv` | 10 | Existing args record `/content/plitterstreet_yolo/data.yaml`, `split: val`; user confirmed this is the same dataset and split as DVC V1. |
| `training_history/yolov8n_plitterstreet.csv` | YOLOv8n, MLflow run `6db5021db93b4b4c9904617afa425d1f` | `mlruns/2/6db5021db93b4b4c9904617afa425d1f/artifacts/training_source/results.csv` | 10 | Existing args record `/content/plitterstreet_yolo/data.yaml`, `split: val`; user confirmed this is the same dataset and split as DVC V1. |
| `training_history/yolo26s_v1.csv` | YOLO26s V1 candidate, MLflow run `0ec5a2b606da4416a25304473e8c302d` | `mlruns/7/0ec5a2b606da4416a25304473e8c302d/artifacts/training/results.csv` | 10 | Existing args record `artifacts/datasets/processed/data.yaml`, `split: val`. |

The `precision`, `recall`, `map50`, and `map50_95` columns are per-epoch **validation** metrics written during training. Loss columns retain their train/validation distinction. They are not the independent held-out test results in `reports/*_test_evaluation.json`.

Regenerate these snapshots from the source MLflow artifacts with:

```powershell
.\venv\Scripts\python.exe scripts\prepare_dvc_training_plots.py
```

`dvc.yaml` defines eight named plots and overlays one line per model for each requested metric. The snapshots are only a few kilobytes combined. They are ordinary, Git-trackable plot data so DVC can render them from the workspace and compare them across Git revisions after those revisions are committed. They are not DVC experiment outputs. `dvc exp list` currently returns no DVC experiments; therefore the VS Code Plots Dashboard can show the three-model overlay now, but it cannot list these historical MLflow runs as selectable DVC experiments. A future training run would need to be launched as a DVC experiment to appear in that experiment table.
