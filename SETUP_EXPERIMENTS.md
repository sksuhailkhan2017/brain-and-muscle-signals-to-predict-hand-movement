# Experiment starter
Run from repository root with activated .venv. Install editable package first.

    python scripts/make_synthetic_features.py
    python -m pytest tests/test_experiment_splits.py tests/test_experiment_models.py -q
    python scripts/run_experiments.py --synthetic --smoke

Smoke tests use one fold per split; never report synthetic scores. Real run: put features.parquet in data/ (or change configs/experiments.yaml), then run python scripts/run_experiments.py and python scripts/make_figures.py. Full grid may be expensive. Confirm missing lead labels with teammate. Q2 uses LDA only for now. Random split uses pooled person 0. Final runtime optimization remains TODO. Do not commit synthetic outputs or parquet files. Configuration filename is separate to avoid overwriting teammate's future default.yaml.

## Covariance analysis

    python scripts/analyze_covariance.py --synthetic

For real data:

    python scripts/analyze_covariance.py
