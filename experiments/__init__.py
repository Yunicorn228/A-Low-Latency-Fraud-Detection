"""Experiment harnesses run after the baseline training pipeline.

Each module exposes a `run(...)` function that reuses trained-model artifacts
produced by `main.run_experiment` and emits one or more CSVs to the output dir.
No experiment in this package retrains models.
"""
