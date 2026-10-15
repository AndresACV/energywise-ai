"""MLflow experiment tracking and Unity Catalog model registry helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from energywise.common.logging import get_logger

log = get_logger(__name__)


def configure_mlflow(experiment_name: str | None = None) -> str:
    """Point MLflow at the Databricks workspace tracking server and UC registry.

    On Databricks compute this uses ambient credentials; locally it uses
    DATABRICKS_CONFIG_PROFILE. Returns the experiment path.
    """
    import mlflow

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    if experiment_name is None:
        from databricks.sdk import WorkspaceClient

        user = WorkspaceClient().current_user.me().user_name
        experiment_name = f"/Users/{user}/energywise-ai"
    mlflow.set_experiment(experiment_name)
    return experiment_name


def log_frames(frames: dict[str, pd.DataFrame]) -> None:
    """Log DataFrames as CSV artifacts under `tables/`."""
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        for name, df in frames.items():
            path = Path(tmp) / f"{name}.csv"
            df.to_csv(path, index=False)
            mlflow.log_artifact(str(path), artifact_path="tables")


def log_torch_model(
    model,
    x_example: np.ndarray,
    *,
    name: str = "model",
    registered_model_name: str | None = None,
):
    """Log a torch model with an input/output signature; optionally register it in UC."""
    import mlflow
    import mlflow.pytorch
    import torch
    from mlflow.models import infer_signature

    with torch.no_grad():
        y = model(torch.from_numpy(x_example)).numpy()
    signature = infer_signature(x_example, y)
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    return mlflow.pytorch.log_model(
        model,
        name=name,
        signature=signature,
        input_example=x_example[:5],
        registered_model_name=registered_model_name,
    )
