"""Thin Spark/Delta read-write helpers shared by Databricks jobs."""

from __future__ import annotations

import pandas as pd

from energywise.common.config import Settings


def spark():  # pragma: no cover - only available on Databricks / databricks-connect
    from pyspark.sql import SparkSession

    return SparkSession.builder.getOrCreate()


def to_spark_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Cast pandas string extension dtypes to object so Arrow conversion is predictable."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) and out[col].dtype != object:
            out[col] = out[col].astype(object)
    return out


def read_table(settings: Settings, name: str) -> pd.DataFrame:  # pragma: no cover
    return spark().table(settings.table(name)).toPandas()


def write_table(  # pragma: no cover
    settings: Settings,
    name: str,
    df: pd.DataFrame,
    *,
    mode: str = "overwrite",
    comment: str | None = None,
) -> None:
    writer = spark().createDataFrame(to_spark_safe(df)).write.format("delta").mode(mode)
    option = "overwriteSchema" if mode == "overwrite" else "mergeSchema"
    writer.option(option, "true").saveAsTable(settings.table(name))
    if comment:
        escaped = comment.replace("'", "\\'")
        spark().sql(f"COMMENT ON TABLE {settings.table(name)} IS '{escaped}'")
