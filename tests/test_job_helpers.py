import pandas as pd

from energywise.jobs.spark_io import to_spark_safe as _to_spark_safe


def test_to_spark_safe_casts_string_extension_dtypes_only():
    df = pd.DataFrame({"s": pd.array(["a", "b"], dtype="string"), "x": [1.0, 2.0]})
    out = _to_spark_safe(df)
    assert out["s"].dtype == object
    assert out["x"].dtype == "float64"
    assert df["s"].dtype == "string"  # input not mutated
