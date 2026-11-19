"""Render recorded live audit acknowledgements separately from historical replay."""

from __future__ import annotations

from math import isfinite
from numbers import Real

import pandas as pd
import streamlit as st

from lib.data import latest_live_acknowledgement
from lib.i18n import month_label, tr

SCORES = ("candidate_mae_gwh", "reference_mae_gwh", "candidate_smape_pct", "reference_smape_pct")


def render() -> None:
    st.subheader(tr("New data", "Datos nuevos"))
    st.caption(
        tr(
            (
                "Audit-only evaluation of genuinely new CEC releases. This does not promote the "
                "candidate or change the served champion. Failed attempts are not "
                "recorded in this "
                "success ledger; the last acknowledgement is not current job health."
            ),
            (
                "Evaluación solo de auditoría de publicaciones CEC genuinamente "
                "nuevas. No promueve al "
                "candidato ni cambia el modelo campeón en servicio. Los intentos fallidos no se "
                "registran en este historial de éxitos; el último registro no indica "
                "el estado actual "
                "del trabajo."
            ),
        )
    )
    try:
        frame = latest_live_acknowledgement()
    except Exception:  # scoped to this optional read; never expose credentials or raw errors
        st.info(
            tr(
                "Live results unavailable. Check table availability and app read access.",
                (
                    "Resultados en vivo no disponibles. Verifique la disponibilidad de la"
                    " tabla y el acceso"
                    " de lectura de la aplicación."
                ),
            )
        )
        return
    if frame.empty:
        st.info(
            tr(
                "No live acknowledgement has been recorded yet.",
                "Aún no se ha registrado ninguna confirmación de datos en vivo.",
            )
        )
        return
    row = frame.iloc[0]
    try:
        cutoff = pd.Timestamp(row["watermark"])
        if pd.isna(cutoff):
            raise ValueError("Missing cutoff")
        st.markdown(
            tr(
                "**Acknowledged data cutoff:** {cutoff}",
                "**Fecha de corte de datos confirmados:** {cutoff}",
                cutoff=month_label(cutoff),
            )
        )
        completed = pd.to_datetime(row.get("completed_at_utc"), errors="coerce")
        if pd.notna(completed):
            st.caption(
                tr(
                    "Last recorded acknowledgement: {completed} UTC",
                    "Última confirmación registrada: {completed} UTC",
                    completed=completed,
                )
            )
        if row.get("status") == "bootstrap":
            st.info(
                tr(
                    "Bootstrap: initial data cutoff recorded without fitting or scoring a model.",
                    "Inicialización: se registró la fecha de corte inicial sin ajustar ni"
                    " evaluar un modelo.",
                )
            )
            return
        if not all(name in row for name in (*SCORES, "n_obs")):
            st.info(
                tr(
                    "This acknowledgement predates stored metrics. No scores are reconstructed.",
                    "Esta confirmación es anterior al almacenamiento de métricas. No se "
                    "reconstruyen resultados.",
                )
            )
            return
        scores = [row[name] for name in SCORES]
        n = row["n_obs"]
        prior, end = pd.Timestamp(row["prior_watermark"]), pd.Timestamp(row["test_end"])
        first = prior + pd.offsets.MonthBegin(1)
        months = len(pd.date_range(first, end, freq="MS"))
        if (
            row.get("status") != "eligible"
            or end != cutoff
            or months <= 0
            or any(
                isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0
                for v in [*scores, n]
            )
            or n != months * 58
            or max(scores[2:]) > 200
            or not isinstance(row.get("mlflow_run_id"), str)
            or not row.mlflow_run_id.strip()
        ):
            raise ValueError("Invalid recorded summary")
    except (KeyError, TypeError, ValueError, OverflowError):
        st.info(
            tr(
                "Recorded live metrics are unavailable or incomplete; no scores are shown.",
                "Las métricas en vivo registradas no están disponibles o están "
                "incompletas; no se muestran resultados.",
            )
        )
        return
    st.markdown(
        tr(
            "**Shared evaluation window:** {first} – {end}; {n:,} county-month observations "
            "across 58 counties. Rolling one-step evaluation.",
            "**Ventana de evaluación compartida:** {first} – {end}; {n:,} observaciones "
            "condado-mes en 58 condados. Evaluación móvil de un paso.",
            first=month_label(first),
            end=month_label(end),
            n=int(n),
        )
    )
    st.caption(
        tr(
            (
                "The seasonal reference repeats the same month last year. Lower is "
                "better for both MAE "
                "(average absolute error in GWh) and sMAPE (symmetric percentage "
                "error). Both models "
                "use the same observations; these scores are not future guarantees."
            ),
            (
                "La referencia estacional repite el mismo mes del año anterior. Un "
                "valor menor es mejor"
                " tanto para MAE (error absoluto promedio en GWh) como para sMAPE "
                "(error porcentual "
                "simétrico). Ambos modelos usan las mismas observaciones; estos "
                "resultados no son "
                "garantías futuras."
            ),
        )
    )
    columns = st.columns(4)
    for column, label, value, unit in zip(
        columns,
        (
            tr("Candidate MAE", "MAE del candidato"),
            tr("Seasonal reference MAE", "MAE de referencia estacional"),
            tr("Candidate sMAPE", "sMAPE del candidato"),
            tr("Seasonal reference sMAPE", "sMAPE de referencia estacional"),
        ),
        scores,
        (" GWh", " GWh", "%", "%"),
        strict=True,
    ):
        column.metric(label, f"{value:.2f}{unit}")
    st.caption(
        tr(
            "MLflow audit run: {run_id}",
            "Ejecución de auditoría MLflow: {run_id}",
            run_id=row.mlflow_run_id,
        )
    )
