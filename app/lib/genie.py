"""Databricks Genie conversation client with a deterministic fallback.

Genie answers by generating SQL over the curated Unity Catalog views of this project, so
answers come from actual analytical results. When no space is configured or Genie is
unavailable, `FALLBACK_ANSWERS` provides fixed, pre-written SQL for the example questions
(clearly labeled as fallback, never free-text generation). Waits, questions, result
tables and conversation history are bounded by the validated app settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd
from databricks.sdk import WorkspaceClient

from lib.data import _config, fq, query, settings
from lib.i18n import tr
from lib.settings import Settings

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Which region has the highest historical electricity consumption?",
    "Which regions are forecast to experience increased demand?",
    "How does the federated model compare with independently trained regional models?",
    "Which simulated service center configuration provides better coverage?",
    "What is the estimated improvement in response time under the proposed scenario?",
)


EXAMPLE_QUESTIONS_ES: tuple[str, ...] = (
    "¿Qué región tiene el mayor consumo histórico de electricidad?",
    "¿Qué regiones tienen un aumento previsto de demanda?",
    "¿Cómo se compara el modelo federado con los modelos regionales entrenados de forma "
    "independiente?",
    "¿Qué configuración simulada de centros de servicio ofrece mejor cobertura?",
    "¿Cuál es la mejora estimada del tiempo de respuesta en el escenario propuesto?",
)


def example_label(question: str) -> str:
    """Display translated built-ins while retaining their canonical query identity."""
    return tr(question, EXAMPLE_QUESTIONS_ES[EXAMPLE_QUESTIONS.index(question)])


def fallback_sql() -> dict[str, str]:
    return {
        EXAMPLE_QUESTIONS[0]: f"""
            SELECT region_label, ROUND(SUM(total_gwh) / 1000, 1) AS total_twh_2008_2024
            FROM {fq("v_county_consumption_annual")} GROUP BY region_label
            ORDER BY total_twh_2008_2024 DESC""",
        EXAMPLE_QUESTIONS[1]: f"""
            SELECT region_label, ROUND(SUM(last_12m_actual_gwh), 0) AS last_12m_actual_gwh,
                   ROUND(SUM(next_12m_forecast_gwh), 0) AS next_12m_forecast_gwh,
                   ROUND(100 * (SUM(next_12m_forecast_gwh) / SUM(last_12m_actual_gwh) - 1), 2)
                     AS pct_change
            FROM {fq("v_forecast_summary")} GROUP BY region_label ORDER BY pct_change DESC""",
        EXAMPLE_QUESTIONS[2]: f"""
            SELECT model_a, model_b, ROUND(mean_diff, 3) AS mean_smape_diff_pp,
                   ROUND(ci95_low, 3) AS ci95_low, ROUND(ci95_high, 3) AS ci95_high,
                   a_wins_counties, n_counties
            FROM {fq("gold_h1_comparison")} ORDER BY model_a, model_b""",
        EXAMPLE_QUESTIONS[3]: f"""
            SELECT * FROM {fq("v_scenario_comparison")}
            WHERE metric IN ('pct_within_threshold', 'n_underserved_counties',
                             'avg_response_min')""",
        EXAMPLE_QUESTIONS[4]: f"""
            SELECT metric, baseline_static, forecast_informed,
                   ROUND(forecast_informed - baseline_static, 1) AS change,
                   ROUND(100 * (forecast_informed / baseline_static - 1), 1) AS pct_change
            FROM {fq("v_scenario_comparison")}
            WHERE metric IN ('avg_response_min', 'p90_response_min')""",
    }


@dataclass
class GenieReply:
    text: str = ""
    sql: str | None = None
    table: pd.DataFrame | None = None
    conversation_id: str | None = None
    source: str = "genie"  # 'genie' | 'fallback'
    suggestions: list[str] = field(default_factory=list)
    service_error: bool = False
    shown_row_limit: int | None = None


def space_id() -> str | None:
    return settings().genie_space_id


def clean_question(question: str, cfg: Settings) -> str:
    question = question.strip()
    if not question:
        raise ValueError(tr("Question is empty", "La pregunta está vacía"))
    if len(question) > cfg.max_question_chars:
        raise ValueError(
            tr(
                "Questions are limited to {limit} characters",
                "Las preguntas tienen un límite de {limit} caracteres",
                limit=cfg.max_question_chars,
            )
        )
    return question


def bounded_history(history: list, item, limit: int) -> list:
    return [*history, item][-limit:]


def ask(
    question: str,
    conversation_id: str | None = None,
    cfg: Settings | None = None,
    client=None,
) -> GenieReply:
    """Ask Genie (continuing a conversation if given). Raises on Genie errors."""
    cfg = cfg or settings()
    sid = cfg.genie_space_id
    if not sid:
        raise RuntimeError("No Genie space configured (ENERGYWISE_GENIE_SPACE_ID is empty)")
    question = clean_question(question, cfg)
    api = client or WorkspaceClient(config=_config()).genie
    wait = timedelta(seconds=cfg.genie_timeout_s)
    if conversation_id:
        msg = api.create_message_and_wait(sid, conversation_id, question, timeout=wait)
    else:
        msg = api.start_conversation_and_wait(sid, question, timeout=wait)
    reply = GenieReply(conversation_id=msg.conversation_id)
    if msg.error:
        # Raw Genie errors can include internal details; show a generic message only.
        reply.service_error = True
    for att in msg.attachments or []:
        if att.text and att.text.content:
            reply.text += att.text.content
        if att.suggested_questions and att.suggested_questions.questions:
            reply.suggestions = list(att.suggested_questions.questions)
        if att.query:
            reply.sql = att.query.query
            if att.query.description:
                reply.text += ("\n\n" if reply.text else "") + att.query.description
            res = api.get_message_attachment_query_result(
                sid, msg.conversation_id, msg.message_id, att.attachment_id
            )
            sr = res.statement_response
            if sr and sr.result and sr.manifest and sr.manifest.schema:
                cols = [c.name for c in sr.manifest.schema.columns]
                rows = sr.result.data_array or []
                reply.table = pd.DataFrame(rows[: cfg.max_rows], columns=cols)
                if len(rows) > cfg.max_rows:
                    reply.shown_row_limit = cfg.max_rows
    return reply


def fallback(question: str) -> GenieReply | None:
    aliases = dict(zip(EXAMPLE_QUESTIONS_ES, EXAMPLE_QUESTIONS, strict=True))
    stmt = fallback_sql().get(aliases.get(question, question))
    if stmt is None:
        return None
    return GenieReply(
        text=tr(
            "Genie is unavailable, so this answer comes from a fixed, pre-written query "
            "over the curated Gold views.",
            "Genie no está disponible; esta respuesta proviene de una consulta fija "
            "predefinida sobre las vistas Gold preparadas.",
        ),
        sql=" ".join(stmt.split()),
        table=query(stmt),
        source="fallback",
    )


def reply_text(reply: GenieReply) -> str:
    """Render app-owned notices in the current locale; preserve service text."""
    if reply.source != "fallback":
        parts = []
        if reply.service_error:
            parts.append(
                tr(
                    "Genie could not answer this question. Try rephrasing it.",
                    "Genie no pudo responder esta pregunta. Intente reformularla.",
                )
            )
        if reply.text:
            parts.append(reply.text)
        if reply.shown_row_limit is not None:
            parts.append(
                tr(
                    "Showing only the first {limit} rows of the result.",
                    "Solo se muestran las primeras {limit} filas del resultado.",
                    limit=reply.shown_row_limit,
                )
            )
        return "\n\n".join(parts)
    if reply.sql:
        return tr(
            "Genie is unavailable, so this answer comes from a fixed, pre-written query "
            "over the curated Gold views.",
            "Genie no está disponible; esta respuesta proviene de una consulta fija "
            "predefinida sobre las vistas Gold preparadas.",
        )
    return tr(
        "Genie is unavailable, and fallback answers exist only for the example "
        "questions. No answer was generated.",
        "Genie no está disponible y solo existen respuestas alternativas para las "
        "preguntas de ejemplo. No se generó ninguna respuesta.",
    )
