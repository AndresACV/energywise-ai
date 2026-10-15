"""Databricks Genie conversation client with a deterministic fallback.

Genie answers by generating SQL over the curated Unity Catalog views of this project, so
answers come from actual analytical results. When no space is configured or Genie is
unavailable, `FALLBACK_ANSWERS` provides fixed, pre-written SQL for the example questions
(clearly labeled as fallback, never free-text generation).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd
from databricks.sdk import WorkspaceClient

from lib.data import _config, fq, query

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Which region has the highest historical electricity consumption?",
    "Which regions are forecast to experience increased demand?",
    "How does the federated model compare with independently trained regional models?",
    "Which simulated service center configuration provides better coverage?",
    "What is the estimated improvement in response time under the proposed scenario?",
)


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


def space_id() -> str | None:
    sid = os.environ.get("ENERGYWISE_GENIE_SPACE_ID", "").strip()
    return sid or None


def ask(question: str, conversation_id: str | None = None) -> GenieReply:
    """Ask Genie (continuing a conversation if given). Raises on Genie errors."""
    sid = space_id()
    if not sid:
        raise RuntimeError("No Genie space configured (ENERGYWISE_GENIE_SPACE_ID is empty)")
    w = WorkspaceClient(config=_config())
    if conversation_id:
        msg = w.genie.create_message_and_wait(sid, conversation_id, question)
    else:
        msg = w.genie.start_conversation_and_wait(sid, question)
    reply = GenieReply(conversation_id=msg.conversation_id)
    if msg.error:
        reply.text = f"Genie could not answer: {msg.error}"
    for att in msg.attachments or []:
        if att.text and att.text.content:
            reply.text += att.text.content
        if att.suggested_questions and att.suggested_questions.questions:
            reply.suggestions = list(att.suggested_questions.questions)
        if att.query:
            reply.sql = att.query.query
            if att.query.description:
                reply.text += ("\n\n" if reply.text else "") + att.query.description
            res = w.genie.get_message_attachment_query_result(
                sid, msg.conversation_id, msg.message_id, att.attachment_id
            )
            sr = res.statement_response
            if sr and sr.result and sr.manifest and sr.manifest.schema:
                cols = [c.name for c in sr.manifest.schema.columns]
                reply.table = pd.DataFrame(sr.result.data_array or [], columns=cols)
    return reply


def fallback(question: str) -> GenieReply | None:
    stmt = fallback_sql().get(question)
    if stmt is None:
        return None
    return GenieReply(
        text="Genie is unavailable, so this answer comes from a fixed, pre-written query "
        "over the curated Gold views.",
        sql=" ".join(stmt.split()),
        table=query(stmt),
        source="fallback",
    )
