"""Session-only presentation translations; never localize stored data identifiers."""

from __future__ import annotations

from datetime import date

import streamlit as st

LOCALE_KEY = "app_locale"
LANGUAGES = {"en": "English", "es": "Español"}
_MONTHS = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "es": ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"),
}


def locale() -> str:
    """Return a validated locale, including before the shell has initialized."""
    value = st.session_state.get(LOCALE_KEY, "en")
    return value if isinstance(value, str) and value in LANGUAGES else "en"


def render_selector() -> None:
    """Keep widget identity, option values and displayed options stable on reruns."""
    st.session_state[LOCALE_KEY] = locale()
    st.sidebar.selectbox(
        "Language / Idioma",
        tuple(LANGUAGES),
        key=LOCALE_KEY,
        format_func=LANGUAGES.get,
    )


def tr(english: str, spanish: str, **format_values: object) -> str:
    """Choose app-owned copy at render time, then interpolate untouched data values."""
    template = spanish if locale() == "es" else english
    return template.format(**format_values) if format_values else template


def month_label(value: date) -> str:
    """Format a datetime-like month without modifying process-global locale."""
    return f"{_MONTHS[locale()][value.month - 1]} {value.year}"


def config_error(detail: str) -> str:
    """Translate validated configuration messages without changing variable names."""
    if locale() == "es":
        detail = detail.replace(" is required", " es obligatorio")
        detail = detail.replace(" has an invalid format", " tiene un formato inválido")
        detail = detail.replace(
            " must be an integer between 1 and ", " debe ser un entero entre 1 y "
        )
    return tr(
        "EnergyWise is not configured correctly: {detail}.",
        "EnergyWise no está configurado correctamente: {detail}.",
        detail=detail,
    )


def sector_label(value: str) -> str:
    """Format stable sector IDs for widgets without changing filter values."""
    english = value.replace("_gwh", "").replace("_", "-").title()
    spanish = {
        "total_gwh": "Total",
        "residential_gwh": "Residencial",
        "non_residential_gwh": "No residencial",
    }
    return tr(english, spanish.get(value, english))
