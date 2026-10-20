"""Generate index.html for the EnergyWise explainer from the narration durations.

Scene timing follows the real voice-over length: each scene = lead-in + voice + tail.
Run: python tools/build_index.py  (reads tools/vo-durations.txt, writes index.html)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAD, TAIL, FINAL_HOLD = 0.35, 0.45, 2.2

DURATIONS = dict(
    line.split() for line in (ROOT / "tools/vo-durations.txt").read_text().split("\n") if line.strip()
)

# Display captions per scene (the spoken text uses phonetic spellings for the TTS).
CAPTIONS = {
    "s01": [
        "California consume casi 283 teravatios-hora de electricidad al año.",
        "¿Dónde va a crecer la demanda?",
        "¿Y dónde deben estar los equipos de servicio cuando algo falla?",
    ],
    "s02": [
        "El problema: los datos de cada región viven por separado,",
        "y no siempre se pueden centralizar.",
        "Y planificar solo con el pasado deja zonas enteras desatendidas.",
    ],
    "s03": [
        "EnergyWise AI es un prototipo de investigación en Databricks.",
        "Convierte datos reales de consumo en pronósticos,",
        "y esos pronósticos en mejores decisiones de servicio.",
    ],
    "s04": [
        "Así funciona, de punta a punta:",
        "datos reales, limpieza en capas, modelos federados,",
        "aprendizaje continuo, optimización del servicio",
        "y una app con un asistente de inteligencia artificial.",
    ],
    "s05": [
        "Todo empieza con el consumo mensual de la Comisión de Energía de California:",
        "58 condados, de 2008 a 2024,",
        "limpiados en capas bronce, plata y oro.",
    ],
    "s06": [
        "Aquí está la clave.",
        "Cinco regiones entrenan un mismo modelo con aprendizaje federado:",
        "solo viajan los pesos del modelo, nunca los datos.",
        "Y el modelo federado con ajuste local logra el menor error.",
    ],
    "s07": [
        "Después, un ciclo de aprendizaje continuo reentrena cada tres meses, con datos nuevos.",
        "De nueve candidatos, solo cuatro superaron al campeón y fueron promovidos.",
    ],
    "s08": [
        "Con esos pronósticos, un optimizador decide dónde abrir centros de servicio.",
        "En la simulación, el tiempo promedio de respuesta",
        "baja de 228 a 131 minutos.",
    ],
    "s09": [
        "Todo se explora en una app de seis páginas:",
        "el mapa, los pronósticos, el entrenamiento federado y la planificación.",
    ],
    "s10": [
        "Y con Genie, cualquiera pregunta en lenguaje natural.",
        "Responde con datos reales y muestra el SQL que usó.",
    ],
    "s11": ["EnergyWise AI: datos reales, aprendizaje federado", "y decisiones de servicio más rápidas."],
}

SCENES = list(CAPTIONS)
starts, durs = {}, {}
clock = 0.0
for sid in SCENES:
    vo = float(DURATIONS[sid])
    d = round(LEAD + vo + TAIL + (FINAL_HOLD if sid == "s11" else 0), 3)
    starts[sid], durs[sid] = round(clock, 3), d
    clock += d
TOTAL = round(clock, 3)


def spoken_weight(text: str) -> float:
    # Digits are spoken as long words ("doscientos veintiocho"), so weigh them up.
    return len(re.sub(r"\d+", "x" * 14, text))


def captions_html() -> str:
    out = []
    for sid in SCENES:
        vo = float(DURATIONS[sid])
        lines = CAPTIONS[sid]
        total = sum(spoken_weight(t) for t in lines)
        t = starts[sid] + LEAD
        for i, text in enumerate(lines):
            d = vo * spoken_weight(text) / total
            out.append(
                f'<div id="cap-{sid}-{i}" class="clip cap" data-start="{t:.3f}" '
                f'data-duration="{d:.3f}" data-track-index="6"><span>{text}</span></div>'
            )
            t += d
    return "\n      ".join(out)


def audio_html() -> str:
    return "\n      ".join(
        f'<audio id="vo-{sid}" src="assets/vo/{sid}.wav" data-start="{starts[sid] + LEAD:.3f}" '
        f'data-duration="{float(DURATIONS[sid]):.3f}" data-track-index="7" data-volume="1"></audio>'
        for sid in SCENES
    )


def scene_attrs(sid: str, track: int = 1) -> str:
    return f'data-start="{starts[sid]:.3f}" data-duration="{durs[sid]:.3f}" data-track-index="{track}"'


template = (ROOT / "tools/index.template.html").read_text(encoding="utf-8")
html = template
for sid in SCENES:
    html = html.replace(f"{{{{{sid}}}}}", scene_attrs(sid))
stepper_start = starts["s05"]
stepper_dur = starts["s11"] - starts["s05"]
html = (
    html.replace("{{TOTAL}}", f"{TOTAL:.3f}")
    .replace("{{STEPPER}}", f'data-start="{stepper_start:.3f}" data-duration="{stepper_dur:.3f}" data-track-index="5"')
    .replace("{{CAPTIONS}}", captions_html())
    .replace("{{AUDIO}}", audio_html())
    .replace("{{STARTS_JSON}}", json.dumps(starts))
)
(ROOT / "index.html").write_text(html, encoding="utf-8")
print(f"total {TOTAL:.2f}s", {k: (starts[k], durs[k]) for k in SCENES})
