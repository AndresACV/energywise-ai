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

# Display captions per scene (English narration).
CAPTIONS = {
    "s01": [
        "California uses almost 283 terawatt-hours of electricity a year.",
        "Where will demand grow?",
        "And where should service crews be when something fails?",
    ],
    "s02": [
        "The problem: each region's data lives on its own,",
        "and it can't always be centralized.",
        "And planning only from the past leaves entire areas underserved.",
    ],
    "s03": [
        "EnergyWise AI is a research prototype on Databricks.",
        "It turns real consumption data into forecasts,",
        "and those forecasts into better service decisions.",
    ],
    "s04": [
        "Here's how it works, end to end:",
        "real data, layered cleaning, federated models,",
        "continuous learning, service optimization,",
        "and an app with an AI assistant.",
    ],
    "s05": [
        "It all starts with monthly consumption from the California Energy Commission:",
        "58 counties, from 2008 to 2024,",
        "cleaned into bronze, silver, and gold layers.",
    ],
    "s06": [
        "Here's the key.",
        "Five regions train one shared model with federated learning:",
        "only the model weights travel, never the data.",
        "And the federated model with local fine-tuning has the lowest error.",
    ],
    "s07": [
        "Next, a continuous learning loop retrains every three months with new data.",
        "Of nine candidates, only four beat the champion and were promoted.",
    ],
    "s08": [
        "With those forecasts, an optimizer decides where to open service centers.",
        "In the simulation, average response time",
        "drops from 228 to 131 minutes.",
    ],
    "s09": [
        "Everything can be explored in a six-page app:",
        "the map, the forecasts, federated training, and planning.",
    ],
    "s10": [
        "And with Genie, anyone can ask questions in plain language.",
        "It answers with real data, and shows the SQL it used.",
    ],
    "s11": ["EnergyWise AI: real data, federated learning,", "and faster service decisions."],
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
