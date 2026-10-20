"""Translate the Spanish template's on-screen text to English (one-off, idempotent)."""

from pathlib import Path

P = Path(__file__).with_name("index.template.html")
t = P.read_text(encoding="utf-8")

# Mixed-markup sentences first.
for es, en in {
    "¿Dónde va a <em>crecer</em> la demanda?": "Where will demand <em>grow</em>?",
    "¿Dónde deben estar los <em>equipos</em>?": "Where should the <em>crews</em> be?",
    "Solo viajan los <em>pesos del modelo</em>. Los datos se quedan en cada región.":
        "Only the <em>model weights</em> travel. The data stays in each region.",
}.items():
    t = t.replace(es, en)

# Exact text nodes, written as >text< so short words never match inside longer ones.
NODES = {
    "la demanda?": "grow?",
    "(sMAPE, menor es mejor)": "(sMAPE, lower is better)",
    ". Los datos se quedan en cada región.": " travel. The data stays in each region.",
    "4 promovidos": "4 promoted",
    "6 páginas · preguntas en lenguaje natural": "6 pages · plain-language questions",
    "9 candidatos entrenados": "9 candidates trained",
    "Aprendizaje continuo": "Continuous learning",
    "Aprendizaje federado": "Federated learning",
    "Asistente Genie": "Genie assistant",
    "Bronce": "Bronze",
    "CEC · 58 condados · 2008-2024": "CEC · 58 counties · 2008-2024",
    "California · 2024 · datos reales CEC": "California · 2024 · real CEC data",
    "Campeón actual: v7": "Current champion: v7",
    "Campeón v1": "Champion v1",
    "Capas": "Layers",
    "Centralizado": "Centralized",
    "Comisión de Energía de California": "California Energy Commission",
    "Con pronósticos": "Forecast-informed",
    "Continuo": "Continuous",
    "Cómo funciona": "How it works",
    "Datos reales de consumo": "Real consumption data",
    "Datos reales": "Real data",
    "Datos regionales aislados": "Siloed regional data",
    "Datos": "Data",
    "De punta a punta": "End to end",
    "Decisiones más rápidas": "Faster decisions",
    "El problema": "The problem",
    "Entrenamiento federado": "Federated training",
    "Error de pronóstico ": "Forecast error ",
    "Estacional ingenuo": "Seasonal naive",
    "Estático": "Static",
    "Federado (FedAvg)": "Federated (FedAvg)",
    "Federado + ajuste local": "Federated + local fine-tune",
    "Federado": "Federated",
    "Flower · FedAvg · 5 regiones": "Flower · FedAvg · 5 regions",
    "Genie assistant · respuesta en vivo": "Genie assistant · live answer",
    "Incidentes atendidos en 90 min": "Incidents reached within 90 min",
    "La solución": "The solution",
    "Limpieza en capas": "Layered cleaning",
    "Local por región": "Local per region",
    "Mapa y overview": "Map and overview",
    "Modelo global": "Global model",
    "Modelos federados": "Federated models",
    "Optimización del servicio": "Service optimization",
    "Optimización": "Optimization",
    "Oro": "Gold",
    "Overview · consumo por condado": "Overview · consumption by county",
    "Plan estático · simulación": "Static plan · simulation",
    "Plan estático: 228 min → con pronósticos: 131 min": "Static plan: 228 min → forecast-informed: 131 min",
    "Planificación del servicio": "Service planning",
    "Plata": "Silver",
    "Pronósticos": "Forecasts",
    "Prototipo de investigación en Databricks": "Research prototype on Databricks",
    "Prototipo de investigación · Databricks · operaciones simuladas con datos sintéticos": "Research prototype · Databricks · operations simulated with synthetic data",
    "Respuesta con datos reales": "Answer from real data",
    "SQL generado": "Generated SQL",
    "Simulación con datos operativos sintéticos": "Simulation with synthetic operational data",
    "Solo viajan los ": "Only the ",
    "Tiempo promedio de respuesta": "Average response time",
    "Un modelo nuevo solo entra si mejora": "A new model ships only if it's better",
    "Ventana de prueba · 58 condados": "Test window · 58 counties",
    "bronce · plata · oro": "bronze · silver · gold",
    "centros de servicio (simulado)": "service centers (simulated)",
    "condados desatendidos al planificar solo con el pasado": "underserved counties when planning only from the past",
    "condados": "counties",
    "crecer": "Where",
    "de electricidad consumidos en un año": "of electricity used in one year",
    "equipos": "crews",
    "pesos del modelo": "model weights",
    "reentrena y promueve": "retrains and promotes",
    "registros mensuales": "monthly records",
    "¿Dónde deben estar los ": "Where should the ",
    "¿Dónde va a ": "",
    "¿Un solo lugar para todos los datos?": "One place for all the data?",
    "– 2024 · mensual": "– 2024 · monthly",
    "→ Mejores decisiones de servicio": "→ Better service decisions",
    "→ Pronósticos por condado": "→ County-level forecasts",
}
for es, en in sorted(NODES.items(), key=lambda kv: -len(kv[0])):
    t = t.replace(f">{es}<", f">{en}<")

# Question layout: "Where will demand <em>grow</em>?" / "Where should the <em>crews</em> be?"
t = t.replace('<em>Where</em> grow?', 'Where will demand <em>grow</em>?')
t = t.replace('Where should the <em>crews</em>?', 'Where should the <em>crews</em> be?')

# Script strings.
for es, en in {
    '"dic 22", "mar 23", "jun 23", "sep 23", "dic 23", "mar 24", "jun 24", "sep 24", "dic 24"':
        '"Dec 22", "Mar 23", "Jun 23", "Sep 23", "Dec 23", "Mar 24", "Jun 24", "Sep 24", "Dec 24"',
    '"★ promovido " + promoted[i] : "rechazado"': '"★ promoted " + promoted[i] : "rejected"',
    '"Campeón " + promoted[latest]': '"Champion " + promoted[latest]',
    '<html lang="es">': '<html lang="en">',
}.items():
    assert es in t, es
    t = t.replace(es, en)

P.write_text(t, encoding="utf-8")
left = [w for w in ("ción", "¿", "Campeón", "promovido", "datos", "región") if w in t]
print("remaining Spanish markers:", left)
