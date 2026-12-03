import pandas as pd
from motor_reglas import MotorInferenciaClinico

COLUMNAS_FEATURES = [
    "fiebre",
    "edad",
    "presion_sistolica",
    "presion_diastolica",
    "bmi",
    "glucosa",
    "tos_seca",
]


def evaluar_hibrido(paciente: dict, modelo_ml, motor_reglas: MotorInferenciaClinico) -> dict:
    """
    Combina la probabilidad estadística del mejor modelo ML con la confianza simbólica del JSON.
    Aplica una salvaguarda clínica (override): toda regla de emergencia (>= 0.90) prevalece.
    """
    fila = {k: int(v) if k == "tos_seca" else v for k, v in paciente.items()}
    df_pac = pd.DataFrame([fila])[COLUMNAS_FEATURES]

    prob_ml = float(modelo_ml.predict_proba(df_pac)[0][1])
    res_json = motor_reglas.evaluar_paciente(paciente)
    conf_json = res_json["confianza_maxima"]

    # Ponderación híbrida: 60% modelo predictivo + 40% conocimiento experto
    score_combinado = 0.60 * prob_ml + 0.40 * conf_json

    if conf_json >= 0.90:
        score_final = max(score_combinado, conf_json)
        alerta = "CRÍTICO (Salvaguarda por Regla Experta + ML)"
    elif score_combinado >= 0.65:
        score_final = score_combinado
        alerta = "ALTO RIESGO (Fusión Híbrida)"
    elif score_combinado >= 0.35:
        score_final = score_combinado
        alerta = "RIESGO MODERADO (Observación)"
    else:
        score_final = score_combinado
        alerta = "BAJO RIESGO"

    return {
        "prob_ml": round(prob_ml, 4),
        "confianza_json": round(conf_json, 4),
        "score_hibrido": round(score_final, 4),
        "alerta_conjunta": alerta,
        "reglas_disparadas": [r["id"] for r in res_json["reglas_activadas"]],
        "diagnostico_simbolico": res_json["diagnostico_principal"],
    }
