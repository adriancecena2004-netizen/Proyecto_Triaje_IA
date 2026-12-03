import json
import operator
from pathlib import Path
from typing import Any, Dict, List

# Lista blanca con los 7 nombres exactos de columnas permitidos en el dataset clínico
VARIABLES_PERMITIDAS = {
    "fiebre",
    "edad",
    "presion_sistolica",
    "presion_diastolica",
    "bmi",
    "glucosa",
    "tos_seca",
}

# Diccionario de operadores seguros: reemplaza a eval() para evitar ejecución arbitraria de código
OPERADORES_SEGUROS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


class MotorInferenciaClinico:
    """Motor de encadenamiento hacia adelante basado en reglas externas JSON con manejo de incertidumbre."""

    def __init__(self, ruta_json: str = "reglas_experto.json"):
        self.ruta_json = Path(ruta_json)
        self.reglas = self._cargar_y_validar()

    def _cargar_y_validar(self) -> List[Dict[str, Any]]:
        """Carga el archivo JSON y valida sintaxis, mínimo de reglas, rango [0, 1] y nombres de variables."""
        with self.ruta_json.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)

        reglas = datos.get("reglas", [])
        if len(reglas) < 8:
            raise ValueError("La base de conocimiento debe incluir al menos 8 reglas clínicas.")

        for regla in reglas:
            confianza = regla.get("confianza", -1)
            if not isinstance(confianza, (int, float)) or not (0.0 <= confianza <= 1.0):
                raise ValueError(f"Confianza fuera de [0.0, 1.0] en la regla {regla.get('id')}.")

            for cond in regla.get("condiciones", []):
                if cond["variable"] not in VARIABLES_PERMITIDAS:
                    raise ValueError(f"Variable no permitida '{cond['variable']}' en {regla['id']}.")
                if cond["operador"] not in OPERADORES_SEGUROS:
                    raise ValueError(f"Operador no soportado '{cond['operador']}' en {regla['id']}.")

        return reglas

    def evaluar_paciente(self, paciente: Dict[str, Any]) -> Dict[str, Any]:
        """Evalúa los signos vitales de un paciente y ordena las reglas disparadas de mayor a menor confianza."""
        faltantes = VARIABLES_PERMITIDAS - set(paciente.keys())
        if faltantes:
            raise KeyError(f"Faltan variables obligatorias del paciente: {faltantes}")

        activadas = []
        for regla in self.reglas:
            cumple_todas = True
            for cond in regla["condiciones"]:
                valor_pac = paciente[cond["variable"]]
                # Normalizamos tos_seca por si proviene de un CSV/DataFrame como 0 o 1
                if cond["variable"] == "tos_seca":
                    valor_pac = bool(valor_pac)

                funcion_op = OPERADORES_SEGUROS[cond["operador"]]
                if not funcion_op(valor_pac, cond["valor"]):
                    cumple_todas = False
                    break

            if cumple_todas:
                activadas.append({
                    "id": regla["id"],
                    "conclusion": regla["conclusion"],
                    "descripcion": regla["descripcion"],
                    "confianza": float(regla["confianza"]),
                })

        # Priorizamos las conclusiones más confiables en primer lugar
        activadas.sort(key=lambda r: r["confianza"], reverse=True)
        confianza_max = activadas[0]["confianza"] if activadas else 0.0
        diagnostico_top = activadas[0]["conclusion"] if activadas else "sin_alerta_simbolica"

        return {
            "reglas_activadas": activadas,
            "total_activadas": len(activadas),
            "confianza_maxima": confianza_max,
            "diagnostico_principal": diagnostico_top,
        }
