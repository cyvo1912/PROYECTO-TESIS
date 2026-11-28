"""
config_sesiones.py (v2)  -  FUENTE UNICA DE VERDAD
"""
import json
import os
from pathlib import Path

RAIZ = Path(os.environ.get("DMD_RAIZ", r"D:\CODIGO SEMINARIO II"))

# sujeto -> carpeta del paquete descargado de DMD
SUJETOS = {
    "gB_6":  "dmd-dataset-distraction-gB-6",
    "gB_7":  "dmd-dataset-distraction-gB-7",
    "gB_9":  "dmd-dataset-distraction-gB-9",
    "gE_28": "dmd-dataset-distraction-gE-28",
    "gE_29": "dmd-dataset-distraction-gE-29",
    "gA_1":  "dmd-dataset-distraction-gA-1",
    "gA_5":  "dmd-dataset-distraction-gA-5",
    "gC_13": "dmd-dataset-distraction-gC-13",
    "gZ_37": "dmd-dataset-distraction-gZ-37",
    "gZ_36": "dmd-dataset-distraction-gZ-36",
    "gZ_33": "dmd-dataset-distraction-gZ-33",
    "gF_23": "dmd-dataset-distraction-gF-23",
    "gC_14": "dmd-dataset-distraction-gC-14",
    "gB_10": ("dmd-dataset-distraction-gB-10", "dmd-dataset-rgb_ir-gB-10"),
}

EQUIVALENCIA_ANTERIOR = {
    "GRABACION 1": "gB_6_s2",  "GRABACION 2": "gB_7_s2",  "GRABACION 3": "gB_9_s2",
    "GRABACION 4": "gE_28_s2", "GRABACION 5": "gE_29_s2", "GRABACION 6": "gA_1_s2",
    "GRABACION 7": "gA_5_s2",  "GRABACION 8": "gC_13_s2", "GRABACION 9": "gZ_37_s2",
    "GRABACION 10": "gZ_36_s2", "GRABACION 11": "gZ_33_s2", "GRABACION 12": "gF_23_s2",
    "GRABACION 13": "gC_14_s2", "GRABACION 14": "gB_10_s2",
}

FIJAR = {
    ("gZ_33", "s2"): "gZ_33_s2_2019-04-08T09;59;25+02;00",
    ("gF_23", "s2"): "gF_23_s2_2019-03-04T16;09;26+01;00",
}

SUFIJO_JSON = "_rgb_ann_distraction.json"
SUFIJO_VIDEO = "_rgb_body.mp4"

CARPETA_CLASE = {
    "driver_actions/phonecall_left":        "phonecall_left",
    "driver_actions/phonecall_right":       "phonecall_right",
    "driver_actions/texting_left":          "texting_left",
    "driver_actions/texting_right":         "texting_right",
    "driver_actions/safe_drive":            "safe_drive",
    "driver_actions/hair_and_makeup":       "hair_and_makeup",
    "driver_actions/reach_side":            "reach_side",
    "driver_actions/drinking":              "drinking",
    "driver_actions/radio":                 "radio",
    "driver_actions/talking_to_passenger":  "talking_to_passenger",
}

_BASE = ["phonecall_left", "phonecall_right", "texting_left", "texting_right", "safe_drive"]

EXPERIMENTOS = {
    "principal": {
        "sesiones": ("s2",),
        "setup": None,                       # None = sin filtrar por setup
        "clases": _BASE + ["hair_and_makeup", "reach_side"],
    },
    "ampliado_total": {
        "sesiones": ("s2", "s1"),
        "setup": None,
        "clases": _BASE + ["hair_and_makeup", "reach_side",
                           "drinking", "radio", "talking_to_passenger"],
    },
    "ampliado": {
        "sesiones": ("s2", "s1"),
        "setup": "Car Stopped",
        "clases": _BASE + ["hair_and_makeup", "reach_side",
                           "drinking", "radio", "talking_to_passenger"],
    },
}


def leer_contexto(ruta_json):
    with open(ruta_json, "r", encoding="utf-8") as f:
        data = json.load(f)["openlabel"]
    setups, climas = set(), set()
    for c in data.get("contexts", {}).values():
        for t in c.get("context_data", {}).get("text", []):
            if t["name"] == "setup":
                setups.add(t["val"])
            elif t["name"] == "weather":
                climas.add(t["val"])
    shift = data.get("streams", {}).get("body_camera", {}).get(
        "stream_properties", {}).get("sync", {}).get("frame_shift")
    return {
        "setup": "/".join(sorted(setups)) or "?",     # "A/B" si la toma mezcla ambientes
        "clima": "/".join(sorted(climas)) or "?",
        "frame_shift": shift,
    }


def sesiones_listas(sesiones=("s2",), verbose=True):
    resultado = []
    for sujeto, carpeta in SUJETOS.items():
        nombres = (carpeta,) if isinstance(carpeta, str) else tuple(carpeta)
        base = next((RAIZ / n for n in nombres if (RAIZ / n).exists()), RAIZ / nombres[0])
        for ses in sesiones:
            fijado = FIJAR.get((sujeto, ses))
            patron = f"{fijado}*{SUFIJO_JSON}" if fijado else f"{sujeto}_{ses}_*{SUFIJO_JSON}"
            candidatos = sorted(base.rglob(patron))
            if not candidatos:
                if verbose:
                    print(f"  [aviso] {sujeto} {ses}: no hay JSON en {base}")
                continue
            if fijado is not None:
                candidatos = candidatos[:1]          # s2 originales: una sola toma
            multiples = len(candidatos) > 1
            if multiples and verbose:
                print(f"  [tomas] {sujeto} {ses}: {len(candidatos)} tomas distintas, se usan todas "
                      f"(sufijos _t1, _t2, ...)")
            for i, ruta_json in enumerate(candidatos, start=1):
                video = ruta_json.with_name(ruta_json.name.replace(SUFIJO_JSON, SUFIJO_VIDEO))
                ctx = leer_contexto(ruta_json)
                resultado.append({
                    "sujeto": sujeto,
                    "sesion": ses,
                    "grabacion": f"{sujeto}_{ses}_t{i}" if multiples else f"{sujeto}_{ses}",
                    "json": str(ruta_json),
                    "video": str(video) if video.exists() else None,
                    **ctx,
                })
    return resultado


def _cumple(s, exp):
    return s["sesion"] in exp["sesiones"] and (exp["setup"] is None or s["setup"] == exp["setup"])


def sesiones_experimento(nombre, verbose=True):
    """Grabaciones que entran en un experimento (filtro por sesion y setup)."""
    exp = EXPERIMENTOS[nombre]
    return [s for s in sesiones_listas(exp["sesiones"], verbose=verbose) if _cumple(s, exp)]


def sesiones_union(verbose=True):
    todas = sesiones_listas(("s2", "s1"), verbose=verbose)
    return [s for s in todas if any(_cumple(s, e) for e in EXPERIMENTOS.values())]


def filtrar_manifiesto(filas, nombre):
    exp = EXPERIMENTOS[nombre]
    return [f for f in filas
            if f["sesion"] in exp["sesiones"]
            and (exp["setup"] is None or f["setup"] == exp["setup"])
            and f["clase"] in exp["clases"]]


if __name__ == "__main__":
    for nombre, exp in EXPERIMENTOS.items():
        lista = sesiones_experimento(nombre, verbose=False)
        print(f"\nExperimento '{nombre}': {len(lista)} grabaciones, "
              f"{len({s['sujeto'] for s in lista})} sujetos, {len(exp['clases'])} clases")
    union = sesiones_union(verbose=False)
    print(f"\nUnion a extraer: {len(union)} grabaciones")
    print("\nSin video de cuerpo:", [s["grabacion"] for s in union if s["video"] is None] or "ninguna")
    print("\nGrabaciones con mas de un setup dentro de la toma:",
          [s["grabacion"] for s in union if "/" in s["setup"]] or "ninguna")
    