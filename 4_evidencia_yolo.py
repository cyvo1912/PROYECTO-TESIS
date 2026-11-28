import os
import sys
import csv

import cv2
from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use("seaborn-v0_8-whitegrid")

# ============================================================
# SCRIPT 4 (v2) - EVIDENCIA YOLO (ZERO-SHOT, COCO) SOBRE LOS CLIPS
# ------------------------------------------------------------

NOMBRE_MODELO = sys.argv[1] if len(sys.argv) > 1 else "yolo11n"

MANIFIESTO_CLIPS = os.path.join("clips_vjepa", "manifiesto_clips.csv")
SALIDA_EVIDENCIA = os.path.join("clips_vjepa", f"evidencia_yolo_{NOMBRE_MODELO}.csv")
CARPETA_REPORTES = "reportes_yolo"              # igual que en la v1
if os.path.isdir(CARPETA_REPORTES) and os.listdir(CARPETA_REPORTES):
    print(f"[!] '{CARPETA_REPORTES}' ya tiene archivos (¿de la v1?). Se sobrescribiran los de igual nombre.")
    print("    Si son de la primera corrida, detén con Ctrl+C y muévelos antes a otra carpeta.\n")
os.makedirs(CARPETA_REPORTES, exist_ok=True)

FRAMES_MUESTREADOS_POR_CLIP = 5
UMBRAL_CONFIANZA = 0.25

CLASES_CELULAR = {"cell phone"}
CLASES_BEBIDA = {"bottle", "cup"}
CLASE_PERSONA = "person"

CAMPOS_CELULAR = ["celular_detectado", "frac_frames_con_celular", "conf_promedio",
                  "conf_max", "cx_promedio", "cy_promedio", "area_promedio"]
CAMPOS_EXTRA = ["bebida_detectada", "frac_frames_con_bebida", "bebida_conf_max",
                "personas_max", "personas_promedio"]
CAMPOS = ["clip_id", "sujeto", "clase", "aumentado"] + CAMPOS_CELULAR + CAMPOS_EXTRA

print(f"Modelo YOLO: {NOMBRE_MODELO}.pt  (zero-shot, COCO, conf={UMBRAL_CONFIANZA})")
modelo = YOLO(f"{NOMBRE_MODELO}.pt")


def leer_manifiesto(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def muestrear_posiciones(total_frames, n_muestras):
    if total_frames <= n_muestras:
        return list(range(total_frames))
    paso = total_frames / n_muestras
    return sorted(set(int(i * paso) for i in range(n_muestras)))


def detectar_en_clip(ruta_clip):
    cap = cv2.VideoCapture(ruta_clip)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    posiciones = muestrear_posiciones(total, FRAMES_MUESTREADOS_POR_CLIP)

    celular, bebida, personas = [], [], []
    for pos in posiciones:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok:
            continue

        resultado = modelo.predict(source=frame, conf=UMBRAL_CONFIANZA, verbose=False)[0]
        h, w = frame.shape[:2]
        n_personas = 0
        conf_bebida = 0.0

        for caja in resultado.boxes:
            nombre = modelo.names[int(caja.cls[0])]
            conf = float(caja.conf[0])
            if nombre in CLASES_CELULAR:
                x1, y1, x2, y2 = map(float, caja.xyxy[0])
                celular.append({
                    "frame_relativo": pos, "conf": conf,
                    "cx_norm": (x1 + x2) / 2 / w, "cy_norm": (y1 + y2) / 2 / h,
                    "area_norm": ((x2 - x1) * (y2 - y1)) / (w * h),
                })
            elif nombre in CLASES_BEBIDA:
                conf_bebida = max(conf_bebida, conf)
            elif nombre == CLASE_PERSONA:
                n_personas += 1

        bebida.append(conf_bebida)
        personas.append(n_personas)

    cap.release()
    return celular, bebida, personas, max(len(posiciones), 1)


def resumir_celular(detecciones, n_frames):
    if not detecciones:
        return {"celular_detectado": 0, "frac_frames_con_celular": 0.0, "conf_promedio": 0.0,
                "conf_max": 0.0, "cx_promedio": -1.0, "cy_promedio": -1.0, "area_promedio": 0.0}
    n_con = len(set(d["frame_relativo"] for d in detecciones))
    confs = [d["conf"] for d in detecciones]
    n = len(detecciones)
    return {
        "celular_detectado": 1,
        "frac_frames_con_celular": round(n_con / n_frames, 3),
        "conf_promedio": round(sum(confs) / n, 3),
        "conf_max": round(max(confs), 3),
        "cx_promedio": round(sum(d["cx_norm"] for d in detecciones) / n, 3),
        "cy_promedio": round(sum(d["cy_norm"] for d in detecciones) / n, 3),
        "area_promedio": round(sum(d["area_norm"] for d in detecciones) / n, 3),
    }


def resumir_extra(bebida, personas, n_frames):
    con_bebida = [c for c in bebida if c > 0]
    return {
        "bebida_detectada": 1 if con_bebida else 0,
        "frac_frames_con_bebida": round(len(con_bebida) / n_frames, 3),
        "bebida_conf_max": round(max(bebida), 3) if bebida else 0.0,
        "personas_max": max(personas) if personas else 0,
        "personas_promedio": round(sum(personas) / len(personas), 3) if personas else 0.0,
    }


if __name__ == "__main__":

    filas_manifiesto = leer_manifiesto(MANIFIESTO_CLIPS)

    filas_salida = []
    if os.path.exists(SALIDA_EVIDENCIA):
        filas_salida = leer_manifiesto(SALIDA_EVIDENCIA)
        print(f"Reanudando: {len(filas_salida)} clips ya tenian evidencia en {SALIDA_EVIDENCIA}")
    hechos = {f["clip_id"] for f in filas_salida}

    pendientes = [f for f in filas_manifiesto if f["clip_id"] not in hechos]
    print(f"Procesando {len(pendientes)} clips pendientes (de {len(filas_manifiesto)})...")

    for i, fila in enumerate(pendientes, 1):
        ruta_clip = fila["ruta"]
        if not os.path.exists(ruta_clip):
            print(f"  [!] No encontrado, se omite: {ruta_clip}")
            continue

        celular, bebida, personas, n_frames = detectar_en_clip(ruta_clip)
        filas_salida.append({
            "clip_id": fila["clip_id"], "sujeto": fila["sujeto"], "clase": fila["clase"],
            "aumentado": fila["aumentado"],
            **resumir_celular(celular, n_frames),
            **resumir_extra(bebida, personas, n_frames),
        })

        if i % 50 == 0 or i == len(pendientes):
            print(f"  {i}/{len(pendientes)} clips procesados")
            with open(SALIDA_EVIDENCIA, "w", newline="", encoding="utf-8") as f:   # guardado parcial
                escritor = csv.DictWriter(f, fieldnames=CAMPOS)
                escritor.writeheader()
                escritor.writerows(filas_salida)

    with open(SALIDA_EVIDENCIA, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS)
        escritor.writeheader()
        escritor.writerows(filas_salida)

    originales = [r for r in filas_salida if str(r["aumentado"]) != "True"]
    print("\n" + "=" * 60)
    print(f"RESUMEN DE EVIDENCIA YOLO ({NOMBRE_MODELO}, solo clips originales)")
    print("=" * 60)

    if not originales:
        print("  No se proceso ningun clip.")
        raise SystemExit(0)

    clases_ordenadas = sorted(set(r["clase"] for r in originales))
    resumen = []
    print(f"  {'clase':<24s}{'n':>6}{'celular':>10}{'bebida':>10}{'personas>=2':>14}")
    for clase in clases_ordenadas:
        sub = [r for r in originales if r["clase"] == clase]
        n = len(sub)
        p_cel = 100 * sum(int(r["celular_detectado"]) for r in sub) / n
        p_beb = 100 * sum(int(r["bebida_detectada"]) for r in sub) / n
        p_per = 100 * sum(1 for r in sub if float(r["personas_max"]) >= 2) / n
        print(f"  {clase:<24s}{n:>6}{p_cel:>9.1f}%{p_beb:>9.1f}%{p_per:>13.1f}%")
        resumen.append({"clase": clase, "n_clips": n, "pct_celular": round(p_cel, 1),
                        "pct_bebida": round(p_beb, 1), "pct_2_o_mas_personas": round(p_per, 1)})

    print("\n  Lectura: celular debe subir en phonecall_*/texting_*; bebida en drinking;")
    print("  personas>=2 en talking_to_passenger. Si no, esa evidencia no aporta en esta camara.")

    with open(os.path.join(CARPETA_REPORTES, "resumen_deteccion_por_clase.csv"), "w",
              newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(resumen[0].keys()))
        escritor.writeheader()
        escritor.writerows(resumen)

    with open(os.path.join(CARPETA_REPORTES, "resumen_deteccion_por_clase.txt"), "w", encoding="utf-8") as f:
        f.write(f"Modelo: {NOMBRE_MODELO}\nClips originales procesados: {len(originales)}\n\nPor clase:\n")
        for r in resumen:
            f.write(f"  {r['clase']:<24s}: n={r['n_clips']:>5} | celular {r['pct_celular']:>5.1f}% | "
                    f"bebida {r['pct_bebida']:>5.1f}% | 2+ personas {r['pct_2_o_mas_personas']:>5.1f}%\n")

    fig, ejes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for eje, (clave, titulo) in zip(ejes, [("pct_celular", "Celular detectado"),
                                           ("pct_bebida", "Botella / taza detectada"),
                                           ("pct_2_o_mas_personas", "2 o más personas")]):
        barras = eje.bar(clases_ordenadas, [r[clave] for r in resumen], color="#4C72B0")
        eje.bar_label(barras, fmt="%.0f%%", padding=2, fontsize=8)
        eje.set_title(titulo)
        eje.tick_params(axis="x", rotation=60)
    ejes[0].set_ylabel("% de clips")
    fig.suptitle(f"Evidencia de {NOMBRE_MODELO} (zero-shot) por clase", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_REPORTES, "deteccion_por_clase.png"), dpi=200)
    plt.close()

    print(f"\n  Reportes en : {CARPETA_REPORTES}/")
    print(f"  Evidencia en: {SALIDA_EVIDENCIA}")
