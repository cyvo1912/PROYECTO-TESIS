import os
import csv
import json
import random

import cv2

from config_sesiones import sesiones_union, CARPETA_CLASE

# ============================================================
# SCRIPT 2 (SEMINARIO II) - EXTRACCION DE CLIPS PARA V-JEPA 2.1  (v2)
# ============================================================

SESIONES = sesiones_union()
CLASES_RELEVANTES = set(CARPETA_CLASE.keys())

LONGITUD_CLIP = 64
IMG_SIZE = 384
FPS_SALIDA = 30
MAX_CLIPS_POR_INTERVALO = 3
MIN_FRACCION_REAL = 0.5
UMBRAL_BLUR = 100

SEMILLA = 42
random.seed(SEMILLA)

OUTPUT_DIR = "clips_vjepa"
MANIFIESTO_PATH = os.path.join(OUTPUT_DIR, "manifiesto_clips.csv")

CAMPOS_MANIFIESTO = [
    "clip_id", "sujeto", "grabacion", "sesion", "setup", "clima", "frame_shift",
    "clase", "ruta", "frame_inicio", "frame_fin", "n_frames_reales", "con_padding", "aumentado",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for carpeta in set(CARPETA_CLASE.values()):
    os.makedirs(os.path.join(OUTPUT_DIR, carpeta), exist_ok=True)



def es_borroso(frame, umbral=UMBRAL_BLUR):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gris, cv2.CV_64F).var() < umbral


def calidad_ventana(cap, inicio, fin):
    puntos = sorted(set([inicio, (inicio + fin) // 2, fin]))
    borrosos = 0
    for punto in puntos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, punto)
        ok, frame = cap.read()
        if ok and es_borroso(frame):
            borrosos += 1
    return borrosos < len(puntos)


def generar_ventanas(inicio, fin):
    total = fin - inicio + 1

    if total < LONGITUD_CLIP * MIN_FRACCION_REAL:
        return [] 

    if total < LONGITUD_CLIP:
        return [(inicio, fin, True)]

    n_disponibles = total // LONGITUD_CLIP
    n_ventanas = min(n_disponibles, MAX_CLIPS_POR_INTERVALO)

    if n_ventanas == n_disponibles:
        inicios = [inicio + i * LONGITUD_CLIP for i in range(n_ventanas)]
    else:
        paso = (total - LONGITUD_CLIP) / max(n_ventanas - 1, 1) if n_ventanas > 1 else 0
        inicios = [int(inicio + i * paso) for i in range(n_ventanas)]

    return [(ini, ini + LONGITUD_CLIP - 1, False) for ini in inicios]


def extraer_clip(cap, inicio, fin, requiere_padding):
    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    frames = []
    for _ in range(fin - inicio + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))

    if not frames:
        return None

    while requiere_padding and len(frames) < LONGITUD_CLIP:
        frames.append(frames[-1].copy())

    return frames


def guardar_clip_mp4(frames, ruta_salida, fps=FPS_SALIDA):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(ruta_salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def contar_frames(ruta):
    cap = cv2.VideoCapture(ruta)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def aumentar_clip(frames):
    alpha = random.uniform(1.05, 1.25)
    beta = random.uniform(15, 35)
    angulo = random.uniform(-10, 10)

    h, w = frames[0].shape[:2]
    matriz = cv2.getRotationMatrix2D((w // 2, h // 2), angulo, 1.0)

    aumentados = []
    for f in frames:
        f2 = cv2.convertScaleAbs(f, alpha=alpha, beta=beta)
        f2 = cv2.warpAffine(f2, matriz, (w, h))
        aumentados.append(f2)
    return aumentados



filas_manifiesto = []
contador_por_clase = {c: 0 for c in CARPETA_CLASE.values()}
descartados_blur = 0
descartados_corto = 0
reutilizados = 0
nuevos = 0

for sesion in SESIONES:

    grabacion = sesion["grabacion"]
    ruta_json = sesion["json"]
    ruta_video = sesion["video"]

    print("=" * 60)
    print(f"GRABACION: {grabacion}  (sujeto {sesion['sujeto']}, {sesion['sesion']}, "
          f"{sesion['setup']}, {sesion['clima']}, frame_shift={sesion['frame_shift']})")
    print("=" * 60)

    if not os.path.exists(ruta_json):
        print("  [ERROR] JSON no encontrado, se omite.")
        continue
    if not ruta_video or not os.path.exists(ruta_video):
        print(f"  [ERROR] Video no encontrado: {ruta_video}")
        continue

    with open(ruta_json, "r", encoding="utf-8") as archivo:
        data = json.load(archivo)

    acciones = data["openlabel"]["actions"]
    cap = cv2.VideoCapture(ruta_video)

    clips_sesion = 0

    for accion_info in acciones.values():

        tipo = accion_info.get("type")
        if tipo not in CLASES_RELEVANTES:
            continue

        carpeta_clase = CARPETA_CLASE[tipo]
        intervalos = accion_info.get("frame_intervals", [])

        for intervalo in intervalos:

            inicio, fin = intervalo["frame_start"], intervalo["frame_end"]
            ventanas = generar_ventanas(inicio, fin)

            if not ventanas:
                descartados_corto += 1
                continue

            for (v_inicio, v_fin, requiere_padding) in ventanas:

                clip_id = f"{grabacion}_{carpeta_clase}_{v_inicio}"
                clip_id_aug = f"{clip_id}_aug"
                ruta_clip = os.path.join(OUTPUT_DIR, carpeta_clase, f"{clip_id}.mp4")
                ruta_clip_aug = os.path.join(OUTPUT_DIR, carpeta_clase, f"{clip_id_aug}.mp4")

                if os.path.exists(ruta_clip) and os.path.exists(ruta_clip_aug):
                    n_reales = contar_frames(ruta_clip)       # reutilizar: no se reescribe
                    reutilizados += 1
                else:
                    if not calidad_ventana(cap, v_inicio, v_fin):
                        descartados_blur += 1
                        continue

                    frames = extraer_clip(cap, v_inicio, v_fin, requiere_padding)
                    if frames is None:
                        continue

                    guardar_clip_mp4(frames, ruta_clip)
                    # Variante aumentada: misma transformacion para todo el clip
                    guardar_clip_mp4(aumentar_clip(frames), ruta_clip_aug)
                    n_reales = len(frames)
                    nuevos += 1

                comunes = {
                    "sujeto": sesion["sujeto"], "grabacion": grabacion, "sesion": sesion["sesion"],
                    "setup": sesion["setup"], "clima": sesion["clima"],
                    "frame_shift": sesion["frame_shift"], "clase": carpeta_clase,
                    "frame_inicio": v_inicio, "frame_fin": v_fin,
                    "n_frames_reales": n_reales, "con_padding": requiere_padding,
                }
                filas_manifiesto.append({"clip_id": clip_id, "ruta": ruta_clip,
                                         "aumentado": False, **comunes})
                filas_manifiesto.append({"clip_id": clip_id_aug, "ruta": ruta_clip_aug,
                                         "aumentado": True, **comunes})
                contador_por_clase[carpeta_clase] += 2
                clips_sesion += 2

    cap.release()
    print(f"  Clips en el manifiesto de esta grabacion (con augmentation): {clips_sesion}")

if os.path.exists(MANIFIESTO_PATH):
    copia = MANIFIESTO_PATH.replace(".csv", "_anterior.csv")
    os.replace(MANIFIESTO_PATH, copia)
    print(f"\n  [info] Manifiesto previo guardado como: {copia}")

with open(MANIFIESTO_PATH, "w", newline="", encoding="utf-8") as f:
    escritor = csv.DictWriter(f, fieldnames=CAMPOS_MANIFIESTO)
    escritor.writeheader()
    escritor.writerows(filas_manifiesto)

print("\n" + "=" * 60)
print("RESUMEN DE EXTRACCION DE CLIPS")
print("=" * 60)
for clase, n in sorted(contador_por_clase.items()):
    print(f"  {clase:<24s}: {n:>5} clips (originales + aumentados)")

print(f"\n  Clips nuevos escritos                      : {nuevos}")
print(f"  Clips reutilizados (ya existian)           : {reutilizados}")
print(f"  Intervalos descartados por ser muy cortos  : {descartados_corto}")
print(f"  Ventanas descartadas por blur              : {descartados_blur}")
print(f"\n  Manifiesto guardado en: {MANIFIESTO_PATH}")
print(f"  Clips guardados en    : {OUTPUT_DIR}/<clase>/")
