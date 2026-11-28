"""
SCRIPT 6 (v2) - DEMOSTRACION EN TIEMPO REAL SOBRE UNA GRABACION CONTINUA DEL DMD
"""
import os
import sys
import csv
import json
import math
import time
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import cv2

AQUI = Path(__file__).resolve().parent
os.chdir(AQUI)
# Si no se definio DMD_RAIZ y el dataset esta en ../DMD (como en esta carpeta), se usa esa ruta.
if "DMD_RAIZ" not in os.environ and (AQUI.parent / "DMD").is_dir():
    os.environ["DMD_RAIZ"] = str(AQUI.parent / "DMD")

from config_sesiones import EXPERIMENTOS, CARPETA_CLASE, filtrar_manifiesto, sesiones_listas

parser = argparse.ArgumentParser()
parser.add_argument("--grabacion", default="gB_6_s2")
parser.add_argument("--experimento", default="ampliado_total", choices=list(EXPERIMENTOS))
parser.add_argument("--variante", default="vjepa_yolo_ext",
                    choices=["solo_vjepa", "vjepa_yolo", "vjepa_yolo_ext"])
parser.add_argument("--yolo", default="yolo11n")
parser.add_argument("--paso", type=int, default=64, help="fotogramas minimos entre decisiones consecutivas")
parser.add_argument("--sin-tiempo-real", action="store_true",
                    help="paso fijo aunque el computo tarde mas (analisis fuera de linea)")
parser.add_argument("--precision", default="fp16", choices=["fp16", "fp32"],
                    help="precision numerica de V-JEPA en la inferencia continua")
parser.add_argument("--comparar-precision", type=int, default=5,
                    help="n. de ventanas en las que tambien se mide la otra precision (0 = no)")
parser.add_argument("--max-ventanas", type=int, default=None, help="corrida corta de prueba")
parser.add_argument("--sin-video", action="store_true")
parser.add_argument("--solo-render", action="store_true")
parser.add_argument("--inicio-s", type=float, default=None)
parser.add_argument("--fin-s", type=float, default=None)
parser.add_argument("--mostrar", action="store_true", help="muestra la interfaz en una ventana")
parser.add_argument("--salida", default="demo_tiempo_real")
args = parser.parse_args()

LONGITUD_CLIP = 64
IMG_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NOMBRE_MODELO_HUB = "vjepa2_1_vit_base_384"
FRAMES_YOLO = 5
UMBRAL_CONFIANZA = 0.25
EPOCAS, LR, WEIGHT_DECAY, SEMILLA = 200, 0.01, 1e-3, 42         
MIN_FRAMES_EVENTO = LONGITUD_CLIP // 2                            
CAMPOS_CELULAR = ["celular_detectado", "frac_frames_con_celular", "conf_promedio",
                  "conf_max", "cx_promedio", "cy_promedio", "area_promedio"]
CAMPOS_EXTRA = ["bebida_detectada", "frac_frames_con_bebida", "bebida_conf_max",
                "personas_max", "personas_promedio"]
CAMPOS_YOLO = CAMPOS_CELULAR + CAMPOS_EXTRA

CLASES = EXPERIMENTOS[args.experimento]["clases"]
SEGURA = CLASES.index("safe_drive")
CLASES_CELULAR_IDX = {i for i, c in enumerate(CLASES) if c.startswith(("phonecall", "texting"))}

NOMBRE_CORTO = {
    "phonecall_left": "Llamada (mano izq.)", "phonecall_right": "Llamada (mano der.)",
    "texting_left": "Mensaje (mano izq.)", "texting_right": "Mensaje (mano der.)",
    "safe_drive": "Conducción segura", "hair_and_makeup": "Cabello / maquillaje",
    "reach_side": "Alcanzar objeto", "drinking": "Beber", "radio": "Radio",
    "talking_to_passenger": "Hablar con pasajero",
}
NOMBRE_ALERTA = {
    "phonecall_left": "Llamada telefónica · mano izquierda",
    "phonecall_right": "Llamada telefónica · mano derecha",
    "texting_left": "Escribe un mensaje · mano izquierda",
    "texting_right": "Escribe un mensaje · mano derecha",
    "safe_drive": "Conducción segura",
    "hair_and_makeup": "Se arregla el cabello / maquillaje",
    "reach_side": "Alcanza un objeto a su costado",
    "drinking": "Bebe",
    "radio": "Manipula la radio",
    "talking_to_passenger": "Conversa con el pasajero",
}
COLOR_RGB = {
    "phonecall_left": (214, 39, 40), "phonecall_right": (255, 127, 14),
    "texting_left": (194, 24, 91), "texting_right": (245, 183, 0),
    "safe_drive": (46, 158, 91), "hair_and_makeup": (142, 68, 173),
    "reach_side": (31, 119, 180), "drinking": (23, 190, 207), "radio": (140, 86, 75),
    "talking_to_passenger": (150, 150, 150),
}
GRIS_SIN_ETIQUETA = (58, 63, 72)

CARPETA = Path(args.salida) / args.grabacion
(CARPETA / "capturas").mkdir(parents=True, exist_ok=True)
RUTA_VENTANAS = CARPETA / "ventanas.csv"
RUTA_CAJAS = CARPETA / "cajas_yolo.json"


def buscar_grabacion(nombre):
    for s in sesiones_listas(("s2", "s1"), verbose=False):
        if s["grabacion"] == nombre:
            if s["video"] is None:
                raise SystemExit(f"[ERROR] {nombre}: no se encontro el video de cuerpo.")
            return s
    raise SystemExit(f"[ERROR] Grabacion desconocida: {nombre}")


def anotacion_por_fotograma(ruta_json, total_frames, frame_shift):
    """
    Clase anotada (indice en CLASES, o -1 si no es una de las 10) para cada fotograma del video de
    cuerpo. La anotacion esta en la linea de tiempo de la camara de cara: fotograma del video de
    cuerpo = fotograma anotado - frame_shift. Aqui SI se aplica el desfase, porque se compara
    instante a instante.
    """
    with open(ruta_json, "r", encoding="utf-8") as f:
        acciones = json.load(f)["openlabel"]["actions"]
    gt = np.full(total_frames, -1, dtype=np.int16)
    for a in acciones.values():
        clase = CARPETA_CLASE.get(a["type"])
        if clase not in CLASES:
            continue
        for iv in a.get("frame_intervals", []):
            ini = max(iv["frame_start"] - frame_shift, 0)
            fin = min(iv["frame_end"] - frame_shift, total_frames - 1)
            if fin >= ini:
                gt[ini:fin + 1] = CLASES.index(clase)
    return gt


def tramos(vector):
    """Lista de (inicio, fin, valor) de los tramos constantes de un vector."""
    cortes = np.flatnonzero(np.diff(vector)) + 1
    inicios = np.concatenate([[0], cortes])
    fines = np.concatenate([cortes - 1, [len(vector) - 1]])
    return [(int(a), int(b), int(vector[a])) for a, b in zip(inicios, fines)]


def leer_csv(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def columnas_variante(x_v, x_cel, x_ext):
    if args.variante == "solo_vjepa":
        return x_v
    if args.variante == "vjepa_yolo":
        return np.concatenate([x_v, x_cel], axis=-1)
    return np.concatenate([x_v, x_cel, x_ext], axis=-1)


def entrenar_sonda(sujeto_excluido):
    """Entrena la sonda con los 13 sujetos restantes. Devuelve (media, escala, W, b, chequeo)."""
    import torch
    import torch.nn.functional as F
    from sklearn.preprocessing import StandardScaler

    filas = filtrar_manifiesto(leer_csv(os.path.join("clips_vjepa", "manifiesto_clips.csv")),
                               args.experimento)
    evidencia = {f["clip_id"]: f for f in
                 leer_csv(os.path.join("clips_vjepa", f"evidencia_yolo_{args.yolo}.csv"))}
    x_v, x_cel, x_ext, y, sujetos = [], [], [], [], []
    for fila in filas:
        ruta_npy = os.path.join("embeddings_vjepa", f"{fila['clip_id']}.npy")
        ev = evidencia.get(fila["clip_id"])
        if ev is None or not os.path.exists(ruta_npy):
            continue
        x_v.append(np.load(ruta_npy))
        x_cel.append([float(ev[c]) for c in CAMPOS_CELULAR])
        x_ext.append([float(ev[c]) for c in CAMPOS_EXTRA])
        y.append(CLASES.index(fila["clase"]))
        sujetos.append(fila["sujeto"])
    X = columnas_variante(np.stack(x_v), np.array(x_cel), np.array(x_ext))
    y, sujetos = np.array(y), np.array(sujetos)

    tr, te = sujetos != sujeto_excluido, sujetos == sujeto_excluido
    escalador = StandardScaler().fit(X[tr])
    torch.manual_seed(SEMILLA)
    capa = torch.nn.Linear(X.shape[1], len(CLASES))
    opt = torch.optim.Adam(capa.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    Xtr = torch.tensor(escalador.transform(X[tr]), dtype=torch.float32)
    ytr = torch.tensor(y[tr], dtype=torch.long)
    for _ in range(EPOCAS):
        opt.zero_grad()
        F.cross_entropy(capa(Xtr), ytr).backward()
        opt.step()
    W = capa.weight.detach().numpy().astype(np.float64)
    b = capa.bias.detach().numpy().astype(np.float64)

    pred = ((escalador.transform(X[te]) @ W.T) + b).argmax(1)
    chequeo = {"clips_entrenamiento": int(tr.sum()), "sujetos_entrenamiento": len(set(sujetos[tr])),
               "clips_prueba_fold": int(te.sum()),
               "exactitud_fold_clips": round(float((pred == y[te]).mean()), 4)}
    return escalador.mean_, escalador.scale_, W, b, chequeo


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()



def muestrear_posiciones(total_frames, n_muestras):
    if total_frames <= n_muestras:
        return list(range(total_frames))
    paso = total_frames / n_muestras
    return sorted(set(int(i * paso) for i in range(n_muestras)))


def evidencia_yolo(modelo_yolo, ventana):
    """ventana: lista de 64 fotogramas BGR 384x384. Devuelve (dict de 12 valores, cajas del ultimo)."""
    posiciones = muestrear_posiciones(len(ventana), FRAMES_YOLO)
    celular, bebida, personas, cajas_ultimo = [], [], [], []
    for pos in posiciones:
        frame = ventana[pos]
        r = modelo_yolo.predict(source=frame, conf=UMBRAL_CONFIANZA, verbose=False)[0]
        h, w = frame.shape[:2]
        n_personas, conf_bebida, cajas = 0, 0.0, []
        for caja in r.boxes:
            nombre = modelo_yolo.names[int(caja.cls[0])]
            conf = float(caja.conf[0])
            x1, y1, x2, y2 = map(float, caja.xyxy[0])
            if nombre == "cell phone":
                celular.append({"pos": pos, "conf": conf, "cx": (x1 + x2) / 2 / w,
                                "cy": (y1 + y2) / 2 / h, "area": (x2 - x1) * (y2 - y1) / (w * h)})
            elif nombre in ("bottle", "cup"):
                conf_bebida = max(conf_bebida, conf)
            elif nombre == "person":
                n_personas += 1
            else:
                continue
            cajas.append([nombre, round(conf, 3), round(x1 / w, 4), round(y1 / h, 4),
                          round(x2 / w, 4), round(y2 / h, 4)])
        bebida.append(conf_bebida)
        personas.append(n_personas)
        cajas_ultimo = cajas
    n = max(len(posiciones), 1)
    if celular:
        confs = [d["conf"] for d in celular]
        k = len(celular)
        ev = {"celular_detectado": 1,
              "frac_frames_con_celular": round(len(set(d["pos"] for d in celular)) / n, 3),
              "conf_promedio": round(sum(confs) / k, 3), "conf_max": round(max(confs), 3),
              "cx_promedio": round(sum(d["cx"] for d in celular) / k, 3),
              "cy_promedio": round(sum(d["cy"] for d in celular) / k, 3),
              "area_promedio": round(sum(d["area"] for d in celular) / k, 3)}
    else:
        ev = {"celular_detectado": 0, "frac_frames_con_celular": 0.0, "conf_promedio": 0.0,
              "conf_max": 0.0, "cx_promedio": -1.0, "cy_promedio": -1.0, "area_promedio": 0.0}
    con_bebida = [c for c in bebida if c > 0]
    ev.update({"bebida_detectada": 1 if con_bebida else 0,
               "frac_frames_con_bebida": round(len(con_bebida) / n, 3),
               "bebida_conf_max": round(max(bebida), 3),
               "personas_max": max(personas),
               "personas_promedio": round(sum(personas) / len(personas), 3)})
    return ev, cajas_ultimo



def inferencia_continua(grab):
    import torch
    from ultralytics import YOLO

    media, escala, W, b, chequeo = entrenar_sonda(grab["sujeto"])
    print(f"Sonda '{args.variante}' entrenada sin {grab['sujeto']}: {chequeo}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cargando V-JEPA 2.1 ({NOMBRE_MODELO_HUB}) en {device}...")
    carga = torch.hub.load("facebookresearch/vjepa2", NOMBRE_MODELO_HUB)
    encoder = (carga[0] if isinstance(carga, (tuple, list)) else carga).to(device).eval()
    modelo_yolo = YOLO(f"{args.yolo}.pt")
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    def embedding(ventana, precision):
        # (T, H, W, C) BGR uint8 -> (1, C, T, H, W) RGB normalizado; igual que el script 3
        x = torch.from_numpy(np.stack(ventana)[..., ::-1].copy()).to(device)
        x = x.float().div_(255).permute(3, 0, 1, 2).unsqueeze(0)
        x = (x - mean) / std
        usar_fp16 = precision == "fp16" and device.type == "cuda"
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=usar_fp16):
            salida = encoder(x)
        emb = salida.float().reshape(1, -1, salida.shape[-1]).mean(dim=1)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        return emb.cpu().numpy()

    ruta_tmp = str(CARPETA / "_ventana_tmp.mp4")

    def recomprimir(ventana):
        w = cv2.VideoWriter(ruta_tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (IMG_SIZE, IMG_SIZE))
        for fr in ventana:
            w.write(fr)
        w.release()
        c = cv2.VideoCapture(ruta_tmp)
        salida = []
        while True:
            ok_, fr = c.read()
            if not ok_:
                break
            salida.append(fr)
        c.release()
        return salida

    def estado_gpu():
        try:
            import subprocess
            r = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            w_, t_ = r.stdout.strip().split(",")
            return float(w_), float(t_)
        except Exception:
            return "", ""

    falso = [np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)] * LONGITUD_CLIP
    embedding(falso, args.precision)
    evidencia_yolo(modelo_yolo, falso)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    cap = cv2.VideoCapture(grab["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    otra = "fp32" if args.precision == "fp16" else "fp16"
    buffer = deque(maxlen=LONGITUD_CLIP)
    filas, cajas, ms_resize_acum = [], {}, deque(maxlen=LONGITUD_CLIP)
    f = -1
    siguiente_fin = LONGITUD_CLIP - 1          
    t_inicio = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        t0 = time.perf_counter()
        buffer.append(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))       
        ms_resize_acum.append(1000 * (time.perf_counter() - t0))
        if len(buffer) < LONGITUD_CLIP or f < siguiente_fin:
            continue

        tr = time.perf_counter()
        ventana = recomprimir(list(buffer))
        t0 = time.perf_counter()
        emb = embedding(ventana, args.precision)
        t1 = time.perf_counter()
        ev, cajas_ultimo = evidencia_yolo(modelo_yolo, ventana)
        t2 = time.perf_counter()
        x = columnas_variante(emb.astype(np.float64),
                              np.array([ev[c] for c in CAMPOS_CELULAR], dtype=np.float64),
                              np.array([ev[c] for c in CAMPOS_EXTRA], dtype=np.float64))
        probas = softmax(((x - media) / escala) @ W.T + b)
        t3 = time.perf_counter()

        fila = {"ventana": len(filas), "f_inicio": f - LONGITUD_CLIP + 1, "f_fin": f,
                "t_fin_s": round(f / fps, 3), "pred": CLASES[int(probas.argmax())],
                "confianza": round(float(probas.max()), 4),
                **{f"p_{c}": round(float(p), 5) for c, p in zip(CLASES, probas)},
                **ev,
                "ms_resize_64": round(sum(ms_resize_acum), 2),
                "ms_recompresion": round(1000 * (t0 - tr), 2),
                "ms_vjepa": round(1000 * (t1 - t0), 2), "ms_yolo": round(1000 * (t2 - t1), 2),
                "ms_sonda": round(1000 * (t3 - t2), 3), "ms_vjepa_otra": "", "coseno_precisiones": "",
                "gpu_w": "", "gpu_temp": ""}
        libre = math.ceil((t3 - tr) * fps)
        siguiente_fin = f + (args.paso if args.sin_tiempo_real else max(args.paso, libre))
        fila["gpu_w"], fila["gpu_temp"] = estado_gpu()
        if len(filas) < args.comparar_precision:
            t0 = time.perf_counter()
            emb2 = embedding(ventana, otra)
            fila["ms_vjepa_otra"] = round(1000 * (time.perf_counter() - t0), 2)
            fila["coseno_precisiones"] = round(float(emb @ emb2 / np.linalg.norm(emb) / np.linalg.norm(emb2)), 7)
        filas.append(fila)
        cajas[str(fila["ventana"])] = cajas_ultimo

        if len(filas) % 20 == 0:
            print(f"  ventana {len(filas):>4} | t={f / fps:6.1f} s | {fila['pred']:<22s} "
                  f"{fila['confianza']:.2f} | V-JEPA {fila['ms_vjepa']:.0f} ms, YOLO {fila['ms_yolo']:.0f} ms")
        if args.max_ventanas and len(filas) >= args.max_ventanas:
            break
    cap.release()
    t_total = time.perf_counter() - t_inicio
    if os.path.exists(ruta_tmp):
        os.remove(ruta_tmp)

    with open(RUTA_VENTANAS, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    corrida = {"grabacion": args.grabacion, "variante": args.variante, "paso": args.paso,
               "tiempo_real_estricto": not args.sin_tiempo_real,
               "precision": args.precision, "otra_precision": otra, "fps": fps,
               "fotogramas_leidos": f + 1, "segundos_de_video": round((f + 1) / fps, 2),
               "segundos_de_proceso_total": round(t_total, 2),
               "dispositivo": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
               if device.type == "cuda" else None,
               "torch": torch.__version__, "sonda": chequeo}
    with open(RUTA_CAJAS, "w", encoding="utf-8") as fh:
        json.dump({"corrida": corrida, "cajas": cajas}, fh)
    print(f"\n{len(filas)} ventanas en {t_total:.0f} s de proceso para {(f + 1) / fps:.0f} s de video.")


def cargar_ventanas():
    filas = leer_csv(RUTA_VENTANAS)
    with open(RUTA_CAJAS, "r", encoding="utf-8") as fh:
        extra = json.load(fh)
    V = {"n": len(filas),
         "ini": np.array([int(r["f_inicio"]) for r in filas]),
         "fin": np.array([int(r["f_fin"]) for r in filas]),
         "pred": np.array([CLASES.index(r["pred"]) for r in filas]),
         "probas": np.array([[float(r[f"p_{c}"]) for c in CLASES] for r in filas]),
         "yolo": [{c: float(r[c]) for c in CAMPOS_YOLO} for r in filas],
         "ms": {k: np.array([float(r[k]) for r in filas])
                for k in ("ms_resize_64", "ms_recompresion", "ms_vjepa", "ms_yolo", "ms_sonda")},
         "gpu_w": np.array([float(r["gpu_w"]) for r in filas if r["gpu_w"] != ""]),
         "gpu_temp": np.array([float(r["gpu_temp"]) for r in filas if r["gpu_temp"] != ""]),
         "ms_otra": np.array([float(r["ms_vjepa_otra"]) for r in filas if r["ms_vjepa_otra"] != ""]),
         "coseno": np.array([float(r["coseno_precisiones"]) for r in filas if r["coseno_precisiones"] != ""]),
         "cajas": extra["cajas"], "corrida": extra["corrida"]}
    V["ms_total"] = V["ms"]["ms_recompresion"] + V["ms"]["ms_vjepa"] + V["ms"]["ms_yolo"] + V["ms"]["ms_sonda"]
    V["periodo_f"] = float(np.mean(np.diff(V["fin"]))) if len(filas) > 1 else float(args.paso)
    return V


def estadisticos(v):
    return {"media": round(float(np.mean(v)), 2), "mediana": round(float(np.median(v)), 2),
            "p95": round(float(np.percentile(v, 95)), 2), "max": round(float(np.max(v)), 2)}


def calcular_metricas(V, gt, fps):
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

    n_frames = len(gt)
    disponible = V["fin"] + np.ceil(V["ms_total"] / 1000 * fps).astype(int)
    V["disponible"] = disponible
    decision = np.full(n_frames, -1, dtype=np.int16)        
    ventana_vigente = np.full(n_frames, -1, dtype=np.int32)
    for i in range(V["n"]):
        if disponible[i] < n_frames:
            decision[disponible[i]:] = V["pred"][i]
            ventana_vigente[disponible[i]:] = i
    ultimo = min(int(V["fin"][-1] + round(V["periodo_f"])), n_frames)    # hasta donde hubo inferencia
    decision[ultimo:] = -1
    ventana_vigente[ultimo:] = -1

    valido = (gt >= 0) & (decision >= 0)
    y, p = gt[valido], decision[valido]
    presentes = sorted(set(y.tolist()))
    prec, rec, f1, sop = precision_recall_fscore_support(y, p, labels=presentes, zero_division=0)
    por_clase = {CLASES[c]: {"precision": round(float(prec[i]), 3), "recall": round(float(rec[i]), 3),
                             "f1": round(float(f1[i]), 3), "segundos_anotados": round(float(sop[i] / fps), 1)}
                 for i, c in enumerate(presentes)}

    v_gt, v_pura = [], []
    for a, b in zip(V["ini"], V["fin"]):
        seg = gt[a:b + 1]
        vals, cuentas = np.unique(seg, return_counts=True)
        k = cuentas.argmax()
        v_gt.append(int(vals[k]) if cuentas[k] > len(seg) / 2 else -1)
        v_pura.append(bool(cuentas[k] == len(seg)))
    v_gt, v_pura = np.array(v_gt), np.array(v_pura)
    con_gt = v_gt >= 0
    puras, mixtas = con_gt & v_pura, con_gt & ~v_pura
    acierto = V["pred"] == v_gt
    V["v_gt"] = v_gt

    eventos = []
    for ini, fin, clase in tramos(gt):
        if clase in (-1, SEGURA) or fin - ini + 1 < MIN_FRAMES_EVENTO:
            continue
        solapan = np.flatnonzero((V["fin"] >= ini) & (V["ini"] <= fin))
        d_clase = next((int(disponible[i]) for i in solapan if V["pred"][i] == clase), None)
        d_alerta = next((int(disponible[i]) for i in solapan if V["pred"][i] != SEGURA), None)
        eventos.append({"clase": CLASES[clase], "f_inicio": ini, "f_fin": fin,
                        "duracion_s": round((fin - ini + 1) / fps, 2),
                        "ventanas_que_lo_solapan": int(len(solapan)),
                        "demora_clase_s": None if d_clase is None else round((d_clase - ini) / fps, 2),
                        "demora_alerta_s": None if d_alerta is None else round((d_alerta - ini) / fps, 2)})
    resumen_eventos = {}
    for c in CLASES:
        ev = [e for e in eventos if e["clase"] == c]
        if not ev:
            continue
        dc = [e["demora_clase_s"] for e in ev if e["demora_clase_s"] is not None]
        da = [e["demora_alerta_s"] for e in ev if e["demora_alerta_s"] is not None]
        resumen_eventos[c] = {"eventos": len(ev),
                              "duracion_mediana_s": round(float(np.median([e["duracion_s"] for e in ev])), 2),
                              "detectados_clase_correcta": len(dc),
                              "detectados_como_distraccion": len(da),
                              "demora_mediana_clase_s": round(float(np.median(dc)), 2) if dc else None,
                              "demora_mediana_alerta_s": round(float(np.median(da)), 2) if da else None}
    dc_todas = [e["demora_clase_s"] for e in eventos if e["demora_clase_s"] is not None]
    da_todas = [e["demora_alerta_s"] for e in eventos if e["demora_alerta_s"] is not None]

    propia = np.full(n_frames, -1, dtype=np.int16)
    for i in range(V["n"]):
        propia[V["ini"][i]:V["fin"][i] + 1] = V["pred"][i]
    en_ventana = (gt >= 0) & (propia >= 0)

    seguras_puras = puras & (v_gt == SEGURA)
    binario_ok = ((y == SEGURA) == (p == SEGURA))
    periodo_ms = 1000 * V["periodo_f"] / fps
    ventana_ms = 1000 * LONGITUD_CLIP / fps
    cubierto = np.zeros(n_frames, dtype=bool)
    for a, b in zip(V["ini"], V["fin"]):
        cubierto[a:b + 1] = True
    c = V["corrida"]
    M = {
        "grabacion": args.grabacion, "variante": args.variante, "corrida": c,
        "video": {"fps": round(fps, 3), "fotogramas": int(n_frames), "duracion_s": round(n_frames / fps, 1),
                  "segundos_con_etiqueta_de_las_10_clases": round(float((gt >= 0).sum() / fps), 1),
                  "clases_presentes": [CLASES[k] for k in sorted(set(gt[gt >= 0].tolist()))]},
        "ventanas": {"total": V["n"], "paso_minimo_fotogramas": args.paso,
                     "periodo_medio_fotogramas": round(V["periodo_f"], 1),
                     "periodo_decision_s": round(V["periodo_f"] / fps, 3),
                     "fraccion_del_video_analizada": round(float(cubierto[:ultimo].mean()), 4),
                     "con_clase_mayoritaria": int(con_gt.sum()),
                     "puras": int(puras.sum()), "exactitud_puras": round(float(acierto[puras].mean()), 4),
                     "mixtas": int(mixtas.sum()),
                     "exactitud_mixtas": round(float(acierto[mixtas].mean()), 4) if mixtas.any() else None,
                     "exactitud_todas": round(float(acierto[con_gt].mean()), 4)},
        "por_fotograma": {"segundos_analizados_con_etiqueta": round(float(en_ventana.sum() / fps), 1),
                          "exactitud_sin_retardo": round(float((gt[en_ventana] == propia[en_ventana]).mean()), 4),
                          "segundos_evaluados": round(float(valido.sum() / fps), 1),
                          "exactitud_10_clases": round(float((y == p).mean()), 4),
                          "f1_macro_clases_presentes": round(float(f1.mean()), 4),
                          "exactitud_seguro_vs_distraccion": round(float(binario_ok.mean()), 4),
                          "recall_distraccion": round(float((p[y != SEGURA] != SEGURA).mean()), 4),
                          "falsa_alarma_en_conduccion_segura": round(float((p[y == SEGURA] != SEGURA).mean()), 4),
                          "por_clase": por_clase},
        "falsas_alarmas_ventanas": {"ventanas_puras_de_conduccion_segura": int(seguras_puras.sum()),
                                    "predichas_como_distraccion": int((V["pred"][seguras_puras] != SEGURA).sum())},
        "eventos": {"total": len(eventos), "detectados_clase_correcta": len(dc_todas),
                    "detectados_como_distraccion": len(da_todas),
                    "demora_mediana_clase_s": round(float(np.median(dc_todas)), 2) if dc_todas else None,
                    "demora_mediana_alerta_s": round(float(np.median(da_todas)), 2) if da_todas else None,
                    "demora_p90_alerta_s": round(float(np.percentile(da_todas, 90)), 2) if da_todas else None,
                    "por_clase": resumen_eventos, "detalle": eventos},
        "estabilidad": {"cambios_de_decision": int(np.count_nonzero(np.diff(V["pred"]))),
                        "cambios_en_la_anotacion": int(np.count_nonzero(np.diff(gt[gt >= 0])))},
        "latencia_ms": {"redimensionado_64_fotogramas_al_llegar": estadisticos(V["ms"]["ms_resize_64"]),
                        "recompresion_mp4v": estadisticos(V["ms"]["ms_recompresion"]),
                        f"vjepa_{c['precision']}": estadisticos(V["ms"]["ms_vjepa"]),
                        "yolo_5_fotogramas": estadisticos(V["ms"]["ms_yolo"]),
                        "sonda_lineal": estadisticos(V["ms"]["ms_sonda"]),
                        "total_por_decision": estadisticos(V["ms_total"]),
                        "duracion_de_la_ventana": round(ventana_ms, 1),
                        "periodo_medio_entre_decisiones": round(periodo_ms, 1),
                        "latencia_sobre_duracion_de_ventana": round(float(np.mean(V["ms_total"]) / ventana_ms), 3),
                        "fotogramas_por_segundo_procesables": round(float(LONGITUD_CLIP / np.mean(V["ms_total"]) * 1000), 1)},
        "tiempo_por_comportamiento_s": {
            CLASES[k]: {"anotado": round(float((y == k).sum() / fps), 1),
                        "predicho": round(float((p == k).sum() / fps), 1)}
            for k in sorted(set(y.tolist()) | set(p.tolist()))},
    }
    if len(V["gpu_w"]):
        M["gpu"] = {"potencia_media_w": round(float(V["gpu_w"].mean()), 1),
                    "potencia_max_w": round(float(V["gpu_w"].max()), 1),
                    "temperatura_max_c": round(float(V["gpu_temp"].max()), 0)}
    if len(V["ms_otra"]):
        M["latencia_ms"][f"vjepa_{c['otra_precision']}_muestra"] = {
            **estadisticos(V["ms_otra"]), "ventanas": int(len(V["ms_otra"])),
            "coseno_minimo_entre_precisiones": round(float(V["coseno"].min()), 7)}
    M["_matriz"] = (confusion_matrix(y, p, labels=list(range(len(CLASES)))), presentes)
    return M, decision, ventana_vigente


def escribir_resumen(M):
    matriz, _ = M.pop("_matriz")
    with open(CARPETA / "metricas.json", "w", encoding="utf-8") as fh:
        json.dump(M, fh, indent=2, ensure_ascii=False)
    L, v, pf, ev, lat = [], M["ventanas"], M["por_fotograma"], M["eventos"], M["latencia_ms"]
    L.append(f"DEMO EN TIEMPO REAL - {M['grabacion']} ({M['variante']}, paso minimo {v['paso_minimo_fotogramas']}, "
             f"{M['corrida']['precision']}, {M['corrida']['dispositivo']})")
    L.append(f"Sonda del fold: {M['corrida']['sonda']}")
    L.append(f"Video: {M['video']['duracion_s']} s, {M['video']['fotogramas']} fotogramas a {M['video']['fps']} FPS")
    L.append(f"Proceso: {M['corrida']['segundos_de_proceso_total']} s para {M['corrida']['segundos_de_video']} s de video | "
             f"VRAM pico {M['corrida']['vram_pico_gb']} GB | GPU {M.get('gpu')}")
    L.append(f"\nVENTANAS: {v['total']} (una cada {v['periodo_decision_s']} s en promedio; "
             f"{100 * v['fraccion_del_video_analizada']:.1f} % del video analizado)")
    L.append(f"  puras  : {v['puras']:>4}  exactitud {v['exactitud_puras']}")
    L.append(f"  mixtas : {v['mixtas']:>4}  exactitud {v['exactitud_mixtas']}")
    L.append(f"  todas  : {v['con_clase_mayoritaria']:>4}  exactitud {v['exactitud_todas']}")
    L.append(f"\nFOTOGRAMAS DENTRO DE LAS VENTANAS (sin retardo): exactitud {pf['exactitud_sin_retardo']} "
             f"sobre {pf['segundos_analizados_con_etiqueta']} s")
    L.append(f"COINCIDENCIA INSTANTANEA ({pf['segundos_evaluados']} s): alerta en pantalla vs. anotacion del mismo "
             f"instante (penaliza el retardo de la decision)")
    L.append(f"  exactitud 10 clases            : {pf['exactitud_10_clases']}")
    L.append(f"  F1-macro (clases presentes)    : {pf['f1_macro_clases_presentes']}")
    L.append(f"  exactitud seguro/distraccion   : {pf['exactitud_seguro_vs_distraccion']}")
    L.append(f"  recall de distraccion          : {pf['recall_distraccion']}")
    L.append(f"  falsa alarma en safe_drive     : {pf['falsa_alarma_en_conduccion_segura']}")
    L.append(f"  {'clase':<22s}{'prec':>7}{'recall':>8}{'f1':>7}{'seg.':>8}")
    for c, r in pf["por_clase"].items():
        L.append(f"  {c:<22s}{r['precision']:>7}{r['recall']:>8}{r['f1']:>7}{r['segundos_anotados']:>8}")
    L.append(f"\nEVENTOS DE DISTRACCION: {ev['total']} | clase correcta {ev['detectados_clase_correcta']} | "
             f"como distraccion {ev['detectados_como_distraccion']}")
    L.append(f"  demora mediana: clase {ev['demora_mediana_clase_s']} s | alerta {ev['demora_mediana_alerta_s']} s "
             f"(p90 {ev['demora_p90_alerta_s']} s)")
    L.append(f"  {'clase':<22s}{'n':>4}{'dur.med':>9}{'clase ok':>10}{'alerta':>8}{'dem.clase':>11}{'dem.alerta':>12}")
    for c, r in ev["por_clase"].items():
        L.append(f"  {c:<22s}{r['eventos']:>4}{r['duracion_mediana_s']:>9}{r['detectados_clase_correcta']:>10}"
                 f"{r['detectados_como_distraccion']:>8}{str(r['demora_mediana_clase_s']):>11}"
                 f"{str(r['demora_mediana_alerta_s']):>12}")
    fa = M["falsas_alarmas_ventanas"]
    L.append(f"\nFALSAS ALARMAS: {fa['predichas_como_distraccion']} de "
             f"{fa['ventanas_puras_de_conduccion_segura']} ventanas puras de conduccion segura")
    L.append(f"ESTABILIDAD: {M['estabilidad']}")
    L.append("\nLATENCIA (ms)")
    for k, r in lat.items():
        L.append(f"  {k:<40s}{r}")
    L.append(f"\nTIEMPO POR COMPORTAMIENTO (s): {M['tiempo_por_comportamiento_s']}")
    texto = "\n".join(L)
    with open(CARPETA / "resumen.txt", "w", encoding="utf-8") as fh:
        fh.write(texto)
    print("\n" + texto)
    return matriz



def figuras(V, M, gt, decision, matriz, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    color = {i: tuple(v / 255 for v in COLOR_RGB[c]) for i, c in enumerate(CLASES)}
    color[-1] = (0.90, 0.90, 0.90)
    presentes = sorted(set(gt[gt >= 0].tolist()) | set(V["pred"].tolist()))

    # --- 1) linea de tiempo ---
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1.15, 1.6]})
    for fila, vec, y0 in ((0, gt, 1.1), (1, decision, 0.0)):
        for ini, fin, k in tramos(vec):
            a1.barh(y0, (fin - ini + 1) / fps, left=ini / fps, height=0.9, color=color[k], linewidth=0)
    a1.set_yticks([0.0, 1.1])
    a1.set_yticklabels(["Predicción del modelo", "Anotación del DMD"])
    a1.set_ylim(-0.55, 1.65)
    a1.set_title(f"Reconocimiento continuo sobre {args.grabacion} (conductor no visto en el entrenamiento)",
                 fontweight="bold")
    fig.legend(handles=[Patch(color=color[k], label=NOMBRE_CORTO[CLASES[k]]) for k in presentes]
               + [Patch(color=color[-1], label="Sin etiqueta / sin decisión")],
               loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=5, frameon=False, fontsize=9)
    t = V["fin"] / fps
    a2.step(t, V["probas"].max(axis=1), where="post", color="#333333", linewidth=1.1,
            label="Confianza de la clase predicha")
    a2.step(t, 1 - V["probas"][:, SEGURA], where="post", color="#D62728", linewidth=1.1, alpha=0.85,
            label="Probabilidad de distracción (1 − P[conducción segura])")
    a2.set_ylim(0, 1.03)
    a2.set_ylabel("Probabilidad")
    a2.set_xlabel("Tiempo del video (s)")
    a2.set_xlim(0, len(gt) / fps)
    a2.grid(alpha=0.3)
    a2.legend(loc="lower right", fontsize=8, frameon=True)
    plt.tight_layout()
    plt.savefig(CARPETA / "linea_tiempo.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- 2) latencia ---
    periodo = M["latencia_ms"]["duracion_de_la_ventana"]
    prec = M["corrida"]["precision"]
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    b1.plot(t, V["ms_total"], color="#1F77B4", linewidth=1, label="Latencia total por decisión")
    b1.axhline(periodo, color="#D62728", linestyle="--", linewidth=1.2,
               label=f"Duración de la ventana de 64 fotogramas ({periodo:.0f} ms)")
    b1.set_ylim(0, max(periodo, V["ms_total"].max()) * 1.15)
    b1.set_xlabel("Tiempo del video (s)")
    b1.set_ylabel("ms")
    b1.set_title("Latencia de cada decisión")
    b1.grid(alpha=0.3)
    b1.legend(fontsize=8, loc="lower right")
    etapas = [("Recompresión\nMP4", V["ms"]["ms_recompresion"].mean(), "#8E44AD"),
              ("V-JEPA 2.1\n(" + prec + ")", V["ms"]["ms_vjepa"].mean(), "#1F77B4"),
              ("YOLO11n\n(5 fotogramas)", V["ms"]["ms_yolo"].mean(), "#FF7F0E"),
              ("Sonda lineal", V["ms"]["ms_sonda"].mean(), "#2E9E5B")]
    if len(V["ms_otra"]):
        etapas.insert(0, (f"V-JEPA 2.1\n({M['corrida']['otra_precision']})", V["ms_otra"].mean(), "#9E9E9E"))
    barras = b2.bar([e[0] for e in etapas], [e[1] for e in etapas], color=[e[2] for e in etapas])
    b2.bar_label(barras, fmt="%.0f ms", padding=2, fontsize=9)
    b2.axhline(periodo, color="#D62728", linestyle="--", linewidth=1.2)
    b2.set_title("Latencia media por etapa")
    b2.set_ylabel("ms")
    b2.tick_params(axis="x", labelsize=8)
    b2.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(CARPETA / "latencia.png", dpi=200, bbox_inches="tight")
    plt.close()

    filas_m = sorted(set(gt[gt >= 0].tolist()))
    cols_m = sorted(set(filas_m) | set(np.flatnonzero(matriz.sum(axis=0)).tolist()))
    sub = matriz[np.ix_(filas_m, cols_m)] / fps
    norm = sub / sub.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.25 * len(cols_m) + 2.5, 0.75 * len(filas_m) + 2.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(filas_m)):
        for j in range(len(cols_m)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n{sub[i, j]:.0f} s", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(cols_m)))
    ax.set_xticklabels([CLASES[k] for k in cols_m], rotation=45, ha="right")
    ax.set_yticks(range(len(filas_m)))
    ax.set_yticklabels([CLASES[k] for k in filas_m])
    ax.set_xlabel("Decisión vigente del modelo")
    ax.set_ylabel("Anotación del DMD")
    ax.set_title(f"Matriz de confusión por tiempo — {args.grabacion}\n(fracción del tiempo anotado y segundos)",
                 fontweight="bold", fontsize=10)
    fig.colorbar(im, fraction=0.035)
    plt.tight_layout()
    plt.savefig(CARPETA / "matriz_confusion_continua.png", dpi=200, bbox_inches="tight")
    plt.close()



ANCHO, ALTO = 1920, 1080
VX, VY, VW, VH = 20, 76, 1280, 720            
PX, PY, PW, PH = 1320, 76, 580, 720           
TX, TY, TW, TH = 20, 812, 1880, 250           
FONDO, TARJETA, TEXTO, TENUE = (18, 21, 26), (30, 34, 42), (236, 239, 244), (150, 158, 170)


def fuente(tam, negrita=False):
    from PIL import ImageFont
    for nombre in (("segoeuib.ttf", "arialbd.ttf") if negrita else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def a_bgr(imagen_pil):
    return np.asarray(imagen_pil)[..., ::-1].copy()


def render_video(grab, V, M, gt, decision, ventana_vigente, fps):
    from PIL import Image, ImageDraw

    F = {k: fuente(*v) for k, v in {"titulo": (30, True), "sub": (20, False), "estado": (22, True),
                                    "alerta": (33, True), "normal": (19, False), "negrita": (19, True),
                                    "chica": (16, False), "seccion": (17, True)}.items()}
    n_frames = len(gt)
    f_ini = 0 if args.inicio_s is None else max(int(args.inicio_s * fps), 0)
    f_fin = n_frames - 1 if args.fin_s is None else min(int(args.fin_s * fps), n_frames - 1)
    lat, corrida = M["latencia_ms"], M["corrida"]

    # aciertos acumulados por ventana (cada decision se compara con lo anotado en SU ventana)
    v_gt = V["v_gt"]
    acum_ok = np.cumsum((v_gt >= 0) & (V["pred"] == v_gt))
    acum_n = np.cumsum(v_gt >= 0)

    # ---------- fondo fijo ----------
    base = Image.new("RGB", (ANCHO, ALTO), FONDO)
    d = ImageDraw.Draw(base)
    d.text((VX, 16), "Reconocimiento de comportamientos indebidos del conductor", font=F["titulo"], fill=TEXTO)
    sub = f"V-JEPA 2.1 + YOLO11n  ·  DMD {args.grabacion}  ·  conductor no visto en el entrenamiento (LOSO)"
    d.text((ANCHO - 20 - d.textlength(sub, font=F["chica"]), 30), sub, font=F["chica"], fill=TENUE)

    # ---------- linea de tiempo (anotacion completa; la prediccion se revela al avanzar) ----------
    BX, BW = TX + 190, TW - 210                       # barras
    FILA_GT, FILA_PR, ALTO_FILA = TY + 44, TY + 100, 44

    def x_de(f):
        return BX + int(round((f - f_ini) / max(f_fin - f_ini, 1) * (BW - 1)))

    d.rounded_rectangle((TX, TY, TX + TW, TY + TH), 10, fill=TARJETA)
    d.text((TX + 16, TY + 10), "LÍNEA DE TIEMPO", font=F["seccion"], fill=TENUE)
    d.text((TX + 16, FILA_GT + 9), "Anotación DMD", font=F["negrita"], fill=TEXTO)
    d.text((TX + 16, FILA_PR + 9), "Predicción", font=F["negrita"], fill=TEXTO)
    d.rectangle((BX, FILA_PR, BX + BW, FILA_PR + ALTO_FILA), fill=GRIS_SIN_ETIQUETA)
    pred_img = Image.new("RGB", (ANCHO, ALTO), GRIS_SIN_ETIQUETA)
    dp = ImageDraw.Draw(pred_img)
    for vec, dibujo, fila in ((gt, d, FILA_GT), (decision, dp, FILA_PR)):
        for a, b, k in tramos(vec[f_ini:f_fin + 1]):
            col = GRIS_SIN_ETIQUETA if k < 0 else COLOR_RGB[CLASES[k]]
            dibujo.rectangle((x_de(a + f_ini), fila, max(x_de(b + f_ini + 1) - 1, x_de(a + f_ini)),
                              fila + ALTO_FILA), fill=col)
    dur = (f_fin - f_ini) / fps
    marca = next(m for m in (5, 10, 15, 30, 60, 120) if dur / m <= 12)
    s = math.ceil(f_ini / fps / marca) * marca
    while s * fps <= f_fin:
        x = x_de(int(s * fps))
        d.line((x, FILA_PR + ALTO_FILA + 4, x, FILA_PR + ALTO_FILA + 11), fill=TENUE)
        etiqueta = f"{int(s // 60)}:{int(s % 60):02d}"
        d.text((x - d.textlength(etiqueta, font=F["chica"]) / 2, FILA_PR + ALTO_FILA + 13),
               etiqueta, font=F["chica"], fill=TENUE)
        s += marca
    presentes = sorted(set(gt[f_ini:f_fin + 1][gt[f_ini:f_fin + 1] >= 0].tolist())
                       | set(decision[f_ini:f_fin + 1][decision[f_ini:f_fin + 1] >= 0].tolist()))
    x = BX
    for k in presentes + [-1]:
        nombre = "Sin etiqueta / sin decisión" if k < 0 else NOMBRE_CORTO[CLASES[k]]
        d.rounded_rectangle((x, TY + TH - 34, x + 18, TY + TH - 16), 3,
                            fill=GRIS_SIN_ETIQUETA if k < 0 else COLOR_RGB[CLASES[k]])
        d.text((x + 25, TY + TH - 37), nombre, font=F["chica"], fill=TEXTO)
        x += 25 + int(d.textlength(nombre, font=F["chica"])) + 26
    base_bgr, pred_bgr = a_bgr(base), a_bgr(pred_img)

    # ---------- panel derecho (se rehace solo cuando cambia la decision o la etiqueta) ----------
    def panel(i, etiqueta_gt, f):
        img = Image.new("RGB", (PW, PH), FONDO)
        p = ImageDraw.Draw(img)
        if i < 0:
            col, estado, nombre, detalle = (70, 76, 88), "ANALIZANDO…", "Llenando la primera ventana", \
                f"Se necesitan {LONGITUD_CLIP} fotogramas ({LONGITUD_CLIP / fps:.1f} s)"
        else:
            k, conf = int(V["pred"][i]), float(V["probas"][i].max())
            if k == SEGURA:
                col, estado, riesgo = COLOR_RGB["safe_drive"], "SIN DISTRACCIÓN", "—"
            elif k in CLASES_CELULAR_IDX:
                col, estado, riesgo = (200, 35, 40), "ALERTA · DISTRACCIÓN DETECTADA", "ALTO (uso del celular)"
            else:
                col, estado, riesgo = (214, 137, 16), "ALERTA · DISTRACCIÓN DETECTADA", "MEDIO (actividad secundaria)"
            nombre, detalle = NOMBRE_ALERTA[CLASES[k]], f"Confianza {100 * conf:.0f} %   ·   Riesgo: {riesgo}"
        p.rounded_rectangle((0, 0, PW, 132), 12, fill=col)
        p.text((20, 10), estado, font=F["estado"], fill=(255, 255, 255))
        p.text((20, 42), nombre, font=F["alerta"] if p.textlength(nombre, font=F["alerta"]) < PW - 40
               else F["titulo"], fill=(255, 255, 255))
        p.text((20, 94), detalle, font=F["normal"], fill=(255, 255, 255))

        y0 = 142
        p.rounded_rectangle((0, y0, PW, y0 + 286), 10, fill=TARJETA)
        p.text((16, y0 + 9), "PROBABILIDAD POR CLASE (sonda lineal)", font=F["seccion"], fill=TENUE)
        for j, c in enumerate(CLASES):
            yy = y0 + 38 + j * 24
            pr = 0.0 if i < 0 else float(V["probas"][i][j])
            elegido = i >= 0 and j == int(V["pred"][i])
            p.text((16, yy - 3), NOMBRE_CORTO[c], font=F["negrita"] if elegido else F["chica"],
                   fill=TEXTO if elegido else TENUE)
            p.rounded_rectangle((216, yy + 3, 216 + 282, yy + 17), 4, fill=(46, 51, 62))
            if pr > 0.004:
                p.rounded_rectangle((216, yy + 3, 216 + max(int(282 * pr), 6), yy + 17), 4, fill=COLOR_RGB[c])
            txt = f"{100 * pr:.0f} %"
            p.text((PW - 14 - p.textlength(txt, font=F["chica"]), yy - 2), txt, font=F["chica"],
                   fill=TEXTO if elegido else TENUE)

        y1 = y0 + 296
        p.rounded_rectangle((0, y1, PW, y1 + 90), 10, fill=TARJETA)
        p.text((16, y1 + 7), "EVIDENCIA DE OBJETOS (YOLO11n, 5 fotogramas de la ventana)", font=F["seccion"], fill=TENUE)
        if i >= 0:
            ev = V["yolo"][i]
            cel = (f"Sí, en {100 * ev['frac_frames_con_celular']:.0f} % de los fotogramas (conf. máx. {ev['conf_max']:.2f})"
                   if ev["celular_detectado"] else "No detectado")
            p.text((16, y1 + 32), "Celular:", font=F["negrita"], fill=TEXTO)
            p.text((96, y1 + 32), cel, font=F["normal"], fill=TEXTO if ev["celular_detectado"] else TENUE)
            p.text((16, y1 + 58), "Bebida:", font=F["negrita"], fill=TEXTO)
            p.text((96, y1 + 58), "Sí" if ev["bebida_detectada"] else "No", font=F["normal"], fill=TENUE)
            p.text((250, y1 + 58), "Personas:", font=F["negrita"], fill=TEXTO)
            p.text((346, y1 + 58), f"{int(ev['personas_max'])}", font=F["normal"], fill=TENUE)

        y2 = y1 + 100
        p.rounded_rectangle((0, y2, PW, y2 + 90), 10, fill=TARJETA)
        p.text((16, y2 + 7), "RENDIMIENTO", font=F["seccion"], fill=TENUE)
        if i >= 0:
            p.text((16, y2 + 32), f"Latencia de esta decisión: {V['ms_total'][i] / 1000:.2f} s  "
                                  f"(V-JEPA {V['ms']['ms_vjepa'][i]:.0f} ms · YOLO {V['ms']['ms_yolo'][i]:.0f} ms)",
                   font=F["normal"], fill=TEXTO)
        p.text((16, y2 + 58), f"Una decisión cada {V['periodo_f'] / fps:.1f} s  ·  {corrida['dispositivo'].replace('NVIDIA GeForce ', '')}"
                              f"  ·  {corrida['precision']}", font=F["normal"], fill=TENUE)

        y3 = y2 + 100
        p.rounded_rectangle((0, y3, PW, PH), 10, fill=TARJETA)
        p.text((16, y3 + 6), "REFERENCIA (anotación del DMD, no la usa el modelo)", font=F["seccion"], fill=TENUE)
        sin = "sin etiqueta de las 10 clases"
        p.text((16, y3 + 29), "Real ahora:", font=F["negrita"], fill=TEXTO)
        p.text((128, y3 + 29), sin if etiqueta_gt < 0 else NOMBRE_CORTO[CLASES[etiqueta_gt]], font=F["normal"], fill=TEXTO)
        if i >= 0:
            if acum_n[i] > 0:
                txt = f"Aciertos: {acum_ok[i]}/{acum_n[i]} ventanas"
                p.text((PW - 16 - p.textlength(txt, font=F["normal"]), y3 + 29), txt, font=F["normal"], fill=TENUE)
            real_v = sin if v_gt[i] < 0 else NOMBRE_CORTO[CLASES[v_gt[i]]]
            p.text((16, y3 + 54), f"Ventana analizada ({V['ini'][i] / fps:.0f}–{V['fin'][i] / fps:.0f} s): {real_v}",
                   font=F["normal"], fill=TENUE)
            if v_gt[i] >= 0:
                ok = int(V["pred"][i]) == int(v_gt[i])
                marca_txt = "ACIERTO" if ok else "ERROR"
                p.text((PW - 16 - p.textlength(marca_txt, font=F["negrita"]), y3 + 54), marca_txt, font=F["negrita"],
                       fill=(72, 199, 116) if ok else (240, 90, 90))
        return a_bgr(img)

    # ---------- escritura ----------
    sufijo = "" if args.inicio_s is None and args.fin_s is None else f"_{int(f_ini / fps)}s-{int(f_fin / fps)}s"
    ruta_salida = CARPETA / f"demo_{args.grabacion}{sufijo}.mp4"
    escritor = cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ANCHO, ALTO))
    print(f"Escribiendo {ruta_salida}...")
    capturas = {}
    for k in sorted(set(gt[f_ini:f_fin + 1].tolist()) - {-1}):
        largos = [(b - a, (a + b) // 2 + f_ini) for a, b, kk in tramos(gt[f_ini:f_fin + 1]) if kk == k]
        capturas[max(largos)[1]] = CLASES[k]

    cap = cv2.VideoCapture(grab["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_ini)
    clave_panel, panel_bgr = None, None
    for f in range(f_ini, f_fin + 1):
        ok, frame = cap.read()
        if not ok:
            break
        lienzo = base_bgr.copy()
        i = int(ventana_vigente[f])
        if frame.shape[1] != VW or frame.shape[0] != VH:
            frame = cv2.resize(frame, (VW, VH))
        if i >= 0:
            for nombre, conf, x1, y1, x2, y2 in V["cajas"][str(i)]:
                col = (60, 60, 235) if nombre == "cell phone" else ((0, 190, 255) if nombre != "person" else (200, 200, 200))
                grosor = 3 if nombre != "person" else 1
                cv2.rectangle(frame, (int(x1 * VW), int(y1 * VH)), (int(x2 * VW), int(y2 * VH)), col, grosor)
                if nombre != "person":
                    cv2.putText(frame, f"{nombre} {conf:.2f}", (int(x1 * VW) + 4, max(int(y1 * VH) - 8, 18)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
            k = int(V["pred"][i])
            borde = COLOR_RGB["safe_drive"] if k == SEGURA else ((200, 35, 40) if k in CLASES_CELULAR_IDX else (214, 137, 16))
        else:
            borde = (70, 76, 88)
        lienzo[VY:VY + VH, VX:VX + VW] = frame
        cv2.rectangle(lienzo, (VX - 3, VY - 3), (VX + VW + 2, VY + VH + 2), borde[::-1], 6)
        cv2.rectangle(lienzo, (VX, VY), (VX + 330, VY + 34), (0, 0, 0), -1)
        cv2.putText(lienzo, f"t = {f / fps:6.1f} s   fotograma {f}", (VX + 8, VY + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        clave = (i, int(gt[f]))
        if clave != clave_panel:
            panel_bgr, clave_panel = panel(i, int(gt[f]), f), clave
        lienzo[PY:PY + PH, PX:PX + PW] = panel_bgr

        xf = x_de(f)
        lienzo[FILA_PR:FILA_PR + ALTO_FILA + 1, BX:xf + 1] = pred_bgr[FILA_PR:FILA_PR + ALTO_FILA + 1, BX:xf + 1]
        cv2.line(lienzo, (xf, FILA_GT - 8), (xf, FILA_PR + ALTO_FILA + 6), (255, 255, 255), 2)

        escritor.write(lienzo)
        if f in capturas:
            cv2.imwrite(str(CARPETA / "capturas" / f"interfaz_{capturas[f]}_{int(f / fps)}s.png"), lienzo)
        if args.mostrar:
            cv2.imshow("Demo en tiempo real (q para salir)", cv2.resize(lienzo, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if (f - f_ini) % 1500 == 0:
            print(f"  {f - f_ini}/{f_fin - f_ini + 1} fotogramas")
    cap.release()
    escritor.release()
    if args.mostrar:
        cv2.destroyAllWindows()
    print(f"Video guardado: {ruta_salida}")



if __name__ == "__main__":
    grab = buscar_grabacion(args.grabacion)
    print(f"Grabacion {grab['grabacion']} | sujeto {grab['sujeto']} | {grab['setup']} | {grab['clima']} | "
          f"frame_shift {grab['frame_shift']}")
    if not args.solo_render:
        inferencia_continua(grab)

    cap = cv2.VideoCapture(grab["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    V = cargar_ventanas()
    gt = anotacion_por_fotograma(grab["json"], total, int(grab["frame_shift"] or 0))
    M, decision, ventana_vigente = calcular_metricas(V, gt, fps)
    matriz = escribir_resumen(M)
    figuras(V, M, gt, decision, matriz, fps)
    if not args.sin_video:
        render_video(grab, V, M, gt, decision, ventana_vigente, fps)
    print(f"\nTodo en: {CARPETA.resolve()}")
