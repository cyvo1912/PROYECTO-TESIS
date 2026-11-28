import os
import sys
import csv
import argparse

import numpy as np
import cv2
import torch

# ============================================================
# SCRIPT 3 (v3) - EMBEDDINGS DE V-JEPA 2.1  +  EVALUACION LOSO (opcional)
# ------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--evaluar", action="store_true", help="extraer (si falta) y evaluar con LOSO")
parser.add_argument("--solo-evaluar", action="store_true", help="solo evaluar, sin extraer embeddings")
parser.add_argument("--experimento", default="ampliado_total",
                    help="principal | ampliado_total | ampliado (solo para la evaluacion)")
args = parser.parse_args()

MANIFIESTO_CLIPS = os.path.join("clips_vjepa", "manifiesto_clips.csv")

NOMBRE_MODELO_HUB = "vjepa2_1_vit_base_384"
# Si cambias a un checkpoint mas grande, la cache va a OTRA carpeta para no mezclar embeddings.
CARPETA_EMBEDDINGS = ("embeddings_vjepa" if NOMBRE_MODELO_HUB == "vjepa2_1_vit_base_384"
                      else f"embeddings_{NOMBRE_MODELO_HUB}")
os.makedirs(CARPETA_EMBEDDINGS, exist_ok=True)

IMG_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LIMITE_CLIPS_PRUEBA = None  
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))   

# Probe lineal (identico a la v1)
EPOCAS_PROBE = 200
LR_PROBE = 0.01
WEIGHT_DECAY_PROBE = 1e-3

SEMILLA = 42
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo = None


def cargar_modelo():
    print(f"Usando device: {DEVICE}")
    if DEVICE.type == "cpu":
        print("  [!] Sin GPU detectada: la extraccion de embeddings va a ser mucho mas lenta.")
        print("      Pon LIMITE_CLIPS_PRUEBA = 20 para una corrida corta primero.\n")

    print(f"Cargando V-JEPA 2.1 ({NOMBRE_MODELO_HUB}) via torch.hub...")
    try:
        resultado_carga = torch.hub.load("facebookresearch/vjepa2", NOMBRE_MODELO_HUB)
    except Exception as error:
        print("  [ERROR] No se pudo cargar el modelo via torch.hub.")
        print(f"  Detalle: {error}")
        print("  Si el error menciona localhost:8300, usa preparar_checkpoint_vjepa.py primero.")
        raise

    if isinstance(resultado_carga, (tuple, list)):
        m = resultado_carga[0]
        print(f"  [info] torch.hub devolvio {len(resultado_carga)} objetos; usando el primero (encoder).")
    else:
        m = resultado_carga

    m = m.to(DEVICE).eval()
    print("  [OK] Modelo cargado.\n")
    return m


def leer_manifiesto(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cargar_clip_como_tensor(ruta_clip):
    cap = cv2.VideoCapture(ruta_clip)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        return None

    video = np.stack(frames, axis=0).astype(np.float32) / 255.0   # (T, H, W, C)
    video_t = torch.from_numpy(video).permute(3, 0, 1, 2)          # (C, T, H, W)

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
    return (video_t - mean) / std


def pooling_global(salida):
    if salida.ndim == 2:
        return salida
    return salida.reshape(salida.shape[0], -1, salida.shape[-1]).mean(dim=1)


def extraer_embeddings_en_lote(rutas_clips, mostrar_forma=False):
    tensores, indices_validos = [], []
    for i, ruta in enumerate(rutas_clips):
        t = cargar_clip_como_tensor(ruta)
        if t is not None:
            tensores.append(t)
            indices_validos.append(i)

    if not tensores:
        return {}

    lote = torch.stack(tensores, dim=0).to(DEVICE)  # (B, C, T, H, W)

    with torch.inference_mode():
        salida = modelo(lote)
        if mostrar_forma:
            print(f"  [debug] forma de salida del encoder (lote de {len(tensores)}): {tuple(salida.shape)}")
        embeddings = pooling_global(salida).cpu().numpy()

    return {indices_validos[j]: embeddings[j] for j in range(len(indices_validos))}


filas_todas = leer_manifiesto(MANIFIESTO_CLIPS)
filas = filas_todas
if LIMITE_CLIPS_PRUEBA:
    filas = filas[:LIMITE_CLIPS_PRUEBA]
    print(f"[MODO PRUEBA] Procesando solo los primeros {LIMITE_CLIPS_PRUEBA} clips del manifiesto.\n")

if not args.solo_evaluar:
    print(f"Revisando cache de {len(filas)} clips...")

    pendientes, cache_hits = [], 0
    for fila in filas:
        clip_id = fila["clip_id"]
        if os.path.exists(os.path.join(CARPETA_EMBEDDINGS, f"{clip_id}.npy")):
            cache_hits += 1
            continue
        if not os.path.exists(fila["ruta"]):
            print(f"  [!] Clip no encontrado, se omite: {fila['ruta']}")
            continue
        pendientes.append((clip_id, fila["ruta"]))

    print(f"  {cache_hits} clips ya estaban en cache (no se recalculan).")
    print(f"  {len(pendientes)} clips por procesar, en lotes de {BATCH_SIZE}.\n")

    if pendientes:
        modelo = cargar_modelo()

    primer_lote = True
    for inicio in range(0, len(pendientes), BATCH_SIZE):
        lote = pendientes[inicio:inicio + BATCH_SIZE]
        resultados = extraer_embeddings_en_lote([ruta for (_, ruta) in lote], mostrar_forma=primer_lote)
        primer_lote = False

        for j, (clip_id, ruta_clip) in enumerate(lote):
            if j not in resultados:
                print(f"  [!] No se pudo leer ningun frame de: {ruta_clip}")
                continue
            np.save(os.path.join(CARPETA_EMBEDDINGS, f"{clip_id}.npy"), resultados[j])

        procesados = min(inicio + BATCH_SIZE, len(pendientes))
        if procesados % (BATCH_SIZE * 10) == 0 or procesados == len(pendientes):
            print(f"  {procesados}/{len(pendientes)} clips pendientes procesados")

    total = sum(1 for f in filas if os.path.exists(os.path.join(CARPETA_EMBEDDINGS, f"{f['clip_id']}.npy")))
    print(f"\nEmbeddings disponibles: {total}/{len(filas)} en {CARPETA_EMBEDDINGS}/")

if not (args.evaluar or args.solo_evaluar):
    print("Siguiente paso: python 4_evidencia_yolo.py [modelo]  y luego  python 5_fusion_vjepa_yolo.py")
    print("(Para ver matriz de confusion, reporte y ROC de solo V-JEPA: --evaluar)")
    sys.exit(0)


import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    roc_curve, auc, accuracy_score, f1_score,
)
from config_sesiones import EXPERIMENTOS, filtrar_manifiesto

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 13, "axes.titleweight": "bold",
                     "axes.labelsize": 11, "legend.fontsize": 8, "font.size": 10})

if args.experimento not in EXPERIMENTOS:
    raise SystemExit(f"Experimento desconocido '{args.experimento}'. Opciones: {list(EXPERIMENTOS)}")

CARPETA_REPORTES = "reportes_vjepa"           
RESULTADOS_LOSO = "resultados_loso_vjepa.csv"   
if os.path.isdir(CARPETA_REPORTES) and os.listdir(CARPETA_REPORTES):
    print(f"[!] '{CARPETA_REPORTES}' ya tiene archivos (¿de la v1?). Se sobrescribiran los de igual nombre.")
    print("    Si son de la primera corrida, detén con Ctrl+C y muévelos antes a otra carpeta.\n")
os.makedirs(CARPETA_REPORTES, exist_ok=True)

filas_exp = filtrar_manifiesto(filas_todas, args.experimento)

X, y_texto, sujetos, es_aug = [], [], [], []
for fila in filas_exp:
    ruta_npy = os.path.join(CARPETA_EMBEDDINGS, f"{fila['clip_id']}.npy")
    if not os.path.exists(ruta_npy):
        continue
    X.append(np.load(ruta_npy))
    y_texto.append(fila["clase"])
    sujetos.append(fila["sujeto"])
    es_aug.append(fila["aumentado"] == "True")

if not X:
    raise SystemExit("No hay embeddings para este experimento. Corre primero sin --solo-evaluar.")

X = np.stack(X)
y_texto = np.array(y_texto)
sujetos = np.array(sujetos)
es_aug = np.array(es_aug)

clases = [c for c in EXPERIMENTOS[args.experimento]["clases"] if c in set(y_texto)]
indice = {c: i for i, c in enumerate(clases)}
y_cod = np.array([indice[c] for c in y_texto])
n_clases = len(clases)
ETIQUETAS = list(range(n_clases))

print("\n" + "=" * 60)
print(f"EVALUACION SOLO V-JEPA - experimento '{args.experimento}'")
print("=" * 60)
print(f"  Clips: {len(y_cod)} ({int(es_aug.sum())} aumentados) | sujetos: {len(set(sujetos))} | "
      f"clases: {n_clases}")
for c in clases:
    m = y_cod == indice[c]
    print(f"    {c:<24s}{int((m & ~es_aug).sum()):>6} originales / {int(m.sum()):>6} total")


class ProbeLineal(nn.Module):
    def __init__(self, dim_entrada, n_salidas):
        super().__init__()
        self.capa = nn.Linear(dim_entrada, n_salidas)

    def forward(self, x):
        return self.capa(x)


def entrenar_fold(X_train, y_train, X_test, y_test):
    torch.manual_seed(SEMILLA)
    modelo_probe = ProbeLineal(X_train.shape[1], n_clases)
    optimizador = torch.optim.Adam(modelo_probe.parameters(), lr=LR_PROBE, weight_decay=WEIGHT_DECAY_PROBE)
    funcion_perdida = nn.CrossEntropyLoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    perdidas_train, perdidas_test, accs_test = [], [], []
    for _ in range(EPOCAS_PROBE):
        modelo_probe.train()
        optimizador.zero_grad()
        perdida = funcion_perdida(modelo_probe(X_train_t), y_train_t)
        perdida.backward()
        optimizador.step()

        modelo_probe.eval()
        with torch.no_grad():
            logits_ep = modelo_probe(X_test_t)
            perdidas_test.append(funcion_perdida(logits_ep, y_test_t).item())
            accs_test.append((logits_ep.argmax(dim=1) == y_test_t).float().mean().item())
        perdidas_train.append(perdida.item())

    modelo_probe.eval()
    with torch.no_grad():
        logits = modelo_probe(X_test_t)
        probas = torch.softmax(logits, dim=1).numpy()
        preds = logits.argmax(dim=1).numpy()
    return preds, probas, perdidas_train, perdidas_test, accs_test


sujetos_unicos = sorted(set(sujetos))
print("\n" + "=" * 60)
print(f"LOSO ({len(sujetos_unicos)} folds, 1 por sujeto)")
print("=" * 60)

resultados_por_fold, curvas_por_fold = [], []
y_true_g, y_pred_g, probas_g = [], [], []

for sujeto_test in sujetos_unicos:
    idx_test = sujetos == sujeto_test
    idx_train = ~idx_test

    if len(set(y_cod[idx_train])) < 2 or idx_test.sum() == 0:
        print(f"  [!] {sujeto_test}: fold invalido, se omite.")
        continue

    esc = StandardScaler().fit(X[idx_train])
    preds, probas, p_tr, p_te, acc_ep = entrenar_fold(
        esc.transform(X[idx_train]), y_cod[idx_train], esc.transform(X[idx_test]), y_cod[idx_test])
    curvas_por_fold.append({"sujeto": sujeto_test, "test_loss": p_te, "test_acc": acc_ep})

    y_real = y_cod[idx_test]
    acc = accuracy_score(y_real, preds)
    # F1-macro solo sobre las clases que ese sujeto realmente tiene
    f1 = f1_score(y_real, preds, labels=sorted(set(y_real)), average="macro", zero_division=0)
    print(f"  {sujeto_test:<10s} | n_test={int(idx_test.sum()):>4} | accuracy={acc:.4f} | f1_macro={f1:.4f}")
    resultados_por_fold.append({"sujeto_test": sujeto_test, "n_test": int(idx_test.sum()),
                                "accuracy": round(float(acc), 4), "f1_macro": round(float(f1), 4)})

    y_true_g.extend(y_real)
    y_pred_g.extend(preds)
    probas_g.append(probas)

y_true_g, y_pred_g = np.array(y_true_g), np.array(y_pred_g)
probas_g = np.concatenate(probas_g, axis=0)

accs = [r["accuracy"] for r in resultados_por_fold]
f1s = [r["f1_macro"] for r in resultados_por_fold]
print("\n" + "=" * 60)
print("RESUMEN LOSO (promedio entre folds)")
print("=" * 60)
print(f"  Accuracy : {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
print(f"  F1-macro : {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
print("  Referencia Seminario I (YOLOv8 frame-a-frame): F1-macro = 0.6330")

with open(RESULTADOS_LOSO, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["sujeto_test", "n_test", "accuracy", "f1_macro"])
    w.writeheader()
    w.writerows(resultados_por_fold)

# --- 1) Reporte de clasificacion global ---
reporte = classification_report(y_true_g, y_pred_g, labels=ETIQUETAS, target_names=clases,
                                digits=3, zero_division=0)
print("\n" + "=" * 60)
print("REPORTE DE CLASIFICACION GLOBAL (LOSO, folds combinados)")
print("=" * 60)
print(reporte)
with open(os.path.join(CARPETA_REPORTES, "reporte_clasificacion.txt"), "w", encoding="utf-8") as f:
    f.write(reporte)

cm_abs = confusion_matrix(y_true_g, y_pred_g, labels=ETIQUETAS)
cm_norm = confusion_matrix(y_true_g, y_pred_g, labels=ETIQUETAS, normalize="true")
ancho = max(13, 0.9 * n_clases * 2)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ancho, max(6, 0.6 * n_clases + 3)))
ConfusionMatrixDisplay(cm_abs, display_labels=clases).plot(
    ax=ax1, cmap="Blues", xticks_rotation=60, colorbar=True, values_format="d")
ax1.set_title("Valores absolutos")
ax1.grid(False)
ConfusionMatrixDisplay(cm_norm, display_labels=clases).plot(
    ax=ax2, cmap="Blues", xticks_rotation=60, colorbar=True, values_format=".2f")
ax2.set_title("Normalizada (por clase real)")
ax2.set_ylabel("")
ax2.grid(False)
fig.suptitle(f"Matriz de Confusión — Solo V-JEPA (LOSO, {args.experimento})", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_REPORTES, "matriz_confusion.png"), dpi=200, bbox_inches="tight")
plt.close()

paleta20 = plt.get_cmap("tab20").colors
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))
for i, fold in enumerate(curvas_por_fold):
    color = paleta20[i % len(paleta20)]
    etiqueta = f"Fold {i} ({fold['sujeto']})"
    ax_loss.plot(fold["test_loss"], color=color, linewidth=1.3, label=etiqueta)
    ax_acc.plot(fold["test_acc"], color=color, linewidth=1.3, label=etiqueta)
ax_loss.set_title("Val Loss por Fold")
ax_loss.set_xlabel("Época")
ax_loss.set_ylabel("Loss")
ax_loss.grid(alpha=0.3)
ax_acc.set_title("Val Accuracy por Fold")
ax_acc.set_xlabel("Época")
ax_acc.set_ylabel("Accuracy")
ax_acc.grid(alpha=0.3)
ax_acc.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7, frameon=False)
fig.suptitle(f"Comparación de Folds LOSO — Solo V-JEPA ({args.experimento})", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_REPORTES, "curvas_loss_accuracy.png"), dpi=200, bbox_inches="tight")
plt.close()

y_bin = label_binarize(y_true_g, classes=ETIQUETAS)
fig, ax = plt.subplots(figsize=(7.5, 6))
paleta = plt.get_cmap("tab10").colors
aucs = []
for i, clase in enumerate(clases):
    if y_bin[:, i].sum() == 0:
        continue
    fpr, tpr, _ = roc_curve(y_bin[:, i], probas_g[:, i])
    a = auc(fpr, tpr)
    aucs.append(a)
    ax.plot(fpr, tpr, color=paleta[i % len(paleta)], linewidth=2, label=f"{clase} (AUC={a:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1, label="Azar (AUC=0.5)")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Tasa de falsos positivos")
ax.set_ylabel("Tasa de verdaderos positivos")
ax.set_title(f"Curvas ROC — Solo V-JEPA (LOSO, {args.experimento})\nAUC promedio: {np.mean(aucs):.3f}")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_REPORTES, "curvas_roc_auc.png"), dpi=200, bbox_inches="tight")
plt.close()
print(f"AUC promedio (one-vs-rest): {np.mean(aucs):.4f}")

print(f"\nReportes guardados en: {CARPETA_REPORTES}/")
print("  - reporte_clasificacion.txt")
print("  - matriz_confusion.png")
print("  - curvas_loss_accuracy.png")
print("  - curvas_roc_auc.png")
print("  - resultados_loso_vjepa.csv")
