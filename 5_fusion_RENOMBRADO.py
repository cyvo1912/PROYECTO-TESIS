import os
import sys
import csv
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": 100, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "legend.fontsize": 8, "font.size": 10,
})

from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    roc_curve, auc, accuracy_score, f1_score,
)

from config_sesiones import EXPERIMENTOS, filtrar_manifiesto

# ============================================================
# SCRIPT 5 (v2) - EVALUACION LOSO: SOLO V-JEPA, SOLO YOLO y FUSION (ABLATION)
# ------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--experimento", default="ampliado_total", choices=list(EXPERIMENTOS))
parser.add_argument("--yolo", default="yolo11n", help="nombre usado en 4_evidencia_yolo.py")
parser.add_argument("--embeddings", default="embeddings_vjepa")
parser.add_argument("--figuras-todas", action="store_true",
                    help="graficos completos tambien para solo_vjepa, solo_yolo y vjepa_yolo_ext")
# POR DEFECTO = PROTOCOLO DE LA VERSION 1 (prueba con originales + aumentados, sin pesos por clase).
# Las mejoras son opcionales: --solo-originales y --con-pesos.
parser.add_argument("--solo-originales", action="store_true")
parser.add_argument("--con-pesos", action="store_true")
args = parser.parse_args()
args.test_con_aug = not args.solo_originales
args.sin_pesos = not args.con_pesos

MANIFIESTO_CLIPS = os.path.join("clips_vjepa", "manifiesto_clips.csv")
EVIDENCIA_YOLO = os.path.join("clips_vjepa", f"evidencia_yolo_{args.yolo}.csv")
CARPETA_REPORTES = "reportes_fusion"            # igual que en la v1
if os.path.isdir(CARPETA_REPORTES) and os.listdir(CARPETA_REPORTES):
    print(f"[!] '{CARPETA_REPORTES}' ya tiene archivos (¿de la v1?). Se sobrescribiran los de igual nombre.")
    print("    Si son de la primera corrida, detén con Ctrl+C y muévelos antes a otra carpeta.\n")
os.makedirs(CARPETA_REPORTES, exist_ok=True)

EPOCAS = 200
LR = 0.01
WEIGHT_DECAY = 1e-3
SEMILLA = 42

CAMPOS_CELULAR = ["celular_detectado", "frac_frames_con_celular", "conf_promedio",
                  "conf_max", "cx_promedio", "cy_promedio", "area_promedio"]
CAMPOS_EXTRA = ["bebida_detectada", "frac_frames_con_bebida", "bebida_conf_max",
                "personas_max", "personas_promedio"]


def leer_csv(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if not os.path.exists(EVIDENCIA_YOLO):
    raise SystemExit(f"[ERROR] No existe {EVIDENCIA_YOLO}. Corre: python 4_evidencia_yolo.py {args.yolo}")

filas = filtrar_manifiesto(leer_csv(MANIFIESTO_CLIPS), args.experimento)
evidencia = {f["clip_id"]: f for f in leer_csv(EVIDENCIA_YOLO)}

X_v, X_cel, X_ext, y_texto, sujetos, es_aug = [], [], [], [], [], []
sin_emb = sin_evid = 0
for fila in filas:
    ruta_npy = os.path.join(args.embeddings, f"{fila['clip_id']}.npy")
    if not os.path.exists(ruta_npy):
        sin_emb += 1
        continue
    ev = evidencia.get(fila["clip_id"])
    if ev is None:
        sin_evid += 1
        continue
    X_v.append(np.load(ruta_npy))
    X_cel.append([float(ev[c]) for c in CAMPOS_CELULAR])
    X_ext.append([float(ev[c]) for c in CAMPOS_EXTRA])
    y_texto.append(fila["clase"])
    sujetos.append(fila["sujeto"])
    es_aug.append(fila["aumentado"] == "True")

if sin_emb:
    print(f"[!] {sin_emb} clips sin embedding, se omiten.")
if sin_evid:
    print(f"[!] {sin_evid} clips sin evidencia YOLO, se omiten.")
if not X_v:
    raise SystemExit("[ERROR] No quedaron clips. Revisa manifiesto, embeddings y evidencia.")

X_v, X_cel, X_ext = np.stack(X_v), np.array(X_cel), np.array(X_ext)
sujetos, es_aug = np.array(sujetos), np.array(es_aug)

# Clases en el ORDEN definido por el experimento (no alfabetico): estable entre corridas.
clases = [c for c in EXPERIMENTOS[args.experimento]["clases"] if c in set(y_texto)]
indice = {c: i for i, c in enumerate(clases)}
y = np.array([indice[t] for t in y_texto])
n_clases = len(clases)

VARIANTES = {
    "solo_vjepa":         X_v,
    "solo_yolo":          np.concatenate([X_cel, X_ext], axis=1),
    "vjepa_yolo": np.concatenate([X_v, X_cel], axis=1),
    "vjepa_yolo_ext":     np.concatenate([X_v, X_cel, X_ext], axis=1),
}

print(f"Experimento: {args.experimento} | YOLO: {args.yolo} | sujetos: {len(set(sujetos))} | "
      f"clips: {len(y)} ({int(es_aug.sum())} aumentados)")
print("Clips por clase (originales / total):")
for c in clases:
    m = y == indice[c]
    print(f"  {c:<24s}{int((m & ~es_aug).sum()):>6} /{int(m.sum()):>6}")
print(f"Prueba con: {'originales + aumentados' if args.test_con_aug else 'solo originales'} | "
      f"pesos por clase: {'no' if args.sin_pesos else 'si'}\n")


class ProbeLineal(nn.Module):
    def __init__(self, dim_entrada, n_clases):
        super().__init__()
        self.capa = nn.Linear(dim_entrada, n_clases)

    def forward(self, x):
        return self.capa(x)


def pesos_por_clase(y_train):
    conteos = np.bincount(y_train, minlength=n_clases).astype(np.float64)
    pesos = np.zeros(n_clases)
    presentes = conteos > 0
    pesos[presentes] = len(y_train) / (presentes.sum() * conteos[presentes])
    return torch.tensor(pesos, dtype=torch.float32)


def entrenar_fold(X_train, y_train, X_test, y_test):
    torch.manual_seed(SEMILLA)                       # misma inicializacion en todas las variantes
    modelo = ProbeLineal(X_train.shape[1], n_clases)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    pesos = None if args.sin_pesos else pesos_por_clase(y_train)

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    Xte = torch.tensor(X_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    perdidas_train, perdidas_test, accs_test = [], [], []
    for _ in range(EPOCAS):
        modelo.train()
        optimizador.zero_grad()
        perdida = F.cross_entropy(modelo(Xtr), ytr, weight=pesos)
        perdida.backward()
        optimizador.step()

        modelo.eval()
        with torch.no_grad():
            logits = modelo(Xte)
            perdidas_test.append(F.cross_entropy(logits, yte).item())
            accs_test.append((logits.argmax(1) == yte).float().mean().item())
        perdidas_train.append(perdida.item())

    modelo.eval()
    with torch.no_grad():
        logits = modelo(Xte)
        return (logits.argmax(1).numpy(), torch.softmax(logits, dim=1).numpy(),
                perdidas_train, perdidas_test, accs_test)


def evaluar_loso(X, etiqueta):
    y_true_g, y_pred_g, probas_g = [], [], []
    por_fold, curvas = [], []

    print(f"--- {etiqueta} ---")
    for sujeto_test in sorted(set(sujetos)):
        idx_train = sujetos != sujeto_test
        idx_test = (sujetos == sujeto_test) if args.test_con_aug else ((sujetos == sujeto_test) & ~es_aug)
        if idx_test.sum() == 0 or len(set(y[idx_train])) < 2:
            print(f"  [!] {sujeto_test}: fold sin datos de prueba o de entrenamiento, se omite.")
            continue

        escalador = StandardScaler().fit(X[idx_train])
        preds, probas, p_tr, p_te, acc_ep = entrenar_fold(
            escalador.transform(X[idx_train]), y[idx_train],
            escalador.transform(X[idx_test]), y[idx_test])

        presentes = np.unique(y[idx_test])               # clases que ESTE sujeto realmente tiene
        acc = accuracy_score(y[idx_test], preds)
        f1 = f1_score(y[idx_test], preds, labels=presentes, average="macro", zero_division=0)
        por_fold.append({"sujeto": sujeto_test, "n_test": int(idx_test.sum()),
                         "n_clases_presentes": len(presentes),
                         "accuracy": round(float(acc), 4), "f1_macro": round(float(f1), 4)})
        curvas.append({"sujeto": sujeto_test, "test_loss": p_te, "test_acc": acc_ep})
        print(f"  {sujeto_test:<8s} n={int(idx_test.sum()):>4}  clases={len(presentes):>2}  "
              f"acc={acc:.4f}  f1_macro={f1:.4f}")

        y_true_g.extend(y[idx_test])
        y_pred_g.extend(preds)
        probas_g.append(probas)

    accs = [r["accuracy"] for r in por_fold]
    f1s = [r["f1_macro"] for r in por_fold]
    print(f"  PROMEDIO: acc={np.mean(accs):.4f} +/- {np.std(accs):.4f}   "
          f"f1_macro={np.mean(f1s):.4f} +/- {np.std(f1s):.4f}\n")

    return {"por_fold": por_fold, "curvas": curvas,
            "y_true": np.array(y_true_g), "y_pred": np.array(y_pred_g),
            "probas": np.concatenate(probas_g, axis=0),
            "acc_prom": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "f1_prom": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}



resultados = {nombre: evaluar_loso(X, nombre) for nombre, X in VARIANTES.items()}

print("=" * 72)
print(f"ABLATION - {args.experimento} / {args.yolo}  (promedio entre folds)")
print("=" * 72)
print(f"{'variante':<22s}{'Accuracy':>18s}{'F1-macro':>18s}{'F1 global':>12s}")
filas_csv = []
for nombre, r in resultados.items():
    f1_global = f1_score(r["y_true"], r["y_pred"], labels=list(range(n_clases)),
                         average="macro", zero_division=0)
    print(f"{nombre:<22s}{r['acc_prom']:>9.4f} ±{r['acc_std']:<6.3f}"
          f"{r['f1_prom']:>9.4f} ±{r['f1_std']:<6.3f}{f1_global:>10.4f}")
    filas_csv.append([nombre, r["acc_prom"], r["acc_std"], r["f1_prom"], r["f1_std"], f1_global])

with open(os.path.join(CARPETA_REPORTES, "comparacion_ablation.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variante", "accuracy_prom", "accuracy_std", "f1_macro_prom", "f1_macro_std", "f1_global"])
    w.writerows(filas_csv)

print("\nDiferencia de F1-macro por fold vs solo_vjepa (prueba de Wilcoxon pareada):")
base = {r["sujeto"]: r["f1_macro"] for r in resultados["solo_vjepa"]["por_fold"]}
for nombre, r in resultados.items():
    if nombre == "solo_vjepa":
        continue
    comunes = [(r_["f1_macro"], base[r_["sujeto"]]) for r_ in r["por_fold"] if r_["sujeto"] in base]
    d = np.array([a - b for a, b in comunes])
    try:
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    print(f"  {nombre:<22s} diff media={d.mean():+.4f}  mejora en {int((d > 0).sum())}/{len(d)} folds  p={p:.3f}")


etiquetas_idx = list(range(n_clases))


def guardar_matriz(y_true, y_pred, titulo, ruta):
    cm_abs = confusion_matrix(y_true, y_pred, labels=etiquetas_idx)
    cm_norm = confusion_matrix(y_true, y_pred, labels=etiquetas_idx, normalize="true")
    cm_norm = np.nan_to_num(cm_norm)                  # clase sin soporte -> fila de ceros
    ancho = max(13, n_clases * 1.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ancho, ancho * 0.5))
    ConfusionMatrixDisplay(cm_abs, display_labels=clases).plot(
        ax=ax1, cmap="Blues", xticks_rotation=60, colorbar=True, values_format="d")
    ax1.set_title("Valores absolutos")
    ax1.grid(False)
    ConfusionMatrixDisplay(cm_norm, display_labels=clases).plot(
        ax=ax2, cmap="Blues", xticks_rotation=60, colorbar=True, values_format=".2f")
    ax2.set_title("Normalizada (por clase real)")
    ax2.set_ylabel("")
    ax2.grid(False)
    fig.suptitle(titulo, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()


def guardar_roc(y_true, probas, titulo, ruta):
    paleta = plt.get_cmap("tab20").colors
    fig, ax = plt.subplots(figsize=(8, 6))
    aucs = []
    for i, clase in enumerate(clases):
        positivos = (y_true == i)
        if positivos.sum() == 0 or positivos.all():
            continue                                   # sin positivos o sin negativos: no hay ROC
        fpr, tpr, _ = roc_curve(positivos.astype(int), probas[:, i])
        a = auc(fpr, tpr)
        aucs.append(a)
        ax.plot(fpr, tpr, color=paleta[i % len(paleta)], linewidth=2, label=f"{clase} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1, label="Azar (AUC=0.5)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(f"{titulo}\nAUC promedio: {np.mean(aucs):.3f}")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()


def guardar_curvas(curvas, titulo, ruta):
    paleta = plt.get_cmap("tab20").colors
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(13, 5))
    for i, fold in enumerate(curvas):
        color = paleta[i % len(paleta)]
        ax_l.plot(fold["test_loss"], color=color, linewidth=1.3, label=f"Fold {i} ({fold['sujeto']})")
        ax_a.plot(fold["test_acc"], color=color, linewidth=1.3)
    ax_l.set_title("Val Loss por Fold")
    ax_l.set_xlabel("Época")
    ax_l.set_ylabel("Loss")
    ax_a.set_title("Val Accuracy por Fold")
    ax_a.set_xlabel("Época")
    ax_a.set_ylabel("Accuracy")
    ax_l.legend(loc="upper right", fontsize=6, frameon=False, ncol=2)
    fig.suptitle(titulo, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()


NOMBRE_ARCHIVO = {"solo_vjepa": "solo_vjepa", "vjepa_yolo": "fusion"}
for nombre, r in resultados.items():
    if nombre not in NOMBRE_ARCHIVO and not args.figuras_todas:
        continue
    sufijo = NOMBRE_ARCHIVO.get(nombre, nombre)
    guardar_curvas(r["curvas"], f"Folds LOSO — {nombre}",
                   os.path.join(CARPETA_REPORTES, f"curvas_loss_accuracy_{sufijo}.png"))
    if nombre == "solo_vjepa" and not args.figuras_todas:
        continue
    guardar_matriz(r["y_true"], r["y_pred"], f"Matriz de confusión — {nombre} (LOSO, {args.experimento})",
                   os.path.join(CARPETA_REPORTES, f"matriz_confusion_{sufijo}.png"))
    guardar_roc(r["y_true"], r["probas"], f"Curvas ROC — {nombre} (LOSO, {args.experimento})",
                os.path.join(CARPETA_REPORTES, f"curvas_roc_auc_{sufijo}.png"))
    reporte = classification_report(r["y_true"], r["y_pred"], labels=etiquetas_idx,
                                    target_names=clases, digits=3, zero_division=0)
    with open(os.path.join(CARPETA_REPORTES, f"reporte_clasificacion_{sufijo}.txt"), "w", encoding="utf-8") as f:
        f.write(reporte)

print(f"\nReportes guardados en: {CARPETA_REPORTES}/")
print("(comparacion_ablation.csv es el resultado clave del experimento)")
