import json

from config_sesiones import sesiones_listas, CARPETA_CLASE, EXPERIMENTOS

LONGITUD_CLIP = 64
MIN_FRAMES_INTERVALO = LONGITUD_CLIP // 2      # igual que el script 2 (50 % de frames reales)
MAX_CLIPS_POR_INTERVALO = 3

sesiones = sesiones_listas(("s2", "s1"), verbose=False)

# clase -> grabaciones, frames, intervalos, viables, clips estimados
res = {c: {"grab": set(), "frames": 0, "interv": 0, "viables": 0, "clips": 0}
       for c in CARPETA_CLASE}

for s in sesiones:
    with open(s["json"], "r", encoding="utf-8") as f:
        acciones = json.load(f)["openlabel"]["actions"]
    for a in acciones.values():
        tipo = a["type"]
        if tipo not in res:
            continue
        largos = [i["frame_end"] - i["frame_start"] + 1 for i in a.get("frame_intervals", [])]
        viables = [l for l in largos if l >= MIN_FRAMES_INTERVALO]
        r = res[tipo]
        r["grab"].add(s["grabacion"])
        r["frames"] += sum(largos)
        r["interv"] += len(largos)
        r["viables"] += len(viables)
        r["clips"] += sum(min(MAX_CLIPS_POR_INTERVALO, max(1, l // LONGITUD_CLIP)) for l in viables)

print(f"\nGrabaciones leidas: {len(sesiones)}  |  sujetos: {len({s['sujeto'] for s in sesiones})}")
print(f"\nCLASES QUE SE VAN A USAR ({len(CARPETA_CLASE)})")
print(f"{'clase':<24s}{'grab.':>7}{'frames':>9}{'clips~':>8}{'x2 (aug)':>10}")
print("-" * 58)
tot_f = tot_c = 0
for tipo, nombre in CARPETA_CLASE.items():
    r = res[tipo]
    print(f"{nombre:<24s}{len(r['grab']):>7}{r['frames']:>9}{r['clips']:>8}{r['clips'] * 2:>10}")
    tot_f += r["frames"]
    tot_c += r["clips"]
print("-" * 58)
print(f"{'TOTAL':<24s}{'':>7}{tot_f:>9}{tot_c:>8}{tot_c * 2:>10}")

print("\nGRABACIONES POR EXPERIMENTO")
for nombre, e in EXPERIMENTOS.items():
    ok = [s for s in sesiones if s["sesion"] in e["sesiones"]
          and (e["setup"] is None or s["setup"] == e["setup"])]
    print(f"  {nombre:<15s}: {len(ok):>2} grabaciones, {len({s['sujeto'] for s in ok}):>2} sujetos, "
          f"{len(e['clases'])} clases")

print("\nclips~ = estimado maximo antes del filtro de blur y de la augmentation; 'x2' = con augmentation.")
