"""Experiments amb el dataset ampliat: la heurística sobre les 56 instàncies de Solomon.

Per a cada instància (C1, C2, R1, R2, RC1, RC2; 100 clients cadascuna) i per a cada beta:
    * mode "prioritats":       optimitza amb W_i = 6 - PRIORITY (el nostre model)
    * mode "sense_prioritats": optimitza amb W_i = 1 (línia base), però el retard
                               ponderat es mesura igualment amb els pesos reals
Es desa una fila per execució a Resultats/experiments_solomon.csv i un resum per família
i beta a Resultats/resum_families.csv.

Ús:
    python experiments.py                          # tot (56 instàncies x 3 betes x 2 modes)
    python experiments.py --instancies C101 R101 --beta 1 10 --iteracions 50
    python experiments.py --processos 4
"""

import argparse
import csv
import re
import time
from multiprocessing import Pool
from pathlib import Path

from dades import ARREL, carregar_instancia, heuristica, millor_coneguda

CARPETA = ARREL / "Data" / "solomon"


def familia(nom):
    """C101 -> C1, RC205 -> RC2."""
    m = re.match(r"([A-Z]+)(\d)", nom)
    return m.group(1) + m.group(2)


def executar(tasca):
    """Executa la heurística per a una combinació (instància, beta, mode)."""
    nom, beta, mode, iteracions, llavor = tasca
    inst = carregar_instancia(CARPETA / f"{nom}.csv", usar_prioritats=(mode == "prioritats"))
    pes = heuristica.Pesos(1.0, beta, 0.0)
    t0 = time.perf_counter()
    rutes, no_servits = heuristica.construir_solucio(inst, pes, "mixt")
    if no_servits:
        return {"instancia": nom, "beta": beta, "mode": mode, "error": f"{len(no_servits)} sense servir"}
    rutes = heuristica.millorar_solucio(rutes, inst, pes, iteracions, llavor)
    temps = time.perf_counter() - t0
    errors, *_ = heuristica.verificar(rutes, inst, pes)
    if errors:
        return {"instancia": nom, "beta": beta, "mode": mode, "error": "; ".join(errors)}
    r = heuristica.resumir(rutes, inst, pes)
    bks = millor_coneguda(nom)
    fila = {
        "instancia": nom, "familia": familia(nom), "clients": inst["n"], "beta": beta,
        "mode": mode, "vehicles": r["vehicles"], "distancia": r["distancia"],
        "retard_pond": r["retard_pond"], "retard_total": r["retard_total"],
        "tardans": r["tardans"],
        # cost del NOSTRE model (pesos reals), per poder comparar els dos modes
        "cost_model": r["distancia"] + beta * r["retard_pond"],
        "temps_s": temps, "bks_distancia": bks,
        "desv_bks_%": None if bks is None else 100 * (r["distancia"] - bks) / bks,
    }
    for p in range(1, 6):
        n, pct, mitja, _ = r["per_prioritat"].get(p, (0, 0.0, 0.0, 0.0))
        fila[f"tardans_p{p}_%"] = pct
        fila[f"retard_mitja_p{p}"] = mitja
    return fila


def resum_families(files):
    """Mitjanes per família, beta i mode."""
    grups = {}
    for f in files:
        if "error" in f:
            continue
        grups.setdefault((f["familia"], f["beta"], f["mode"]), []).append(f)
    resum = []
    camps = ["vehicles", "distancia", "retard_pond", "tardans", "cost_model", "temps_s",
             "desv_bks_%", "tardans_p1_%", "tardans_p5_%"]
    for (fam, beta, mode), g in sorted(grups.items()):
        fila = {"familia": fam, "beta": beta, "mode": mode, "instancies": len(g)}
        for c in camps:
            vals = [x[c] for x in g if x.get(c) is not None]
            fila[c] = sum(vals) / len(vals) if vals else None
        resum.append(fila)
    return resum


def desar(files, path):
    claus = list(dict.fromkeys(k for f in files for k in f))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=claus)
        w.writeheader()
        for f in files:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()})


def main():
    ap = argparse.ArgumentParser(description="Heurística sobre totes les instàncies de Solomon.")
    ap.add_argument("--instancies", nargs="*", help="Noms (per defecte, tots els CSV de Data/solomon)")
    ap.add_argument("--beta", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    ap.add_argument("--modes", nargs="+", default=["prioritats", "sense_prioritats"])
    ap.add_argument("--iteracions", type=int, default=30, help="Iteracions ILS per execució")
    ap.add_argument("--llavor", type=int, default=42)
    ap.add_argument("--processos", type=int, default=None, help="Processos en paral·lel")
    ap.add_argument("-o", "--sortida", default=str(ARREL / "Resultats"))
    args = ap.parse_args()

    noms = args.instancies or sorted(p.stem for p in CARPETA.glob("*.csv"))
    tasques = [(n, b, m, args.iteracions, args.llavor)
               for n in noms for b in args.beta for m in args.modes]
    print(f"{len(noms)} instàncies, {len(tasques)} execucions")
    t0 = time.perf_counter()
    files = []
    with Pool(args.processos) as pool:
        for k, f in enumerate(pool.imap_unordered(executar, tasques), 1):
            files.append(f)
            if "error" in f:
                print(f"[{k}/{len(tasques)}] {f['instancia']} beta={f['beta']} {f['mode']}: ERROR {f['error']}")
            else:
                print(f"[{k}/{len(tasques)}] {f['instancia']:6s} beta={f['beta']:<5g} {f['mode']:16s} "
                      f"veh={f['vehicles']:2d} dist={f['distancia']:8.1f} "
                      f"retard_pond={f['retard_pond']:8.1f} ({f['temps_s']:.0f}s)", flush=True)
    files.sort(key=lambda f: (f["instancia"], f["beta"], f["mode"]))
    sortida = Path(args.sortida)
    sortida.mkdir(parents=True, exist_ok=True)
    desar(files, sortida / "experiments_solomon.csv")
    resum = resum_families(files)
    desar(resum, sortida / "resum_families.csv")
    print(f"\nTemps total: {time.perf_counter() - t0:.0f} s")
    print("\nfamília beta  mode              veh   distància  retard_pond  %tard.p1  %tard.p5")
    for r in resum:
        print(f"{r['familia']:6s} {r['beta']:<5g} {r['mode']:16s} {r['vehicles']:5.1f} "
              f"{r['distancia']:10.1f} {r['retard_pond']:11.1f} {r['tardans_p1_%']:8.1f} "
              f"{r['tardans_p5_%']:8.1f}")
    print(f"\nResultats a {sortida}/experiments_solomon.csv i resum_families.csv")


if __name__ == "__main__":
    main()
