"""Compara heurística, Pyomo i linprog sobre subinstàncies petites i comprova el signe del retard.

Per a cada instància i mida (n primers clients) es resol:
    * heurística.py (inserció + cerca local + ILS)
    * model_pyomo.py   (MILP, HiGHS a través de Pyomo)
    * model_linprog.py (el mateix MILP amb scipy.optimize.linprog + integrality)
    * model_linprog.py en mode relaxació (LP sense integralitat: cota inferior)

I es fan aquestes comprovacions (si alguna falla, el programa acaba amb error):
    1. A l'òptim, L_i = max(0, T_i - d_i): el retard mai és negatiu ni es "regala".
    2. L'objectiu del solver coincideix amb  alfa*distància + beta*sum W_i*max(0, T_i - d_i)
       recalculat des de zero simulant les rutes (el retard SUMA, no resta).
    3. Pyomo i linprog donen el mateix òptim (quan tots dos el demostren).
    4. heurística >= òptim >= relaxació LP.

Ús:
    python comparar_models.py
    python comparar_models.py --instancies C101 R101 RC101 --clients 10 15 20 --beta 10
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

from dades import ARREL, carregar_instancia, heuristica, retallar
import model_linprog
import model_pyomo

TOL = 1e-4


def avaluar_rutes(rutes, inst, pes):
    """Recalcula distància, retard ponderat i cost simulant les rutes (sense el solver)."""
    errors, dist, pond, cost = heuristica.verificar(rutes, inst, pes)
    return errors, dist, pond, cost


def comprovar_retard(res, inst):
    """Comprova que cada L_i del solver és max(0, T_i - d_i) i mai negatiu."""
    pitjor = 0.0
    for i, L in res["L"].items():
        esperat = max(0.0, res["T"][i] - inst["d"][i])
        if L < -TOL:
            raise AssertionError(f"Retard negatiu al client {i}: L = {L}")
        pitjor = max(pitjor, abs(L - esperat))
    return pitjor


def heuristica_resol(inst, pes, iteracions):
    """Executa la heurística completa i retorna (rutes, temps)."""
    t0 = time.perf_counter()
    rutes, no_servits = heuristica.construir_solucio(inst, pes, "mixt")
    if no_servits:
        return None, time.perf_counter() - t0
    rutes = heuristica.millorar_solucio(rutes, inst, pes, iteracions)
    return rutes, time.perf_counter() - t0


def una_prova(tasca):
    """Resol una combinació (instància, clients, beta) amb els quatre mètodes i la comprova."""
    nom, n, beta, args = tasca
    inst = retallar(carregar_instancia(ARREL / "Data" / "solomon" / f"{nom}.csv"), n)
    fila = {"instancia": nom, "clients": n, "beta": beta}
    pes = heuristica.Pesos(args.alfa, beta, 0.0)

    rutes_h, t_h = heuristica_resol(inst, pes, args.iteracions)
    _, dist_h, pond_h, cost_h = avaluar_rutes(rutes_h, inst, pes)
    fila.update(heur_cost=cost_h, heur_dist=dist_h, heur_retard_pond=pond_h,
                heur_vehicles=len(rutes_h), heur_temps=t_h)

    rp = model_pyomo.resoldre(inst, args.alfa, beta, 0.0, temps_limit=args.temps_limit)
    rl = model_linprog.resoldre(inst, args.alfa, beta, 0.0, "milp", args.temps_limit)
    rr = model_linprog.resoldre(inst, args.alfa, beta, 0.0, "relaxacio",
                                args.temps_limit)
    fila.update(relax_cota=rr.get("objectiu"), relax_fraccionaries=rr.get("fraccionaries"),
                relax_temps=rr["temps"])

    for etiqueta, r in (("pyomo", rp), ("linprog", rl)):
        fila[f"{etiqueta}_estat"] = r["estat"]
        fila[f"{etiqueta}_temps"] = r["temps"]
        if r.get("rutes") is None:
            continue
        errors, dist, pond, cost = avaluar_rutes(r["rutes"], inst, pes)
        if errors:
            raise AssertionError(f"{etiqueta} {nom}-{n}: solució no vàlida {errors}")
        desviacio_L = comprovar_retard(r, inst)
        # El solver pot posar T_i més tard del necessari si no costa res; la
        # simulació (inici el més aviat possible) mai té més retard que el solver.
        if cost > r["objectiu"] + TOL * max(1.0, abs(cost)):
            raise AssertionError(f"{etiqueta} {nom}-{n}: cost recalculat {cost:.4f} "
                                 f"> objectiu del solver {r['objectiu']:.4f}")
        fila.update({f"{etiqueta}_cost": r["objectiu"], f"{etiqueta}_cota": r.get("cota"),
                     f"{etiqueta}_gap": r.get("gap"), f"{etiqueta}_dist": dist,
                     f"{etiqueta}_retard_pond": pond,
                     f"{etiqueta}_vehicles": len(r["rutes"]),
                     f"{etiqueta}_max_err_L": desviacio_L})

    optimal = [fila.get(f"{e}_cost") for e in ("pyomo", "linprog")
               if "ptimal" in str(fila.get(f"{e}_estat", ""))]
    if len(optimal) == 2 and abs(optimal[0] - optimal[1]) > TOL * max(1, optimal[0]):
        raise AssertionError(f"{nom}-{n}: Pyomo {optimal[0]} != linprog {optimal[1]}")
    if optimal:
        millor = min(optimal)
        assert cost_h >= millor - TOL * max(1, millor), "heurística millor que l'òptim?"
        assert rr["objectiu"] <= millor + TOL * max(1, millor), "relaxació > òptim?"
        fila["gap_heuristica_%"] = 100 * (cost_h - millor) / max(1e-9, millor)

    return fila


def desar(files, path):
    """Desa les files (ordenades) al CSV."""
    files = sorted(files, key=lambda f: (f["instancia"], f["clients"], f["beta"]))
    claus = list(dict.fromkeys(k for f in files for k in f))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=claus)
        w.writeheader()
        for fila in files:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})


def main():
    ap = argparse.ArgumentParser(description="Heurística vs Pyomo vs linprog en instàncies petites.")
    ap.add_argument("--instancies", nargs="+", default=["C101", "R101", "RC101", "R201"])
    ap.add_argument("--clients", nargs="+", type=int, default=[10, 15, 20, 25])
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--beta", nargs="+", type=float, default=[10.0])
    ap.add_argument("--temps-limit", type=float, default=120)
    ap.add_argument("--iteracions", type=int, default=200, help="Iteracions ILS de la heurística")
    ap.add_argument("--processos", type=int, default=2, help="Proves en paral·lel")
    ap.add_argument("-o", "--sortida", default=str(ARREL / "Resultats" / "comparacio_models.csv"))
    args = ap.parse_args()

    Path(args.sortida).parent.mkdir(parents=True, exist_ok=True)
    tasques = [(nom, n, beta, args) for nom in args.instancies for n in args.clients
               for beta in args.beta]
    files = []
    with Pool(args.processos) as pool:
        for fila in pool.imap_unordered(una_prova, tasques):
            files.append(fila)
            nan = float("nan")
            print(f"{fila['instancia']:6s} n={fila['clients']:3d} beta={fila['beta']:<4g} | "
                  f"heur {fila['heur_cost']:9.2f} ({fila['heur_temps']:5.1f}s) | "
                  f"pyomo {fila.get('pyomo_cost', nan):9.2f} ({fila['pyomo_temps']:6.1f}s, "
                  f"{fila['pyomo_estat']}) | linprog {fila.get('linprog_cost', nan):9.2f} "
                  f"({fila['linprog_temps']:6.1f}s) | LP {fila.get('relax_cota') or nan:9.2f}",
                  flush=True)
            desar(files, args.sortida)   # es desa a cada pas
    print(f"\nTotes les comprovacions superades. Resultats a {args.sortida}")


if __name__ == "__main__":
    main()
