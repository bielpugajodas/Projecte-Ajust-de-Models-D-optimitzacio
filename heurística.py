"""Heurística d'inserció per a VRPTW amb prioritats.

Llegeix el CSV generat per pipeline_agregació.py (columna PRIORITY) i construeix
rutes afegint els clients un a un, en la posició factible de menor cost.

Cost d'una solució:   alfa * distància total  +  beta * sum(w_i * t_i)
amb w_i = 6 - PRIORITY_i i t_i = instant en què comença el servei al client i.

Ús:
    python heuristica.py instancia_prioritat.csv
    python heuristica.py instancia_prioritat.csv --alfa 1 --beta 0.01 --ordre mixt
"""

import argparse
import csv
import math
import random

EPS = 1e-9
MAX_PRIORITAT = 5


# ---------------------------------------------------------------- lectura --

def llegir_instancia(path, capacitat, vehicles):
    """Llegeix el CSV i retorna un diccionari amb les dades indexades per CUST_NO.

    Args:
        path: Ruta del CSV amb les columnes de la pipeline.
        capacitat: Capacitat Q de cada vehicle.
        vehicles: Nombre màxim de vehicles K.

    Returns:
        Diccionari amb llistes x, y, q, a, d, s, p, w, la matriu de distàncies D
        i els paràmetres Q, K i n (nombre de clients).
    """
    files = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            files.append(r)
    files.sort(key=lambda r: int(r["CUST_NO"]))
    ids = [int(r["CUST_NO"]) for r in files]
    if ids != list(range(len(ids))):
        raise ValueError("Els CUST_NO han de ser 0..n sense forats (0 = dipòsit).")

    inst = {
        "x": [float(r["XCOORD"]) for r in files],
        "y": [float(r["YCOORD"]) for r in files],
        "q": [float(r["DEMAND"]) for r in files],
        "a": [float(r["READY_TIME"]) for r in files],
        "d": [float(r["DUE_DATE"]) for r in files],
        "s": [float(r["SERVICE_TIME"]) for r in files],
        "p": [int(r["PRIORITY"]) for r in files],
        "Q": float(capacitat),
        "K": int(vehicles),
        "n": len(files) - 1,
    }
    inst["w"] = [0 if i == 0 else MAX_PRIORITAT + 1 - inst["p"][i] for i in range(len(files))]
    xs, ys = inst["x"], inst["y"]
    inst["D"] = [[math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(len(files))]
                 for i in range(len(files))]
    return inst


# ------------------------------------------------------------- simulació --

def simular_ruta(ruta, inst):
    """Simula una ruta (llista de clients, sense dipòsit) des de l'instant 0.

    Args:
        ruta: Llista d'identificadors de client en l'ordre de visita.
        inst: Dades de la instància.

    Returns:
        None si la ruta no és factible (capacitat o finestres). Si ho és, una
        tupla (distància, suma w_i * t_i, llista d'instants d'inici de servei).
    """
    D, a, d, s, q, w = inst["D"], inst["a"], inst["d"], inst["s"], inst["q"], inst["w"]
    temps, pos, carrega, distancia, pond = 0.0, 0, 0.0, 0.0, 0.0
    inicis = []
    for c in ruta:
        carrega += q[c]
        if carrega > inst["Q"] + EPS:
            return None
        arribada = temps + D[pos][c]
        inici = max(arribada, a[c])          # si arriba aviat, espera
        if inici > d[c] + EPS:               # arriba tard: infactible
            return None
        distancia += D[pos][c]
        pond += w[c] * inici
        inicis.append(inici)
        temps = inici + s[c]
        pos = c
    if temps + D[pos][0] > d[0] + EPS:       # ha de tornar abans del tancament
        return None
    distancia += D[pos][0]
    return distancia, pond, inicis


def cost_ruta(res, alfa, beta):
    """Cost alfa*distància + beta*temps ponderat d'un resultat de simular_ruta."""
    return alfa * res[0] + beta * res[1]


# ------------------------------------------------------------ construcció --

def ordenar_clients(inst, criteri):
    """Ordena els clients segons el criteri d'inserció.

    prioritat: primer PRIORITY (1 abans), desempat per DUE_DATE.
    termini:   només per DUE_DATE.
    mixt:      DUE_DATE / w_i (els prioritaris "semblen" més urgents).
    """
    clients = range(1, inst["n"] + 1)
    if criteri == "prioritat":
        clau = lambda i: (inst["p"][i], inst["d"][i])
    elif criteri == "termini":
        clau = lambda i: (inst["d"][i], inst["p"][i])
    else:
        clau = lambda i: (inst["d"][i] / inst["w"][i], inst["p"][i])
    return sorted(clients, key=clau)


def millor_insercio(rutes, resultats, c, inst, alfa, beta):
    """Millor posició factible (menor increment de cost) per inserir el client c.

    Returns:
        None si no hi ha cap posició factible; si no, (delta, ruta, posició, resultat).
    """
    millor = None
    for r, ruta in enumerate(rutes):
        base = cost_ruta(resultats[r], alfa, beta)
        for pos in range(len(ruta) + 1):
            res = simular_ruta(ruta[:pos] + [c] + ruta[pos:], inst)
            if res is None:
                continue
            delta = cost_ruta(res, alfa, beta) - base
            if millor is None or delta < millor[0]:
                millor = (delta, r, pos, res)
    return millor


def construir_solucio(inst, alfa, beta, criteri):
    """Heurística d'inserció seqüencial.

    Per a cada client, prova totes les posicions de totes les rutes i tria la
    factible amb menor increment de cost. Si no n'hi ha cap, obre una ruta nova.

    Returns:
        Tupla (rutes, no_servits): llista de rutes i clients que no s'han pogut col·locar.
    """
    rutes, resultats = [], []
    no_servits = []
    for c in ordenar_clients(inst, criteri):
        millor = millor_insercio(rutes, resultats, c, inst, alfa, beta)
        if millor is not None:
            _, r, pos, res = millor
            rutes[r].insert(pos, c)
            resultats[r] = res
        else:
            res = simular_ruta([c], inst)
            if res is None or len(rutes) >= inst["K"]:
                no_servits.append(c)
            else:
                rutes.append([c])
                resultats.append(res)
    return rutes, no_servits


# ------------------------------------------------------------ millora --
# Fase 2: cerca local + eliminació de rutes + perturbació iterada (ILS).
# Les solucions es comparen amb la clau (nombre de vehicles, cost objectiu).

def _passada_relocate(rutes, res, inst, alfa, beta):
    """Mou cada client a la millor posició (de qualsevol ruta) si el cost baixa."""
    canvis = 0
    for c in range(1, inst["n"] + 1):
        r1 = next(k for k, r in enumerate(rutes) if c in r)
        i = rutes[r1].index(c)
        sense = rutes[r1][:i] + rutes[r1][i + 1:]
        res_sense = simular_ruta(sense, inst)   # treure un client sempre és factible
        cost1 = cost_ruta(res[r1], alfa, beta)
        millor = None                           # (delta, ruta, posició, res_nou)
        for r2 in range(len(rutes)):
            if r2 == r1:
                base, destí = cost1, sense
            else:
                base = cost1 + cost_ruta(res[r2], alfa, beta)
                destí = rutes[r2]
            for pos in range(len(destí) + 1):
                if r2 == r1 and pos == i:
                    continue
                nou = simular_ruta(destí[:pos] + [c] + destí[pos:], inst)
                if nou is None:
                    continue
                if r2 == r1:
                    delta = cost_ruta(nou, alfa, beta) - base
                else:
                    delta = cost_ruta(res_sense, alfa, beta) + cost_ruta(nou, alfa, beta) - base
                if delta < -1e-7 and (millor is None or delta < millor[0]):
                    millor = (delta, r2, pos, nou)
        if millor is not None:
            _, r2, pos, nou = millor
            rutes[r1] = sense
            res[r1] = res_sense
            if r2 == r1:
                rutes[r1] = sense[:pos] + [c] + sense[pos:]
                res[r1] = nou
            else:
                rutes[r2].insert(pos, c)
                res[r2] = nou
            canvis += 1
    return canvis


def _passada_dues_rutes(rutes, res, inst, alfa, beta):
    """Per a cada parella de rutes prova intercanviar dos clients (swap) i
    intercanviar cues (2-opt*). Aplica la primera millora trobada de cada parella."""
    canvis = 0
    for r1 in range(len(rutes)):
        for r2 in range(r1 + 1, len(rutes)):
            if not rutes[r1] and not rutes[r2]:
                continue
            base = cost_ruta(res[r1], alfa, beta) + cost_ruta(res[r2], alfa, beta)
            trobat = None
            A, B = rutes[r1], rutes[r2]
            candidats = []
            for i in range(len(A)):                      # swap de dos clients
                for j in range(len(B)):
                    candidats.append((A[:i] + [B[j]] + A[i + 1:], B[:j] + [A[i]] + B[j + 1:]))
            for i in range(len(A) + 1):                  # 2-opt*: intercanvi de cues
                for j in range(len(B) + 1):
                    if (i == 0 and j == 0) or (i == len(A) and j == len(B)):
                        continue
                    candidats.append((A[:i] + B[j:], B[:j] + A[i:]))
            for n1, n2 in candidats:
                s1 = simular_ruta(n1, inst)
                if s1 is None:
                    continue
                s2 = simular_ruta(n2, inst)
                if s2 is None:
                    continue
                delta = cost_ruta(s1, alfa, beta) + cost_ruta(s2, alfa, beta) - base
                if delta < -1e-7 and (trobat is None or delta < trobat[0]):
                    trobat = (delta, n1, n2, s1, s2)
            if trobat is not None:
                _, rutes[r1], rutes[r2], res[r1], res[r2] = trobat
                canvis += 1
    return canvis


def cerca_local(rutes, inst, alfa, beta):
    """Aplica relocate, swap i 2-opt* fins que cap operador millora el cost."""
    rutes = [list(r) for r in rutes]
    res = [simular_ruta(r, inst) for r in rutes]
    while True:
        canvis = _passada_relocate(rutes, res, inst, alfa, beta)
        canvis += _passada_dues_rutes(rutes, res, inst, alfa, beta)
        viu = [k for k, r in enumerate(rutes) if r]
        rutes, res = [rutes[k] for k in viu], [res[k] for k in viu]
        if canvis == 0:
            return rutes


def eliminar_rutes(rutes, inst, alfa, beta):
    """Intenta suprimir rutes reinserint els seus clients a les altres (menys vehicles)."""
    rutes = [list(r) for r in rutes]
    while True:
        eliminada = False
        for k in sorted(range(len(rutes)), key=lambda k: len(rutes[k])):
            altres = [list(r) for i, r in enumerate(rutes) if i != k]
            res = [simular_ruta(r, inst) for r in altres]
            ok = True
            for c in sorted(rutes[k], key=lambda c: (inst["p"][c], inst["d"][c])):
                m = millor_insercio(altres, res, c, inst, alfa, beta)
                if m is None:
                    ok = False
                    break
                _, r, pos, nou = m
                altres[r].insert(pos, c)
                res[r] = nou
            if ok:
                rutes, eliminada = altres, True
                break
        if not eliminada:
            return rutes


def clau_solucio(rutes, inst, alfa, beta):
    """Clau de comparació: primer menys vehicles, després menor cost objectiu."""
    cost = sum(cost_ruta(simular_ruta(r, inst), alfa, beta) for r in rutes)
    return (len(rutes), cost)


def _millorar_complet(rutes, inst, alfa, beta, eliminar):
    """Cerca local i (opcionalment) eliminació de rutes, repetides fins estabilitzar-se."""
    rutes = cerca_local(rutes, inst, alfa, beta)
    while eliminar:
        menys = eliminar_rutes(rutes, inst, alfa, beta)
        if len(menys) == len(rutes):
            break
        rutes = cerca_local(menys, inst, alfa, beta)
    return rutes


def _perturbar(rutes, inst, alfa, beta, rng):
    """Treu un grup de clients propers entre si i els reinsereix en la millor posició."""
    n = inst["n"]
    llavor = rng.randint(1, n)
    k = rng.randint(3, max(4, n // 12))
    veins = sorted(range(1, n + 1), key=lambda c: inst["D"][llavor][c])[:k]
    treure = set(veins)
    rutes = [[c for c in r if c not in treure] for r in rutes]
    rutes = [r for r in rutes if r]
    res = [simular_ruta(r, inst) for r in rutes]
    ordre = veins[:]
    rng.shuffle(ordre)
    for c in ordre:
        m = millor_insercio(rutes, res, c, inst, alfa, beta)
        if m is not None:
            _, r, pos, nou = m
            rutes[r].insert(pos, c)
            res[r] = nou
        else:
            rutes.append([c])
            res.append(simular_ruta([c], inst))
    return rutes


def millorar_solucio(rutes, inst, alfa, beta, iteracions=50, llavor=42, eliminar=True):
    """Millora una solució inicial amb cerca local + ILS.

    Args:
        rutes: Solució inicial (llista de rutes).
        iteracions: Nombre de perturbacions de l'ILS (0 = només cerca local).
        llavor: Llavor aleatòria (resultats reproduïbles).
        eliminar: Si és cert, intenta reduir el nombre de vehicles.

    Returns:
        La millor solució trobada (mai pitjor que la inicial).
    """
    rng = random.Random(llavor)
    actual = _millorar_complet(rutes, inst, alfa, beta, eliminar)
    clau_actual = clau_solucio(actual, inst, alfa, beta)
    for _ in range(iteracions):
        cand = _perturbar(actual, inst, alfa, beta, rng)
        if len(cand) > inst["K"]:
            continue
        cand = _millorar_complet(cand, inst, alfa, beta, eliminar)
        clau_cand = clau_solucio(cand, inst, alfa, beta)
        if clau_cand < clau_actual:
            actual, clau_actual = cand, clau_cand
    return actual


# ------------------------------------------------------------ verificació --

def verificar(rutes, inst):
    """Comprovació independent: recalcula tot des de les coordenades.

    Returns:
        Llista de missatges d'error (buida si la solució és vàlida).
    """
    errors = []
    vists = [c for ruta in rutes for c in ruta]
    if sorted(vists) != list(range(1, inst["n"] + 1)):
        errors.append("No tots els clients apareixen exactament una vegada.")
    if len(rutes) > inst["K"]:
        errors.append(f"Hi ha {len(rutes)} rutes i el màxim és {inst['K']}.")
    for k, ruta in enumerate(rutes, start=1):
        if sum(inst["q"][c] for c in ruta) > inst["Q"] + 1e-6:
            errors.append(f"Ruta {k}: supera la capacitat.")
        t, (px, py) = 0.0, (inst["x"][0], inst["y"][0])
        for c in ruta:
            t += math.hypot(inst["x"][c] - px, inst["y"][c] - py)
            t = max(t, inst["a"][c])
            if t > inst["d"][c] + 1e-6:
                errors.append(f"Ruta {k}: client {c} servit a {t:.1f} > termini {inst['d'][c]}.")
            t += inst["s"][c]
            px, py = inst["x"][c], inst["y"][c]
        t += math.hypot(inst["x"][0] - px, inst["y"][0] - py)
        if t > inst["d"][0] + 1e-6:
            errors.append(f"Ruta {k}: torna al dipòsit a {t:.1f} > {inst['d'][0]}.")
    return errors


# ---------------------------------------------------------------- resultats --

def resumir(rutes, inst, alfa, beta):
    """Calcula mètriques globals i per nivell de prioritat."""
    distancia, pond = 0.0, 0.0
    inici = {}
    for ruta in rutes:
        dist, p, inicis = simular_ruta(ruta, inst)
        distancia += dist
        pond += p
        inici.update(dict(zip(ruta, inicis)))
    per_prioritat = {}
    for nivell in range(1, MAX_PRIORITAT + 1):
        cl = [c for c in inici if inst["p"][c] == nivell]
        if cl:
            per_prioritat[nivell] = (
                len(cl),
                sum(inici[c] for c in cl) / len(cl),
                sum(inici[c] - inst["a"][c] for c in cl) / len(cl),
            )
    return {
        "vehicles": len(rutes),
        "distancia": distancia,
        "temps_pond": pond,
        "cost": alfa * distancia + beta * pond,
        "per_prioritat": per_prioritat,
        "inici": inici,
    }


def desar_rutes(rutes, inst, resum, path):
    """Desa les rutes en un CSV (una fila per visita)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "ordre", "client", "prioritat", "ready_time", "inici_servei", "due_date"])
        for k, ruta in enumerate(rutes, start=1):
            for o, c in enumerate(ruta, start=1):
                w.writerow([k, o, c, inst["p"][c], inst["a"][c],
                            round(resum["inici"][c], 2), inst["d"][c]])


def mostrar(rutes, resum):
    """Imprimeix el resum per pantalla."""
    print(f"Vehicles utilitzats: {resum['vehicles']}")
    print(f"Distància total:     {resum['distancia']:.2f}")
    print(f"Σ w·t:               {resum['temps_pond']:.1f}")
    print(f"Cost objectiu:       {resum['cost']:.2f}")
    print("\nPrioritat | clients | inici servei mitjà | espera mitjana (t - READY_TIME)")
    for nivell, (n, t, e) in resum["per_prioritat"].items():
        print(f"    {nivell}     |   {n:3d}   |      {t:8.1f}      |      {e:8.1f}")
    print("\nRutes:")
    for k, ruta in enumerate(rutes, start=1):
        print(f"  {k:2d}: 0 -> " + " -> ".join(map(str, ruta)) + " -> 0")


def main():
    """Punt d'entrada per a la línia de comandes."""
    ap = argparse.ArgumentParser(description="Heurística d'inserció VRPTW amb prioritats.")
    ap.add_argument("input", help="CSV generat per pipeline_agregació.py")
    ap.add_argument("--alfa", type=float, default=1.0, help="Pes de la distància (defecte 1)")
    ap.add_argument("--beta", type=float, default=0.01, help="Pes del temps ponderat (defecte 0.01)")
    ap.add_argument("--capacitat", type=float, default=200, help="Capacitat Q (defecte 200)")
    ap.add_argument("--vehicles", type=int, default=25, help="Màxim de vehicles K (defecte 25)")
    ap.add_argument("--ordre", choices=["prioritat", "termini", "mixt"], default="mixt",
                    help="Ordre d'inserció dels clients (defecte mixt)")
    ap.add_argument("--iteracions", type=int, default=600,
                    help="Iteracions de l'ILS (0 = només cerca local, -1 = sense millora; defecte 600, uns 40 s)")
    ap.add_argument("--llavor", type=int, default=42, help="Llavor de l'ILS (defecte 42)")
    ap.add_argument("--no-eliminar", action="store_true",
                    help="No intentis reduir el nombre de vehicles")
    ap.add_argument("-o", "--sortida", default="solucio_rutes.csv", help="CSV amb les rutes")
    args = ap.parse_args()

    inst = llegir_instancia(args.input, args.capacitat, args.vehicles)
    rutes, no_servits = construir_solucio(inst, args.alfa, args.beta, args.ordre)
    if no_servits:
        print(f"ATENCIÓ: no s'han pogut col·locar {len(no_servits)} clients: {no_servits}")
        return
    inicial = resumir(rutes, inst, args.alfa, args.beta)
    if args.iteracions >= 0:
        rutes = millorar_solucio(rutes, inst, args.alfa, args.beta, args.iteracions,
                                 args.llavor, not args.no_eliminar)
        print(f"Construcció inicial: {inicial['vehicles']} vehicles, "
              f"distància {inicial['distancia']:.2f}, cost {inicial['cost']:.2f}")
        print("Després de la millora:")
    errors = verificar(rutes, inst)
    resum = resumir(rutes, inst, args.alfa, args.beta)
    mostrar(rutes, resum)
    print("\nVerificació:", "OK, solució vàlida." if not errors else "ERRORS")
    for e in errors:
        print("  -", e)
    desar_rutes(rutes, inst, resum, args.sortida)
    print(f"Rutes desades a: {args.sortida}")


if __name__ == "__main__":
    main()
