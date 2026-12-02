"""Heurística per a VRPTW amb finestres toves i penalització ponderada del retard.

Model (document del projecte):
    min  alfa * sum(C_ij * X_ij)  +  beta * sum(W_i * L_i)  +  gamma * (nombre de vehicles)
    L_i = max(0, T_i - DUE_DATE_i)      retard del client i
    W_i = 6 - PRIORITY_i                pes de la prioritat (1 -> 5, 5 -> 1)

Restriccions dures: cada client una vegada, capacitat Q, com a màxim K vehicles,
no començar abans de READY_TIME (s'espera) i tornar al dipòsit abans de DUE_DATE del dipòsit.
La finestra superior (DUE_DATE) és tova: es pot arribar tard, però es penalitza.

Fases:
    1. Construcció: inserció seqüencial (cost d'inserció que inclou el retard ponderat).
    2. Millora: cerca local (relocate, swap, 2-opt*) + eliminació de rutes + ILS.

Ús:
    python heuristica.py instancia_prioritat.csv
    python heuristica.py instancia_prioritat.csv --beta 100 --ordre mixt
"""

import argparse
import csv
import math
import random
from collections import namedtuple

EPS = 1e-9
MAX_PRIORITAT = 5
Pesos = namedtuple("Pesos", ["alfa", "beta", "gamma"])


# ---------------------------------------------------------------- lectura --

def llegir_instancia(path, capacitat, vehicles, usar_prioritats=True):
    """Llegeix el CSV de la pipeline i retorna les dades indexades per CUST_NO.

    Args:
        path: Ruta del CSV amb les columnes de la pipeline (inclosa PRIORITY).
        capacitat: Capacitat Q de cada vehicle.
        vehicles: Nombre màxim de vehicles K.
        usar_prioritats: Si és fals, l'optimització tracta tots els clients amb pes 1
            (línia base "sense prioritats"); els pesos reals es guarden a w_real
            per poder avaluar igualment el retard ponderat.

    Returns:
        Diccionari amb x, y, q, a, d, s, p, w, w_real, la matriu D, Q, K i n.
    """
    with open(path, newline="", encoding="utf-8") as f:
        files = sorted(csv.DictReader(f), key=lambda r: int(r["CUST_NO"]))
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
    n = inst["n"]
    inst["w_real"] = [0] + [MAX_PRIORITAT + 1 - inst["p"][i] for i in range(1, n + 1)]
    inst["w"] = inst["w_real"] if usar_prioritats else [0] + [1] * n
    xs, ys = inst["x"], inst["y"]
    inst["D"] = [[math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(n + 1)]
                 for i in range(n + 1)]
    return inst


# ------------------------------------------------------------- simulació --

def simular_ruta(ruta, inst):
    """Simula una ruta (llista de clients, sense dipòsit) des de l'instant 0.

    Si s'arriba abans de READY_TIME s'espera; si s'arriba després de DUE_DATE el
    retard no fa la ruta infactible, sinó que es penalitza (finestra tova).

    Args:
        ruta: Llista d'identificadors de client en l'ordre de visita.
        inst: Dades de la instància.

    Returns:
        None si la ruta incompleix la capacitat o no torna al dipòsit a temps.
        Si és factible, tupla (distància, sum w_i * L_i, instants d'inici de servei).
    """
    D, a, d, s, q, w = inst["D"], inst["a"], inst["d"], inst["s"], inst["q"], inst["w"]
    temps, pos, carrega, distancia, pond = 0.0, 0, 0.0, 0.0, 0.0
    inicis = []
    for c in ruta:
        carrega += q[c]
        if carrega > inst["Q"] + EPS:
            return None
        inici = max(temps + D[pos][c], a[c])     # si arriba aviat, espera
        pond += w[c] * max(0.0, inici - d[c])    # retard ponderat (finestra tova)
        distancia += D[pos][c]
        inicis.append(inici)
        temps = inici + s[c]
        pos = c
    if temps + D[pos][0] > d[0] + EPS:           # horitzó de planificació (dur)
        return None
    distancia += D[pos][0]
    return distancia, pond, inicis


def cost_ruta(res, pes):
    """Cost d'una ruta: alfa*distància + beta*retard ponderat (+ gamma si no és buida)."""
    return pes.alfa * res[0] + pes.beta * res[1] + (pes.gamma if res[2] else 0.0)


def cost_total(rutes, inst, pes):
    """Cost objectiu d'un conjunt de rutes."""
    return sum(cost_ruta(simular_ruta(r, inst), pes) for r in rutes)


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


def millor_insercio(rutes, resultats, c, inst, pes, nova=True):
    """Millor opció per col·locar el client c: la posició amb menor increment de cost.

    Args:
        nova: Si és cert, també es considera obrir una ruta nova (si no se supera K).

    Returns:
        None si no hi ha cap opció; si no, (delta, ruta, posició, resultat), on
        ruta == len(rutes) indica una ruta nova.
    """
    millor = None
    for r, ruta in enumerate(rutes):
        base = cost_ruta(resultats[r], pes)
        for pos in range(len(ruta) + 1):
            res = simular_ruta(ruta[:pos] + [c] + ruta[pos:], inst)
            if res is None:
                continue
            delta = cost_ruta(res, pes) - base
            if millor is None or delta < millor[0]:
                millor = (delta, r, pos, res)
    if nova and len(rutes) < inst["K"]:
        res = simular_ruta([c], inst)
        if res is not None:
            delta = cost_ruta(res, pes)
            if millor is None or delta < millor[0]:
                millor = (delta, len(rutes), 0, res)
    return millor


def aplicar_insercio(rutes, resultats, c, opcio):
    """Executa una inserció retornada per millor_insercio."""
    _, r, pos, res = opcio
    if r == len(rutes):
        rutes.append([c])
        resultats.append(res)
    else:
        rutes[r].insert(pos, c)
        resultats[r] = res


def construir_solucio(inst, pes, criteri):
    """Heurística d'inserció seqüencial amb el cost del model (distància + retard ponderat).

    Returns:
        Tupla (rutes, no_servits): llista de rutes i clients que no s'han pogut col·locar.
    """
    rutes, resultats, no_servits = [], [], []
    for c in ordenar_clients(inst, criteri):
        opcio = millor_insercio(rutes, resultats, c, inst, pes)
        if opcio is None:
            no_servits.append(c)
        else:
            aplicar_insercio(rutes, resultats, c, opcio)
    return rutes, no_servits


# ------------------------------------------------------------ millora --

def _passada_relocate(rutes, res, inst, pes):
    """Mou cada client a la millor posició (de qualsevol ruta) si el cost baixa."""
    canvis = 0
    for c in range(1, inst["n"] + 1):
        r1 = next(k for k, r in enumerate(rutes) if c in r)
        i = rutes[r1].index(c)
        sense = rutes[r1][:i] + rutes[r1][i + 1:]
        res_sense = simular_ruta(sense, inst)   # treure un client mai empitjora els temps
        cost1 = cost_ruta(res[r1], pes)
        millor = None                           # (delta, ruta, posició, res_nou)
        for r2 in range(len(rutes)):
            if r2 == r1:
                base, destí = cost1, sense
            else:
                base = cost1 + cost_ruta(res[r2], pes)
                destí = rutes[r2]
            for pos in range(len(destí) + 1):
                if r2 == r1 and pos == i:
                    continue
                nou = simular_ruta(destí[:pos] + [c] + destí[pos:], inst)
                if nou is None:
                    continue
                if r2 == r1:
                    delta = cost_ruta(nou, pes) - base
                else:
                    delta = cost_ruta(res_sense, pes) + cost_ruta(nou, pes) - base
                if delta < -1e-7 and (millor is None or delta < millor[0]):
                    millor = (delta, r2, pos, nou)
        if millor is not None:
            _, r2, pos, nou = millor
            if r2 == r1:
                rutes[r1] = sense[:pos] + [c] + sense[pos:]
                res[r1] = nou
            else:
                rutes[r1], res[r1] = sense, res_sense
                rutes[r2].insert(pos, c)
                res[r2] = nou
            canvis += 1
    return canvis


def _passada_dues_rutes(rutes, res, inst, pes):
    """Per a cada parella de rutes prova swap (intercanvi de dos clients) i 2-opt*
    (intercanvi de cues) i aplica la millor millora trobada de la parella."""
    canvis = 0
    for r1 in range(len(rutes)):
        for r2 in range(r1 + 1, len(rutes)):
            base = cost_ruta(res[r1], pes) + cost_ruta(res[r2], pes)
            A, B = rutes[r1], rutes[r2]
            candidats = []
            for i in range(len(A)):
                for j in range(len(B)):
                    candidats.append((A[:i] + [B[j]] + A[i + 1:], B[:j] + [A[i]] + B[j + 1:]))
            for i in range(len(A) + 1):
                for j in range(len(B) + 1):
                    if (i == 0 and j == 0) or (i == len(A) and j == len(B)):
                        continue
                    candidats.append((A[:i] + B[j:], B[:j] + A[i:]))
            trobat = None
            for n1, n2 in candidats:
                s1 = simular_ruta(n1, inst)
                if s1 is None:
                    continue
                s2 = simular_ruta(n2, inst)
                if s2 is None:
                    continue
                delta = cost_ruta(s1, pes) + cost_ruta(s2, pes) - base
                if delta < -1e-7 and (trobat is None or delta < trobat[0]):
                    trobat = (delta, n1, n2, s1, s2)
            if trobat is not None:
                _, rutes[r1], rutes[r2], res[r1], res[r2] = trobat
                canvis += 1
    return canvis


def cerca_local(rutes, inst, pes):
    """Aplica relocate, swap i 2-opt* fins que cap operador millora el cost."""
    rutes = [list(r) for r in rutes]
    res = [simular_ruta(r, inst) for r in rutes]
    while True:
        canvis = _passada_relocate(rutes, res, inst, pes)
        canvis += _passada_dues_rutes(rutes, res, inst, pes)
        viu = [k for k, r in enumerate(rutes) if r]
        rutes, res = [rutes[k] for k in viu], [res[k] for k in viu]
        if canvis == 0:
            return rutes


def eliminar_rutes(rutes, inst, pes):
    """Suprimeix rutes reinserint els seus clients a les altres, només si el cost total baixa."""
    rutes = [list(r) for r in rutes]
    while True:
        actual = cost_total(rutes, inst, pes)
        for k in sorted(range(len(rutes)), key=lambda k: len(rutes[k])):
            altres = [list(r) for i, r in enumerate(rutes) if i != k]
            res = [simular_ruta(r, inst) for r in altres]
            ok = True
            for c in sorted(rutes[k], key=lambda c: (inst["p"][c], inst["d"][c])):
                opcio = millor_insercio(altres, res, c, inst, pes, nova=False)
                if opcio is None:
                    ok = False
                    break
                aplicar_insercio(altres, res, c, opcio)
            if ok and cost_total(altres, inst, pes) < actual - 1e-7:
                rutes = altres
                break
        else:
            return rutes


def _millorar_complet(rutes, inst, pes, eliminar):
    """Cerca local i (opcionalment) eliminació de rutes, repetides fins estabilitzar-se."""
    rutes = cerca_local(rutes, inst, pes)
    while eliminar:
        menys = eliminar_rutes(rutes, inst, pes)
        if len(menys) == len(rutes):
            break
        rutes = cerca_local(menys, inst, pes)
    return rutes


def _perturbar(rutes, inst, pes, rng):
    """Treu un grup de clients propers entre si i els reinsereix en la millor posició.

    Returns:
        Les noves rutes, o None si algun client no s'ha pogut reinserir.
    """
    n = inst["n"]
    llavor = rng.randint(1, n)
    k = rng.randint(3, max(4, n // 12))
    veins = sorted(range(1, n + 1), key=lambda c: inst["D"][llavor][c])[:k]
    treure = set(veins)
    rutes = [r for r in ([c for c in r if c not in treure] for r in rutes) if r]
    res = [simular_ruta(r, inst) for r in rutes]
    rng.shuffle(veins)
    for c in veins:
        opcio = millor_insercio(rutes, res, c, inst, pes)
        if opcio is None:
            return None
        aplicar_insercio(rutes, res, c, opcio)
    return rutes


def millorar_solucio(rutes, inst, pes, iteracions=600, llavor=42, eliminar=True):
    """Millora una solució inicial amb cerca local + ILS (només accepta millores).

    Args:
        iteracions: Nombre de perturbacions de l'ILS (0 = només cerca local).
        llavor: Llavor aleatòria (resultats reproduïbles).
        eliminar: Si és cert, intenta suprimir rutes quan això baixa el cost.

    Returns:
        La millor solució trobada (mai pitjor que la inicial).
    """
    rng = random.Random(llavor)
    actual = _millorar_complet(rutes, inst, pes, eliminar)
    cost_actual = cost_total(actual, inst, pes)
    for _ in range(iteracions):
        cand = _perturbar(actual, inst, pes, rng)
        if cand is None:
            continue
        cand = _millorar_complet(cand, inst, pes, eliminar)
        cost_cand = cost_total(cand, inst, pes)
        if cost_cand < cost_actual - 1e-9:
            actual, cost_actual = cand, cost_cand
    return actual


# ------------------------------------------------------------ verificació --

def verificar(rutes, inst, pes):
    """Comprovació independent: recalcula tot des de les coordenades.

    Returns:
        Tupla (errors, distància, retard ponderat, cost) recalculats sense reutilitzar
        la matriu de distàncies ni simular_ruta. Errors és una llista buida si és vàlida.
    """
    errors = []
    vists = [c for ruta in rutes for c in ruta]
    if sorted(vists) != list(range(1, inst["n"] + 1)):
        errors.append("No tots els clients apareixen exactament una vegada.")
    if len(rutes) > inst["K"]:
        errors.append(f"Hi ha {len(rutes)} rutes i el màxim és {inst['K']}.")
    distancia, pond = 0.0, 0.0
    for k, ruta in enumerate(rutes, start=1):
        if sum(inst["q"][c] for c in ruta) > inst["Q"] + 1e-6:
            errors.append(f"Ruta {k}: supera la capacitat.")
        t, (px, py) = 0.0, (inst["x"][0], inst["y"][0])
        for c in ruta:
            tram = math.hypot(inst["x"][c] - px, inst["y"][c] - py)
            distancia += tram
            t = max(t + tram, inst["a"][c])
            pond += inst["w"][c] * max(0.0, t - inst["d"][c])
            t += inst["s"][c]
            px, py = inst["x"][c], inst["y"][c]
        tram = math.hypot(inst["x"][0] - px, inst["y"][0] - py)
        distancia += tram
        if t + tram > inst["d"][0] + 1e-6:
            errors.append(f"Ruta {k}: torna al dipòsit a {t + tram:.1f} > {inst['d'][0]}.")
    cost = pes.alfa * distancia + pes.beta * pond + pes.gamma * len(rutes)
    return errors, distancia, pond, cost


# ---------------------------------------------------------------- resultats --

def resumir(rutes, inst, pes):
    """Calcula mètriques globals i per nivell de prioritat (amb els pesos reals)."""
    distancia = 0.0
    inici = {}
    for ruta in rutes:
        dist, _, inicis = simular_ruta(ruta, inst)
        distancia += dist
        inici.update(dict(zip(ruta, inicis)))
    retard = {c: max(0.0, inici[c] - inst["d"][c]) for c in inici}
    per_prioritat = {}
    for nivell in range(1, MAX_PRIORITAT + 1):
        cl = [c for c in retard if inst["p"][c] == nivell]
        if cl:
            tardans = [c for c in cl if retard[c] > 1e-9]
            per_prioritat[nivell] = (
                len(cl),
                100.0 * len(tardans) / len(cl),
                sum(retard[c] for c in cl) / len(cl),
                max(retard[c] for c in cl),
            )
    return {
        "vehicles": len(rutes),
        "distancia": distancia,
        "retard_pond": sum(inst["w_real"][c] * retard[c] for c in retard),
        "retard_total": sum(retard.values()),
        "tardans": sum(1 for c in retard if retard[c] > 1e-9),
        "cost": cost_total(rutes, inst, pes),
        "per_prioritat": per_prioritat,
        "inici": inici,
        "retard": retard,
    }


def desar_rutes(rutes, inst, resum, path):
    """Desa les rutes en un CSV (una fila per visita)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "ordre", "client", "prioritat", "ready_time", "due_date",
                    "inici_servei", "retard"])
        for k, ruta in enumerate(rutes, start=1):
            for o, c in enumerate(ruta, start=1):
                w.writerow([k, o, c, inst["p"][c], inst["a"][c], inst["d"][c],
                            round(resum["inici"][c], 2), round(resum["retard"][c], 2)])


def mostrar(rutes, resum):
    """Imprimeix el resum per pantalla."""
    print(f"Vehicles utilitzats:       {resum['vehicles']}")
    print(f"Distància total:           {resum['distancia']:.2f}")
    print(f"Retard ponderat Σ W·L:     {resum['retard_pond']:.1f}")
    print(f"Retard total Σ L:          {resum['retard_total']:.1f}")
    print(f"Clients tardans:           {resum['tardans']} de {sum(v[0] for v in resum['per_prioritat'].values())}")
    print(f"Cost objectiu:             {resum['cost']:.2f}")
    print("\nPrioritat | clients | % tardans | retard mitjà | retard màxim")
    for nivell, (n, pct, mitja, maxim) in resum["per_prioritat"].items():
        print(f"    {nivell}     |   {n:3d}   |  {pct:6.1f}   |   {mitja:8.1f}   |   {maxim:8.1f}")
    print("\nRutes:")
    for k, ruta in enumerate(rutes, start=1):
        print(f"  {k:2d}: 0 -> " + " -> ".join(map(str, ruta)) + " -> 0")


def main():
    """Punt d'entrada per a la línia de comandes."""
    ap = argparse.ArgumentParser(
        description="Heurística VRPTW amb finestres toves i retard ponderat per prioritat.")
    ap.add_argument("input", help="CSV generat per pipeline_agregació.py")
    ap.add_argument("--alfa", type=float, default=1.0, help="Pes de la distància (defecte 1)")
    ap.add_argument("--beta", type=float, default=10.0,
                    help="Pes del retard ponderat (defecte 10)")
    ap.add_argument("--gamma", type=float, default=0.0,
                    help="Cost per vehicle utilitzat (defecte 0)")
    ap.add_argument("--capacitat", type=float, default=200, help="Capacitat Q (defecte 200)")
    ap.add_argument("--vehicles", type=int, default=25, help="Màxim de vehicles K (defecte 25)")
    ap.add_argument("--ordre", choices=["prioritat", "termini", "mixt"], default="mixt",
                    help="Ordre d'inserció dels clients (defecte mixt)")
    ap.add_argument("--iteracions", type=int, default=600,
                    help="Iteracions de l'ILS (0 = només cerca local, -1 = sense millora)")
    ap.add_argument("--llavor", type=int, default=42, help="Llavor de l'ILS (defecte 42)")
    ap.add_argument("--no-eliminar", action="store_true",
                    help="No intentis suprimir rutes")
    ap.add_argument("--ignora-prioritats", action="store_true",
                    help="Línia base: optimitza amb tots els pesos a 1 (el retard ponderat "
                         "es mesura igualment amb els pesos reals)")
    ap.add_argument("-o", "--sortida", default="solucio_rutes.csv", help="CSV amb les rutes")
    args = ap.parse_args()

    pes = Pesos(args.alfa, args.beta, args.gamma)
    inst = llegir_instancia(args.input, args.capacitat, args.vehicles,
                            usar_prioritats=not args.ignora_prioritats)
    rutes, no_servits = construir_solucio(inst, pes, args.ordre)
    if no_servits:
        print(f"ATENCIÓ: no s'han pogut col·locar {len(no_servits)} clients: {no_servits}")
        return
    inicial = resumir(rutes, inst, pes)
    if args.iteracions >= 0:
        rutes = millorar_solucio(rutes, inst, pes, args.iteracions, args.llavor,
                                 not args.no_eliminar)
        print(f"Construcció inicial: {inicial['vehicles']} vehicles, "
              f"distància {inicial['distancia']:.2f}, retard pond. {inicial['retard_pond']:.1f}, "
              f"cost {inicial['cost']:.2f}")
        print("Després de la millora:")
    resum = resumir(rutes, inst, pes)
    mostrar(rutes, resum)

    errors, dist_v, pond_v, cost_v = verificar(rutes, inst, pes)
    if abs(cost_v - resum["cost"]) > 1e-6:
        errors.append(f"El cost recalculat ({cost_v:.4f}) no coincideix amb l'informat "
                      f"({resum['cost']:.4f}).")
    print("\nVerificació:", "OK, solució vàlida i cost coincident." if not errors else "ERRORS")
    for e in errors:
        print("  -", e)
    desar_rutes(rutes, inst, resum, args.sortida)
    print(f"Rutes desades a: {args.sortida}")


if __name__ == "__main__":
    main()
