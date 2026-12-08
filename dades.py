"""Preparació del dataset ampliat: totes les instàncies de Solomon (56) amb prioritats.

Llegeix instàncies VRPTW en qualsevol dels dos formats habituals:
    * Solomon / Gehring & Homberger (.txt), com Data/C101.txt
    * VRPLIB (.vrp), com els fitxers de Data/solomon/originals/ (CVRPLIB / PyVRP)
i hi afegeix la columna PRIORITY amb la mateixa lògica i la mateixa llavor que
pipeline_agregació (per a C101 el resultat és idèntic a Data/instancia_prioritat.csv).

També ofereix utilitats compartides pels models exactes i pels experiments:
    carregar_instancia(csv, ...)   -> diccionari amb el format de heurística.py
    retallar(inst, n)              -> subinstància amb els n primers clients
                                     (convenció de Solomon per a les versions de 25/50 clients)
    millor_coneguda(nom)           -> distància BKS de CVRPLIB (només per a referència)

Ús:
    python dades.py                              # converteix Data/solomon/originals/*.vrp
    python dades.py Data/C101.txt -o Data/solomon
"""

import argparse
import importlib.util
import math
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pandas as pd

ARREL = Path(__file__).resolve().parent
COLUMNS = ["CUST_NO", "XCOORD", "YCOORD", "DEMAND", "READY_TIME", "DUE_DATE", "SERVICE_TIME"]


def _carregar_modul(nom, fitxer):
    """Importa un fitxer .py (o sense extensió) del repositori com a mòdul."""
    if nom in sys.modules:
        return sys.modules[nom]
    loader = SourceFileLoader(nom, str(ARREL / fitxer))
    spec = importlib.util.spec_from_loader(nom, loader)
    modul = importlib.util.module_from_spec(spec)
    sys.modules[nom] = modul
    loader.exec_module(modul)
    return modul


heuristica = _carregar_modul("heuristica", "heurística.py")
pipeline = _carregar_modul("pipeline_agregacio", "pipeline_agregació")


# ------------------------------------------------------------------ lectura --

def llegir_vrplib(path):
    """Llegeix una instància VRPTW en format VRPLIB (.vrp).

    Els nodes del fitxer van de 1 a n+1; aquí es renumeren de 0 (dipòsit) a n.

    Returns:
        Tupla (vehicles, capacitat, DataFrame amb les columnes de COLUMNS).
    """
    capçalera, seccions, actual = {}, {}, None
    for linia in Path(path).read_text(encoding="utf-8").splitlines():
        linia = linia.strip()
        if not linia or linia == "EOF":
            continue
        if linia.endswith("_SECTION"):
            actual = linia
            seccions[actual] = []
        elif ":" in linia and actual is None:
            clau, valor = linia.split(":", 1)
            capçalera[clau.strip()] = valor.strip()
        elif actual is not None:
            seccions[actual].append(linia.split())

    coords = {int(r[0]): (float(r[1]), float(r[2])) for r in seccions["NODE_COORD_SECTION"]}
    demanda = {int(r[0]): float(r[1]) for r in seccions["DEMAND_SECTION"]}
    finestra = {int(r[0]): (float(r[1]), float(r[2])) for r in seccions["TIME_WINDOW_SECTION"]}
    if "SERVICE_TIME_SECTION" in seccions:
        servei = {int(r[0]): float(r[1]) for r in seccions["SERVICE_TIME_SECTION"]}
    else:
        s = float(capçalera.get("SERVICE_TIME", 0))
        servei = {i: s for i in coords}
    diposit = int(seccions.get("DEPOT_SECTION", [["1"]])[0][0])
    servei[diposit] = 0.0  # al dipòsit no hi ha servei

    ordre = [diposit] + sorted(i for i in coords if i != diposit)
    files = [[k, *coords[i], demanda[i], *finestra[i], servei[i]] for k, i in enumerate(ordre)]
    df = pd.DataFrame(files, columns=COLUMNS)
    df["CUST_NO"] = df["CUST_NO"].astype(int)
    return int(capçalera["VEHICLES"]), int(capçalera["CAPACITY"]), df


def llegir_qualsevol(path):
    """Llegeix una instància en format VRPLIB (.vrp) o Solomon (.txt)."""
    if Path(path).suffix.lower() == ".vrp":
        return llegir_vrplib(path)
    return pipeline.parse_instance(path)


def convertir(path, carpeta_sortida, llavor=42):
    """Converteix una instància al CSV amb prioritats que fa servir heurística.py.

    Returns:
        Tupla (ruta del CSV, vehicles, capacitat).
    """
    vehicles, capacitat, df = llegir_qualsevol(path)
    df = pipeline.add_priority_feature(df, llavor)
    sortida = Path(carpeta_sortida) / f"{Path(path).stem}.csv"
    sortida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortida, index=False)
    return sortida, vehicles, capacitat


def capacitat_i_vehicles(nom):
    """Capacitat Q i vehicles K de la instància original (Data/solomon/originals)."""
    for ext in (".vrp", ".txt"):
        path = ARREL / "Data" / "solomon" / "originals" / f"{nom}{ext}"
        if path.exists():
            vehicles, capacitat, _ = llegir_qualsevol(path)
            return capacitat, vehicles
    raise FileNotFoundError(f"No trobo la instància original de {nom}")


def millor_coneguda(nom):
    """Distància de la millor solució coneguda (BKS) de CVRPLIB, si hi és.

    Atenció: la BKS és per al VRPTW amb finestres DURES i distàncies truncades a un
    decimal, i minimitza primer vehicles; serveix com a referència, no com a òptim
    del nostre model (finestres toves amb retard ponderat).
    """
    path = ARREL / "Data" / "solomon" / "originals" / f"{nom}.sol"
    if not path.exists():
        return None
    for linia in path.read_text().splitlines():
        if linia.startswith("Cost"):
            return float(linia.split()[1])
    return None


def carregar_instancia(path_csv, capacitat=None, vehicles=None, usar_prioritats=True):
    """Carrega un CSV amb prioritats amb el mateix format que heurística.llegir_instancia.

    Si no es donen capacitat/vehicles, es llegeixen de la instància original.
    """
    if capacitat is None or vehicles is None:
        capacitat, vehicles = capacitat_i_vehicles(Path(path_csv).stem)
    return heuristica.llegir_instancia(path_csv, capacitat, vehicles, usar_prioritats)


def retallar(inst, n):
    """Subinstància amb el dipòsit i els n primers clients (com les versions 25/50 de Solomon)."""
    n = min(n, inst["n"])
    idx = list(range(n + 1))
    nova = {clau: [inst[clau][i] for i in idx]
            for clau in ("x", "y", "q", "a", "d", "s", "p", "w", "w_real")}
    nova.update(Q=inst["Q"], K=inst["K"], n=n,
                D=[[inst["D"][i][j] for j in idx] for i in idx])
    return nova


def distancia(inst, i, j):
    """Distància euclidiana entre dos nodes (igual que la matriu D)."""
    return math.hypot(inst["x"][i] - inst["x"][j], inst["y"][i] - inst["y"][j])


def main():
    ap = argparse.ArgumentParser(description="Converteix instàncies VRPTW a CSV amb prioritats.")
    ap.add_argument("fitxers", nargs="*",
                    help="Instàncies .vrp/.txt (per defecte, Data/solomon/originals/*.vrp)")
    ap.add_argument("-o", "--sortida", default=str(ARREL / "Data" / "solomon"),
                    help="Carpeta dels CSV (defecte Data/solomon)")
    ap.add_argument("-s", "--seed", type=int, default=42, help="Llavor de les prioritats")
    args = ap.parse_args()
    fitxers = args.fitxers or sorted((ARREL / "Data" / "solomon" / "originals").glob("*.vrp"))
    for f in fitxers:
        sortida, k, q = convertir(f, args.sortida, args.seed)
        print(f"{Path(f).name:12s} -> {sortida.name}  (K={k}, Q={q})")
    print(f"{len(fitxers)} instàncies convertides.")


if __name__ == "__main__":
    main()
