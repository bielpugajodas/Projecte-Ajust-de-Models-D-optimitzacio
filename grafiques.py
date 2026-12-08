"""Heatmaps del gap de la heurística respecte a l'òptim de Pyomo (una figura per instància).

Llegeix Resultats/comparacio_models.csv (generat per comparar_models.py) i dibuixa, per a
cada instància, el gap (%) en funció de beta (columnes) i del nombre de clients (files).

Cada cel·la pot ser de tres tipus:
    * gap numèric  -> Pyomo ha DEMOSTRAT l'òptim (estat "optimal"): gap = 100*(heur-opt)/opt
    * "sense òptim" (ratllada) -> Pyomo ha parat pel límit de temps sense demostrar l'òptim,
                      així que no hi ha cap referència fiable per calcular el gap
    * "no executat" (buida) -> aquesta combinació no és al CSV: cal tornar a executar
                      comparar_models.py amb aquesta beta

Ús:
    python comparar_models.py --beta 0.1 1 10          # genera el CSV amb les tres betes
    python grafiques.py                                # llegeix Resultats/comparacio_models.csv
    python grafiques.py --csv X.csv --sortida carpeta
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ARREL = Path(__file__).resolve().parent
TINTA, TINTA_SUAU, SUPERFICIE, GRIS = "#1f2937", "#6b7280", "#ffffff", "#e5e7eb"
# Rampa seqüencial d'un sol to (blau), de clar a fosc
CMAP = LinearSegmentedColormap.from_list("gap", ["#eaf2fb", "#a9cbee", "#5b9bd5", "#2569a8", "#0b3a6b"])


def classificar(fila):
    """Retorna ('gap', valor), ('sense_optim', None) o ('buit', None)."""
    if fila is None:
        return "buit", None
    estat = str(fila.get("pyomo_estat", ""))
    gap = fila.get("gap_heuristica_%")
    if "ptimal" in estat and pd.notna(gap):
        return "gap", max(0.0, float(gap))      # evita "-0.00"
    return "sense_optim", None


def dibuixar(df, instancia, vmax, sortida):
    d = df[df["instancia"] == instancia]
    betes = sorted(df["beta"].unique())
    clients = sorted(d["clients"].unique())
    fig, ax = plt.subplots(figsize=(8.2, 1.2 + 1.15 * len(clients)), facecolor=SUPERFICIE)
    ax.set_facecolor(SUPERFICIE)

    for r, n in enumerate(clients):
        for c, b in enumerate(betes):
            sel = d[(d["clients"] == n) & (np.isclose(d["beta"], b))]
            tipus, gap = classificar(sel.iloc[0] if len(sel) else None)
            x0, y0 = c - 0.5 + 0.03, r - 0.5 + 0.03
            if tipus == "gap":
                color = CMAP(min(gap / vmax, 1.0))
                ax.add_patch(plt.Rectangle((x0, y0), 0.94, 0.94, facecolor=color, edgecolor="none"))
                clar = (gap / vmax) < 0.55
                ax.text(c, r, f"{gap:.2f}%", ha="center", va="center", fontsize=11,
                        color=TINTA if clar else "#ffffff", fontweight="bold" if gap > 0 else "normal")
            elif tipus == "sense_optim":
                ax.add_patch(plt.Rectangle((x0, y0), 0.94, 0.94, facecolor=GRIS, edgecolor=TINTA_SUAU,
                                           hatch="///", linewidth=0))
                ax.text(c, r, "sense òptim\ndemostrat", ha="center", va="center", fontsize=9,
                        color=TINTA, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            else:
                ax.add_patch(plt.Rectangle((x0, y0), 0.94, 0.94, facecolor="none", edgecolor=TINTA_SUAU,
                                           linestyle=":", linewidth=1))
                ax.text(c, r, "no executat", ha="center", va="center", fontsize=9, color=TINTA_SUAU)

    ax.set_xlim(-0.5, len(betes) - 0.5)
    ax.set_ylim(len(clients) - 0.5, -0.5)
    ax.set_xticks(range(len(betes)), [f"{b:g}" for b in betes])
    ax.set_yticks(range(len(clients)), [str(n) for n in clients])
    ax.set_xlabel("Beta (pes del retard)", color=TINTA)
    ax.set_ylabel("Nombre de clients", color=TINTA)
    ax.tick_params(colors=TINTA, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{instancia}: gap de l'heurística respecte a l'òptim de Pyomo", color=TINTA, fontsize=13,
                 loc="left", pad=12)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04)
    cb.set_label("Gap (%) = 100·(heurística − òptim) / òptim", color=TINTA)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TINTA)
    fig.text(0.01, 0.005, "Ratllat: Pyomo no ha demostrat l'òptim en el temps límit. "
             "Escala de color comuna a totes les instàncies.", fontsize=8, color=TINTA_SUAU)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ruta = Path(sortida) / f"gap_heuristica_{instancia}.png"
    fig.savefig(ruta, dpi=200, facecolor=SUPERFICIE)
    plt.close(fig)
    return ruta


def main():
    ap = argparse.ArgumentParser(description="Heatmaps del gap de la heurística vs l'òptim.")
    ap.add_argument("--csv", default=str(ARREL / "Resultats" / "comparacio_models.csv"))
    ap.add_argument("--sortida", default=str(ARREL / "Resultats"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    Path(args.sortida).mkdir(parents=True, exist_ok=True)
    # Escala comuna: només amb gaps demostrats, arrodonida a dalt
    gaps = df.loc[df["pyomo_estat"].astype(str).str.contains("ptimal"), "gap_heuristica_%"].dropna()
    vmax = max(5.0, float(np.ceil(gaps.max() / 5.0) * 5.0))
    for instancia in sorted(df["instancia"].unique()):
        print("Creat:", dibuixar(df, instancia, vmax, args.sortida))


if __name__ == "__main__":
    main()
