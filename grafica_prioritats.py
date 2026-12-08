"""Retard mitjà per nivell de prioritat, amb prioritats i sense (heurística).

Mostra si el model protegeix els clients crítics: es resol la mateixa instància dues vegades,
  * amb prioritats      -> el retard de cada client pesa W_i = 6 - prioritat
  * sense prioritats    -> tots els clients pesen 1 (línia base)
i es mesura el retard mitjà de cada nivell (1 = crític ... 5 = baixa) sempre amb les prioritats reals.
Si el model funciona, amb prioritats els nivells 1-2 gairebé no tenen retard i el retard es desplaça
als nivells 4-5; sense prioritats el retard queda repartit sense relació amb el nivell.

Es fa un panell per beta. Amb beta gran el retard desapareix (a C101 no hi ha efecte), per això
es recomana una instància amb finestres ajustades (R101, RC101) i beta petita.

Ús:
    python grafica_prioritats.py                                  # R101, beta 0.1 i 1
    python grafica_prioritats.py --instancia RC101 --beta 0.1
    python grafica_prioritats.py --metrica pct                    # % de clients tardans en lloc del retard mitjà
    python grafica_prioritats.py --iteracions 30 --llavors 1      # prova ràpida
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dades import ARREL, carregar_instancia, heuristica

TINTA, TINTA_SUAU, SUPERFICIE = "#1f2937", "#6b7280", "#ffffff"
COL_AMB, COL_SENSE = "#2569a8", "#e08a2e"      # blau / taronja: es distingeixen també en daltonisme
NIVELLS = [1, 2, 3, 4, 5]
ETIQUETES = ["1\ncrítica", "2", "3", "4", "5\nbaixa"]
METRIQUES = {"retard": (2, "Retard mitjà per client (unitats de temps)"),
             "pct": (1, "Clients amb retard (%)")}


def executar(nom, beta, prioritats, iteracions, llavors, alfa):
    """Resol la instància i retorna (mètrica mitjana per nivell, distància, vehicles) mitjanes de les llavors."""
    inst = carregar_instancia(ARREL / "Data" / "solomon" / f"{nom}.csv", usar_prioritats=prioritats)
    pes = heuristica.Pesos(alfa, beta, 0.0)
    base, _ = heuristica.construir_solucio(inst, pes, "mixt")
    resums = []
    for llavor in range(42, 42 + llavors):
        rutes = heuristica.millorar_solucio([list(r) for r in base], inst, pes, iteracions, llavor)
        resums.append(heuristica.resumir(rutes, inst, pes))
    per_nivell = {k: [r["per_prioritat"].get(k, (0, 0.0, 0.0, 0.0)) for r in resums] for k in NIVELLS}
    return per_nivell, np.mean([r["distancia"] for r in resums]), np.mean([r["vehicles"] for r in resums])


def main():
    ap = argparse.ArgumentParser(description="Retard per nivell de prioritat, amb i sense prioritats.")
    ap.add_argument("--instancia", default="R101")
    ap.add_argument("--beta", nargs="+", type=float, default=[0.1, 1.0])
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--iteracions", type=int, default=100, help="Iteracions ILS")
    ap.add_argument("--llavors", type=int, default=3, help="Llavors de l'ILS (es fa la mitjana)")
    ap.add_argument("--metrica", choices=list(METRIQUES), default="retard")
    ap.add_argument("--sortida", default=str(ARREL / "Resultats"))
    args = ap.parse_args()

    idx, titol_y = METRIQUES[args.metrica]
    fig, eixos = plt.subplots(1, len(args.beta), figsize=(5.6 * len(args.beta) + 1, 4.8),
                              facecolor=SUPERFICIE, squeeze=False)
    peus = []
    for ax, beta in zip(eixos[0], args.beta):
        valors, resum = {}, {}
        for etiqueta, prio in (("amb", True), ("sense", False)):
            per_nivell, dist, veh = executar(args.instancia, beta, prio, args.iteracions, args.llavors, args.alfa)
            valors[etiqueta] = [np.mean([x[idx] for x in per_nivell[k]]) for k in NIVELLS]
            resum[etiqueta] = (dist, veh)
            print(f"beta={beta:g} {etiqueta:5s} prioritats | distància {dist:8.1f} | vehicles {veh:4.1f} | "
                  + " ".join(f"{v:6.2f}" for v in valors[etiqueta]), flush=True)

        x = np.arange(len(NIVELLS))
        w = 0.36
        ax.set_facecolor(SUPERFICIE)
        b1 = ax.bar(x - w / 2 - 0.01, valors["amb"], w, color=COL_AMB, label="Amb prioritats")
        b2 = ax.bar(x + w / 2 + 0.01, valors["sense"], w, color=COL_SENSE, label="Sense prioritats")
        for barres in (b1, b2):
            for b in barres:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}",
                        ha="center", va="bottom", fontsize=8.5, color=TINTA)
        ax.set_xticks(x, ETIQUETES)
        ax.set_xlabel("Nivell de prioritat", color=TINTA)
        ax.set_title(f"β = {beta:g}", color=TINTA, fontsize=12, loc="left")
        ax.tick_params(colors=TINTA, length=0)
        ax.yaxis.grid(True, color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#9ca3af")
        ax.margins(y=0.15)
        peus.append(f"β = {beta:g}: distància {resum['amb'][0]:.0f} amb prioritats i {resum['sense'][0]:.0f} sense; "
                    f"vehicles {resum['amb'][1]:.1f} i {resum['sense'][1]:.1f}.")
    eixos[0][0].set_ylabel(titol_y, color=TINTA)
    eixos[0][-1].legend(frameon=False, labelcolor=TINTA, loc="upper left")
    fig.suptitle(f"{args.instancia}: el retard es desplaça cap als clients de prioritat baixa",
                 color=TINTA, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, " ".join(peus) + f"  Mitjana de {args.llavors} llavor(s), {args.iteracions} iteracions ILS.",
             fontsize=8, color=TINTA_SUAU, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    carpeta = Path(args.sortida)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"grafica_prioritats_{args.instancia}.png"
    fig.savefig(ruta, dpi=200, facecolor=SUPERFICIE)
    print("Creat:", ruta)


if __name__ == "__main__":
    main()
