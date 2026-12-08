"""Demostració: per què el retard ha d'entrar SUMANT a la funció objectiu i com L_i = max(0, T_i - d_i).

Es resol una subinstància amb Pyomo en tres variants:

    (a) Correcta (la del model):  + beta * sum W_i L_i,  L_i >= T_i - d_i,  L_i >= 0
    (b) Signe equivocat:          - beta * sum W_i L_i
        -> com més retard, menys "cost": el problema és NO FITAT (o, si es fita L, el model
           fa arribar tard a propòsit). El retard reduiria el cost total, que és absurd.
    (c) Retard sense max(0, ·):   + beta * sum W_i (T_i - d_i)
        -> arribar abans de DUE_DATE dona un "retard" negatiu que RESTA cost: el model
           premia arribar aviat i canvia les rutes, tot i que arribar a temps no hauria de
           costar res. Per això cal L_i >= 0.

Ús:
    python demo_signe.py
    python demo_signe.py Data/solomon/R101.csv --clients 12 --beta 1
"""

import argparse

import pyomo.environ as pyo

from dades import ARREL, carregar_instancia, heuristica, retallar
import model_pyomo


def resoldre_variant(inst, alfa, beta, variant):
    """Resol una de les variants (a, b, c) i retorna (estat, objectiu, rutes)."""
    m = model_pyomo.construir_model(inst, alfa, beta)
    distancia = sum(inst["D"][i][j] * m.X[i, j] for (i, j) in m.A)
    m.obj.deactivate()
    if variant == "b":
        m.obj_b = pyo.Objective(expr=alfa * distancia - beta * sum(inst["w"][i] * m.L[i] for i in m.C))
    elif variant == "c":
        for i in m.C:
            m.L[i].domain = pyo.Reals                # treu L_i >= 0
        m.retard_eq = pyo.Constraint(m.C, rule=lambda m, i: m.L[i] == m.T[i] - inst["d"][i])
        m.obj_c = pyo.Objective(expr=alfa * distancia + beta * sum(inst["w"][i] * m.L[i] for i in m.C))
    else:
        m.obj.activate()
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.time_limit = 60
    res = opt.solve(m, load_solutions=False)
    estat = str(res.solver.termination_condition)
    if len(res.solution) == 0:
        return estat, None, None
    m.solutions.load_from(res)
    arcs = [(i, j) for (i, j) in m.A if pyo.value(m.X[i, j]) > 0.5]
    objectiu = pyo.value(m.obj_b if variant == "b" else m.obj_c if variant == "c" else m.obj)
    return estat, objectiu, model_pyomo.extreure_rutes(inst["n"], arcs)


def main():
    ap = argparse.ArgumentParser(description="Efecte del signe i de la definició del retard.")
    ap.add_argument("input", nargs="?", default=str(ARREL / "Data" / "solomon" / "R101.csv"))
    ap.add_argument("--clients", type=int, default=12)
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    args = ap.parse_args()

    inst = retallar(carregar_instancia(args.input), args.clients)
    pes = heuristica.Pesos(args.alfa, args.beta, 0.0)
    textos = {"a": "(a) correcta: +beta*sum W*max(0,T-d)",
              "b": "(b) signe equivocat: -beta*sum W*L",
              "c": "(c) sense max(0,.): +beta*sum W*(T-d)"}
    for v in "abc":
        estat, obj, rutes = resoldre_variant(inst, args.alfa, args.beta, v)
        print(f"\n{textos[v]}\n   estat del solver: {estat}")
        if rutes is None:
            print("   sense solució finita: el model premia el retard sense límit.")
            continue
        _, dist, pond, cost = heuristica.verificar(rutes, inst, pes)
        print(f"   objectiu que veu el solver: {obj:10.2f}")
        print(f"   cost REAL de les rutes (dist + beta*retard pond.): {cost:10.2f}  "
              f"[distància {dist:.2f}, retard pond. {pond:.2f}]")


if __name__ == "__main__":
    main()
