"""Model exacte (MILP) del VRPTW amb finestres toves i retard ponderat, escrit amb Pyomo.

És la formulació de l'informe, sense simplificacions:

    min  alfa * sum_{(i,j)} C_ij X_ij  +  beta * sum_{i in C} W_i L_i  +  gamma * sum_j X_0j

    s.a. sum_j X_ij = 1                    (i in C)        un successor
         sum_i X_ij = 1                    (j in C)        un predecessor
         sum_j X_0j = sum_i X_i0 <= K                      vehicles
         u_j >= u_i + q_j - Q (1 - X_ij)   (i,j in C)      capacitat (MTZ)
         q_i <= u_i <= Q
         T_j >= T_i + s_i + C_ij - M_ij (1 - X_ij)  (i in N, j in C)   temps (i elimina subcicles)
         T_i >= a_i ,  T_0 = 0                             no abans de READY_TIME
         L_i >= T_i - d_i ,  L_i >= 0                      retard = max(0, T_i - d_i)
         T_i + s_i + C_i0 <= d_0                           tornar abans de l'horitzó

Signe del retard: L_i >= 0 i el terme beta * W_i * L_i SUMA (beta >= 0, W_i = 6 - PRIORITY > 0),
de manera que arribar tard sempre encareix la solució; arribar aviat (T_i < d_i) dona L_i = 0
i no abarateix res. A l'òptim, L_i = max(0, T_i - d_i).

Constant M_ij: s'usa una M vàlida però més ajustada que la de l'informe
(M_ij = max(0, d_0 - C_i0 + C_ij - a_j)), ja que T_i + s_i <= d_0 - C_i0. És equivalent
però dona una relaxació lineal més bona i el solver acaba abans.

Ús:
    python model_pyomo.py Data/solomon/C101.csv --clients 15
    python model_pyomo.py Data/solomon/R101.csv --clients 10 --beta 100 --solver appsi_highs
"""

import argparse
import time

import pyomo.environ as pyo

from dades import carregar_instancia, retallar


def M_temps(inst, i, j):
    """Constant big-M (ajustada) de la restricció de temps de l'arc (i, j)."""
    D, a, d = inst["D"], inst["a"], inst["d"]
    return max(0.0, d[0] - D[i][0] + D[i][j] - a[j])


def construir_model(inst, alfa=1.0, beta=10.0, gamma=0.0):
    """Construeix el model Pyomo (ConcreteModel) per a la instància donada."""
    n, D = inst["n"], inst["D"]
    m = pyo.ConcreteModel("VRPTW_finestres_toves")
    m.N = pyo.RangeSet(0, n)
    m.C = pyo.RangeSet(1, n)
    m.A = pyo.Set(dimen=2, initialize=[(i, j) for i in range(n + 1) for j in range(n + 1) if i != j])

    m.X = pyo.Var(m.A, domain=pyo.Binary)
    m.T = pyo.Var(m.N, domain=pyo.NonNegativeReals)
    m.L = pyo.Var(m.C, domain=pyo.NonNegativeReals)              # L_i >= 0
    m.u = pyo.Var(m.C, bounds=lambda m, i: (inst["q"][i], inst["Q"]))

    distancia = sum(D[i][j] * m.X[i, j] for (i, j) in m.A)
    retard = sum(inst["w"][i] * m.L[i] for i in m.C)
    vehicles = sum(m.X[0, j] for j in m.C)
    # El retard entra amb signe POSITIU: és un cost que s'afegeix a la distància.
    m.obj = pyo.Objective(expr=alfa * distancia + beta * retard + gamma * vehicles,
                          sense=pyo.minimize)

    m.surt = pyo.Constraint(m.C, rule=lambda m, i: sum(m.X[i, j] for j in m.N if j != i) == 1)
    m.entra = pyo.Constraint(m.C, rule=lambda m, j: sum(m.X[i, j] for i in m.N if i != j) == 1)
    m.flota_eq = pyo.Constraint(expr=sum(m.X[0, j] for j in m.C) == sum(m.X[i, 0] for i in m.C))
    m.flota_max = pyo.Constraint(expr=sum(m.X[0, j] for j in m.C) <= inst["K"])

    m.capacitat = pyo.Constraint(
        [(i, j) for (i, j) in m.A if i != 0 and j != 0],
        rule=lambda m, i, j: m.u[j] >= m.u[i] + inst["q"][j] - inst["Q"] * (1 - m.X[i, j]))

    m.temps = pyo.Constraint(
        [(i, j) for (i, j) in m.A if j != 0],
        rule=lambda m, i, j: m.T[j] >= m.T[i] + inst["s"][i] + D[i][j]
        - M_temps(inst, i, j) * (1 - m.X[i, j]))
    m.T[0].fix(0)
    m.obertura = pyo.Constraint(m.C, rule=lambda m, i: m.T[i] >= inst["a"][i])
    m.retard = pyo.Constraint(m.C, rule=lambda m, i: m.L[i] >= m.T[i] - inst["d"][i])
    m.horitzo = pyo.Constraint(
        m.C, rule=lambda m, i: m.T[i] + inst["s"][i] + D[i][0] <= inst["d"][0])
    return m


def extreure_rutes(n, arcs_actius):
    """Reconstrueix les rutes a partir dels arcs amb X_ij = 1."""
    seguent = dict(arcs_actius)
    inicis = [j for (i, j) in arcs_actius if i == 0]
    rutes = []
    for j in inicis:
        ruta = []
        while j != 0 and len(ruta) <= n:
            ruta.append(j)
            j = seguent[j]
        rutes.append(ruta)
    return rutes


def resoldre(inst, alfa=1.0, beta=10.0, gamma=0.0, solver="appsi_highs", temps_limit=60,
             verbose=False):
    """Resol el MILP amb Pyomo.

    Returns:
        Diccionari amb rutes, objectiu, cota inferior, gap, temps i estat del solver.
    """
    m = construir_model(inst, alfa, beta, gamma)
    opt = pyo.SolverFactory(solver)
    if solver == "appsi_highs":
        opt.highs_options["time_limit"] = float(temps_limit)   # config.time_limit no s'aplica
    elif solver == "cbc":
        opt.options["seconds"] = temps_limit
    elif solver == "glpk":
        opt.options["tmlim"] = temps_limit
    elif solver == "gurobi":
        opt.options["TimeLimit"] = temps_limit

    t0 = time.perf_counter()
    res = opt.solve(m, tee=verbose, load_solutions=False)
    temps = time.perf_counter() - t0
    estat = str(res.solver.termination_condition)
    if len(res.solution) == 0:
        return {"estat": estat, "temps": temps, "rutes": None}
    m.solutions.load_from(res)
    cota = res.problem.lower_bound

    arcs = [(i, j) for (i, j) in m.A if pyo.value(m.X[i, j]) > 0.5]
    objectiu = pyo.value(m.obj)
    L = {i: pyo.value(m.L[i]) for i in m.C}
    T = {i: pyo.value(m.T[i]) for i in m.C}
    gap = None if cota is None else max(0.0, (objectiu - cota) / max(1e-9, abs(objectiu)))
    return {"estat": estat, "temps": temps, "rutes": extreure_rutes(inst["n"], arcs),
            "objectiu": objectiu, "cota": cota, "gap": gap, "L": L, "T": T,
            "n_variables": m.nvariables(), "n_restriccions": m.nconstraints()}


def main():
    ap = argparse.ArgumentParser(description="Model exacte VRPTW (finestres toves) amb Pyomo.")
    ap.add_argument("input", help="CSV amb prioritats (p. ex. Data/solomon/C101.csv)")
    ap.add_argument("--clients", type=int, default=10, help="Nombre de clients (defecte 10)")
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--capacitat", type=float, default=None)
    ap.add_argument("--vehicles", type=int, default=None)
    ap.add_argument("--solver", default="appsi_highs",
                    help="Solver de Pyomo: appsi_highs (defecte), cbc, glpk, gurobi...")
    ap.add_argument("--temps-limit", type=float, default=60)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    inst = retallar(carregar_instancia(args.input, args.capacitat, args.vehicles), args.clients)
    r = resoldre(inst, args.alfa, args.beta, args.gamma, args.solver, args.temps_limit,
                 args.verbose)
    print(f"Estat: {r['estat']}  ({r['temps']:.2f} s)")
    if r["rutes"] is None:
        return
    print(f"Variables: {r['n_variables']}, restriccions: {r['n_restriccions']}")
    print(f"Objectiu: {r['objectiu']:.2f}   cota: {r['cota']:.2f}   gap: {100 * r['gap']:.2f}%")
    for k, ruta in enumerate(r["rutes"], 1):
        print(f"  {k:2d}: 0 -> " + " -> ".join(map(str, ruta)) + " -> 0")


if __name__ == "__main__":
    main()
