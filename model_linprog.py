"""El mateix MILP que model_pyomo.py, escrit en forma matricial per a scipy.optimize.linprog.

linprog no té llenguatge de modelització: cal posar totes les variables en un sol vector
z i escriure cada restricció com una fila de A_ub z <= b_ub o A_eq z = b_eq.

    z = [ X_ij (arcs i != j) | T_0..T_n | L_1..L_n | u_1..u_n ]
    c = [ alfa*C_ij (+gamma si i = 0) |    0     |  beta*W_i  |    0    ]

El retard té coeficient beta*W_i >= 0 a la funció objectiu i L_i >= 0 (fites), és a dir,
suma cost; amb les files  T_i - L_i <= d_i  s'obté L_i = max(0, T_i - d_i) a l'òptim.

Dues maneres de resoldre-ho amb linprog (method="highs"):
    * --mode milp       : integrality=1 a les X_ij -> el mateix òptim que Pyomo
                          (cal SciPy >= 1.9, que fa servir el branch-and-bound de HiGHS).
    * --mode relaxacio  : sense integralitat (LP pur, el linprog "clàssic"). Dona una cota
                          inferior, molt fluixa per culpa de les big-M, i X_ij fraccionàries
                          que no són rutes. Serveix per veure per què cal la integralitat.

Ús:
    python model_linprog.py Data/solomon/C101.csv --clients 10
    python model_linprog.py Data/solomon/C101.csv --clients 10 --mode relaxacio
"""

import argparse
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from dades import carregar_instancia, retallar
from model_pyomo import M_temps, extreure_rutes


def construir_matrius(inst, alfa=1.0, beta=10.0, gamma=0.0):
    """Construeix (c, A_ub, b_ub, A_eq, b_eq, fites, integralitat, índexs) del MILP."""
    n, D, q, Q = inst["n"], inst["D"], inst["q"], inst["Q"]
    arcs = [(i, j) for i in range(n + 1) for j in range(n + 1) if i != j]
    ix = {a: k for k, a in enumerate(arcs)}
    nX = len(arcs)
    iT = lambda i: nX + i                       # T_0..T_n
    iL = lambda i: nX + (n + 1) + (i - 1)       # L_1..L_n
    iu = lambda i: nX + (n + 1) + n + (i - 1)   # u_1..u_n
    nvar = nX + (n + 1) + 2 * n

    c = np.zeros(nvar)
    for (i, j), k in ix.items():
        c[k] = alfa * D[i][j] + (gamma if i == 0 else 0.0)
    for i in range(1, n + 1):
        c[iL(i)] = beta * inst["w"][i]          # retard: coeficient POSITIU (és un cost)

    files_ub, b_ub = [], []                     # cada fila: dict {columna: coeficient}
    files_eq, b_eq = [], []

    for i in range(1, n + 1):                   # un successor i un predecessor
        files_eq.append({ix[i, j]: 1 for j in range(n + 1) if j != i}); b_eq.append(1)
        files_eq.append({ix[j, i]: 1 for j in range(n + 1) if j != i}); b_eq.append(1)
    fila = {ix[0, j]: 1 for j in range(1, n + 1)}
    fila.update({ix[i, 0]: -1 for i in range(1, n + 1)})
    files_eq.append(fila); b_eq.append(0)       # surten = tornen
    files_ub.append({ix[0, j]: 1 for j in range(1, n + 1)}); b_ub.append(inst["K"])

    for (i, j), k in ix.items():
        if i != 0 and j != 0:                   # u_i - u_j + Q X_ij <= Q - q_j
            files_ub.append({iu(i): 1, iu(j): -1, k: Q}); b_ub.append(Q - q[j])
        if j != 0:                              # T_i - T_j + M X_ij <= M - s_i - C_ij
            M = M_temps(inst, i, j)
            files_ub.append({iT(i): 1, iT(j): -1, k: M})
            b_ub.append(M - inst["s"][i] - D[i][j])

    for i in range(1, n + 1):
        files_ub.append({iT(i): 1, iL(i): -1}); b_ub.append(inst["d"][i])   # L_i >= T_i - d_i

    def a_sparse(files):
        r = [k for k, f in enumerate(files) for _ in f]
        col = [j for f in files for j in f]
        val = [v for f in files for v in f.values()]
        return sparse.csr_array((val, (r, col)), shape=(len(files), nvar))

    fites = [(0, 1)] * nX
    fites += [(0, 0)]                                                     # T_0 = 0
    fites += [(inst["a"][i], inst["d"][0] - inst["s"][i] - D[i][0])       # a_i <= T_i <= horitzó
              for i in range(1, n + 1)]
    fites += [(0, None)] * n                                              # L_i >= 0
    fites += [(q[i], Q) for i in range(1, n + 1)]                         # q_i <= u_i <= Q
    integralitat = np.zeros(nvar, dtype=int)
    integralitat[:nX] = 1
    return (c, a_sparse(files_ub), np.array(b_ub), a_sparse(files_eq), np.array(b_eq),
            fites, integralitat, (arcs, iT, iL))


def resoldre(inst, alfa=1.0, beta=10.0, gamma=0.0, mode="milp", temps_limit=60):
    """Resol el model amb scipy.optimize.linprog (HiGHS).

    Args:
        mode: "milp" (amb integrality) o "relaxacio" (LP sense integralitat).

    Returns:
        Diccionari amb objectiu, rutes (si són enteres), temps, estat, etc.
    """
    c, A_ub, b_ub, A_eq, b_eq, fites, integ, (arcs, iT, iL) = construir_matrius(
        inst, alfa, beta, gamma)
    opcions = {"time_limit": temps_limit, "presolve": True}
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=fites,
                  integrality=integ if mode == "milp" else None, method="highs",
                  options=opcions)
    temps = time.perf_counter() - t0
    sortida = {"estat": res.message, "temps": temps, "rutes": None,
               "n_variables": len(c), "n_restriccions": A_ub.shape[0] + A_eq.shape[0]}
    if res.x is None:
        return sortida
    X = res.x[:len(arcs)]
    fraccionaries = int(np.sum((X > 1e-6) & (X < 1 - 1e-6)))
    n = inst["n"]
    sortida.update(objectiu=res.fun, fraccionaries=fraccionaries,
                   L={i: res.x[iL(i)] for i in range(1, n + 1)},
                   T={i: res.x[iT(i)] for i in range(1, n + 1)})
    if mode == "milp":
        sortida["cota"] = getattr(res, "mip_dual_bound", None)
        sortida["gap"] = getattr(res, "mip_gap", None)
    if fraccionaries == 0:
        sortida["rutes"] = extreure_rutes(n, [a for a, v in zip(arcs, X) if v > 0.5])
    return sortida


def main():
    ap = argparse.ArgumentParser(description="Model exacte VRPTW (finestres toves) amb linprog.")
    ap.add_argument("input", help="CSV amb prioritats (p. ex. Data/solomon/C101.csv)")
    ap.add_argument("--clients", type=int, default=10, help="Nombre de clients (defecte 10)")
    ap.add_argument("--mode", choices=["milp", "relaxacio"], default="milp")
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--capacitat", type=float, default=None)
    ap.add_argument("--vehicles", type=int, default=None)
    ap.add_argument("--temps-limit", type=float, default=60)
    args = ap.parse_args()

    inst = retallar(carregar_instancia(args.input, args.capacitat, args.vehicles), args.clients)
    r = resoldre(inst, args.alfa, args.beta, args.gamma, args.mode, args.temps_limit)
    print(f"Estat: {r['estat']}  ({r['temps']:.2f} s)")
    print(f"Variables: {r['n_variables']}, restriccions: {r['n_restriccions']}")
    if "objectiu" not in r:
        return
    print(f"Objectiu: {r['objectiu']:.2f}")
    if args.mode == "relaxacio":
        print(f"Variables X_ij fraccionàries: {r['fraccionaries']} "
              "(la relaxació és només una cota inferior)")
    for k, ruta in enumerate(r["rutes"] or [], 1):
        print(f"  {k:2d}: 0 -> " + " -> ".join(map(str, ruta)) + " -> 0")


if __name__ == "__main__":
    main()
