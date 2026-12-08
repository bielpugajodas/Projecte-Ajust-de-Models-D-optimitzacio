# Projecte-Ajust-de-Models-D-optimitzacio

Projecte 10 (grup 4): optimització de rutes per a vehicles autònoms de repartiment,
formulat com un VRPTW amb finestres horàries toves i penalització del retard ponderada
per la prioritat del client.

    min  α Σ C_ij X_ij  +  β Σ W_i L_i        amb  L_i = max(0, T_i − d_i) ≥ 0,  W_i = 6 − PRIORITY_i

El retard **suma** cost (β ≥ 0, W_i > 0, L_i ≥ 0): arribar tard sempre encareix la
solució i arribar a temps no en treu (vegeu `demo_signe.py`).

## Instal·lació

    pip install -r requirements.txt

## Fitxers

| Fitxer | Què fa |
|---|---|
| `pipeline_agregació` | Afegeix la columna `PRIORITY` (1–5, llavor fixa) a una instància Solomon `.txt`. |
| `dades.py` | Dataset ampliat: converteix les 56 instàncies de Solomon (`Data/solomon/originals/*.vrp`) a `Data/solomon/*.csv` amb prioritats. També llegeix `.txt` (Solomon / Gehring & Homberger). |
| `heurística.py` | Heurística: inserció + cerca local (relocate, swap, 2-opt*) + ILS. |
| `model_pyomo.py` | Model exacte (MILP de l'informe) amb **Pyomo** + HiGHS (o CBC, GLPK, Gurobi). |
| `model_linprog.py` | El mateix MILP en forma matricial amb **scipy.optimize.linprog** (`integrality`), i la seva relaxació LP. |
| `comparar_models.py` | Heurística vs Pyomo vs linprog en subinstàncies de 10–25 clients, amb comprovacions automàtiques del retard. |
| `demo_signe.py` | Mostra què passa si el retard resta (problema no fitat) o si no es fa `max(0, ·)`. |
| `experiments.py` | Heurística sobre les 56 instàncies × β × amb/sense prioritats. |
| `Visualització` | Genera `visualitzacio.py` per dibuixar les rutes. |

## Exemples

    python dades.py                                            # regenera Data/solomon/*.csv
    python heurística.py Data/solomon/R101.csv --beta 1        # Q i K: --capacitat/--vehicles (R2, C2, RC2: Q=1000)
    python model_pyomo.py   Data/solomon/R101.csv --clients 15 --beta 1
    python model_linprog.py Data/solomon/R101.csv --clients 15 --beta 1
    python model_linprog.py Data/solomon/R101.csv --clients 15 --mode relaxacio
    python comparar_models.py
    python demo_signe.py
    python experiments.py --processos 4

Els resultats es desen a `Resultats/`.

## Dades

* `Data/C101.txt` i `Data/instancia_prioritat.csv`: la instància de la primera entrega
  (idèntica a `Data/solomon/C101.csv`).
* `Data/solomon/originals/`: les 56 instàncies de Solomon (100 clients) en format VRPLIB
  i les seves millors solucions conegudes (`.sol`, CVRPLIB, finestres dures), obtingudes
  del repositori [PyVRP/Instances](https://github.com/PyVRP/Instances).
