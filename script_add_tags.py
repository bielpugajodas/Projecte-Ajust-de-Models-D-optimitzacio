import csv
import glob
import os
import random

# Configura la carpeta on tens descomprimits els fitxers .vrp
CARPETA_DADES = "./"
random.seed(42)  # Manté les mateixes prioritats cada vegada que l'executis

NIVELLS = ["critic", "alt", "moderat", "baixa prioritat"]
PROBABILITATS = [0.10, 0.25, 0.45, 0.20]  # 10% crítics, 25% alts, etc.
PESOS = {"critic": 10, "alt": 5, "moderat": 2, "baixa prioritat": 1}

for ruta_vrp in glob.glob(os.path.join(CARPETA_DADES, "*.vrp")):
  nom_base = os.path.splitext(os.path.basename(ruta_vrp))[0]
  dimension = None
  depot_id = 1

  # Llegim quants nodes té el fitxer i quin és el magatzem (depot)
  with open(ruta_vrp, "r", encoding="utf-8", errors="ignore") as f:
    llegint_depot = False
    for linia in f:
      linia = linia.strip()
      if linia.startswith("DIMENSION"):
        dimension = int(linia.split(":")[1].strip())
      elif linia == "DEPOT_SECTION":
        llegint_depot = True
      elif llegint_depot:
        if linia not in ("-1", ""):
          depot_id = int(linia)
        llegint_depot = False

  if dimension:
    ruta_csv = os.path.join(CARPETA_DADES, f"{nom_base}_prioritats.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f_csv:
      escriptor = csv.writer(f_csv)
      escriptor.writerow(["node_id", "prioritat", "pes"])

      for node_id in range(1, dimension + 1):
        if node_id == depot_id:
          escriptor.writerow([node_id, "DEPOT", 0])
        else:
          prio = random.choices(NIVELLS, weights=PROBABILITATS, k=1)[0]
          escriptor.writerow([node_id, prio, PESOS[prio]])
    print(f"Creat: {ruta_csv}")