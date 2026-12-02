"""
Étape 6 – Tester la rétropropagation (gradient checking)

Compare les gradients de retropropagation() à une dérivée numérique :
    dC/dθ ≈ (C(θ + ε) − C(θ − ε)) / (2ε)
sur un petit réseau [20, 8, 6, 5]. À relancer après chaque modification du réseau.
"""
import math
import numpy as np
import pandas as pd

import Reseau as R   # on modifie R.W_1, R.b1... : les fonctions de Reseau les utilisent

EPS = 1e-5

# ---------- 1. Petit réseau de test [20, 8, 6, 5] ----------
rng = np.random.default_rng(0)
tailles = [20, 8, 6, 5]
m = 10   # 10 exemples

R.W_1 = rng.normal(0.0, 1 / math.sqrt(20), size=(8, 20))
R.W_2 = rng.normal(0.0, 1 / math.sqrt(8),  size=(6, 8))
R.W_3 = rng.normal(0.0, 1 / math.sqrt(6),  size=(5, 6))
R.b1 = rng.normal(0.0, 1.0, size=(8, 1))
R.b2 = rng.normal(0.0, 1.0, size=(6, 1))
R.b3 = rng.normal(0.0, 1.0, size=(5, 1))

X = rng.random((20, m))                          # 10 entrées aléatoires
Y = np.zeros((5, m))                             # 10 sorties one-hot aléatoires
Y[rng.integers(0, 5, size=m), np.arange(m)] = 1.0


def cout():
    A = R.propager(X)
    return np.sum((A - Y) ** 2) / m              # même coût que Cout_2


# ---------- 2. Gradients de la rétropropagation ----------
GW1, GW2, GW3, Gb1, Gb2, Gb3 = R.retropropagation(X, Y)
g_retro = {"W_1": GW1, "W_2": GW2, "W_3": GW3, "b1": Gb1, "b2": Gb2, "b3": Gb3}


# ---------- 3. Gradients numériques ----------
def gradient_numerique(nom):
    P = getattr(R, nom)                          # la matrice elle-même (modifiée sur place)
    G = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        origine = P[idx]
        P[idx] = origine + EPS
        c_plus = cout()
        P[idx] = origine - EPS
        c_moins = cout()
        P[idx] = origine                         # on remet TOUJOURS la valeur d'origine
        G[idx] = (c_plus - c_moins) / (2 * EPS)
    return G


# ---------- 4. Comparaison couche par couche ----------
def verdict(err):
    if err < 1e-7:
        return "Parfait"
    if err < 1e-5:
        return "Probablement juste (vérifie float64)"
    if err < 1e-3:
        return "Suspect"
    return "FAUX"


lignes = []
for nom, g_r in g_retro.items():
    g_n = gradient_numerique(nom)
    err = np.linalg.norm(g_r - g_n) / (np.linalg.norm(g_r) + np.linalg.norm(g_n))
    lignes.append({
        "couche": int(nom[-1]),
        "type": "W" if nom.startswith("W") else "b",
        "erreur relative": err,
        "verdict": verdict(err),
    })

resultats = pd.DataFrame(lignes).sort_values(["couche", "type"]).reset_index(drop=True)
pd.set_option("display.float_format", "{:.2e}".format)
print(resultats.to_string(index=False))

if (resultats["erreur relative"] < 1e-5).all():
    print("\n✅ Rétropropagation validée : tu peux passer à l'entraînement.")
else:
    print("\n❌ Au moins une couche échoue : le bug est dans cette couche ou juste au-dessus.")
