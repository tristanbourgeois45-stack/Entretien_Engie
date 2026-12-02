import math
import numpy as np
import pandas as pd
import Reseau as R

eps = 1e-5
rng = np.random.default_rng(0)

# ===== 1. Petit réseau [20, 8, 6, 5], 10 entrées et 10 sorties aléatoires =====
R.W_1 = rng.normal(0.0, 1 / math.sqrt(20), size=(8, 20))
R.W_2 = rng.normal(0.0, 1 / math.sqrt(8),  size=(6, 8))
R.W_3 = rng.normal(0.0, 1 / math.sqrt(6),  size=(5, 6))
R.b1 = rng.normal(0.0, 1.0, size=(8, 1))
R.b2 = rng.normal(0.0, 1.0, size=(6, 1))
R.b3 = rng.normal(0.0, 1.0, size=(5, 1))

X = rng.random((20, 10))                    # 10 exemples de 20 valeurs
classes = rng.integers(0, 5, size=10)
Y = np.zeros((5, 10))
Y[classes, np.arange(10)] = 1               # 10 réponses one-hot

def cout():
    A = R.propager(X,R.W_1, R.b1, R.W_2, R.b2, R.W_3, R.b3)
    return np.sum((A - Y) ** 2) / X.shape[1]

# ===== 2. Gradients de la rétropropagation =====
GW1, GW2, GW3, Gb1, Gb2, Gb3 = R.retropropagation(X, Y,R.W_1, R.b1, R.W_2, R.b2, R.W_3, R.b3)
g_retro = {"W_1": GW1, "W_2": GW2, "W_3": GW3, "b1": Gb1, "b2": Gb2, "b3": Gb3}

# ===== 3. Gradients numériques =====
def gradient_numerique(nom):
    P = getattr(R, nom)                     # la vraie matrice dans Reseau
    G = np.zeros_like(P)
    for idx in np.ndindex(P.shape):         # chaque paramètre, un par un
        origine = P[idx]
        P[idx] = origine + eps              # ajoute ε
        c_plus = cout()
        P[idx] = origine - eps              # retire 2ε
        c_moins = cout()
        P[idx] = origine                    # remet la valeur d'origine
        G[idx] = (c_plus - c_moins) / (2 * eps)
    return G

# ===== 4. Comparaison couche par couche =====
def verdict(err):
    if err < 1e-7: return "Parfait"
    if err < 1e-5: return "Probablement juste"
    if err < 1e-3: return "Suspect"
    return "FAUX"

lignes = []
for nom, g_r in g_retro.items():
    g_n = gradient_numerique(nom)
    err = np.linalg.norm(g_r - g_n) / (np.linalg.norm(g_r) + np.linalg.norm(g_n))
    lignes.append({"couche": nom[-1],
                   "type": "W" if nom.startswith("W") else "b",
                   "erreur relative": err,
                   "verdict": verdict(err)})

print(pd.DataFrame(lignes).sort_values(["couche", "type"]).to_string(index=False))