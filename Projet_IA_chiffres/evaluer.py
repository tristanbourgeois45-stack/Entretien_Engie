"""
Évaluation du réseau entraîné (étapes 9.1 et 9.4 du guide).
À lancer APRÈS lancer_entrainement.py, qui crée poids_entraines.npz.
Usage :  python evaluer.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Reseau as R
from Donnees_chiffres import X_val, Y_val, X_test, Y_test

# ---- 1. Recharger les poids appris (sans réentraîner) ----
R.charger("poids_entraines.npz")

# ---- 2. Précision sur la validation (pour rappel) ----
vrais_val = np.argmax(Y_val, axis=0)
print(f"Précision de validation : {R.predire_etiquette(X_val, vrais_val):.2%}")

# ---- 3. Matrice de confusion sur la validation (étape 9.1) ----
predits_val = R.predire(X_val)
confusion = pd.crosstab(pd.Series(vrais_val, name="vrai"),
                        pd.Series(predits_val, name="prédit"))
print("\nMatrice de confusion (validation) :")
print(confusion)

precision_par_chiffre = np.diag(confusion) / confusion.sum(axis=1)
print("\nPrécision par chiffre :")
print(precision_par_chiffre.map("{:.1%}".format).to_string())

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(confusion.values, cmap="Blues")
for i in range(10):
    for j in range(10):
        ax.text(j, i, confusion.values[i, j], ha="center", va="center", fontsize=8)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("prédit"); ax.set_ylabel("vrai")
ax.set_title("Matrice de confusion (validation)")
plt.tight_layout()
plt.savefig("matrice_confusion.png")

# ---- 4. Évaluation finale sur le jeu de test (étape 9.4) ----
# Le guide est clair : une seule fois, tout à la fin, avec ton meilleur réseau.
vrais_test = np.argmax(Y_test, axis=0)
print(f"\nPrécision de TEST (chiffre final à annoncer) : {R.predire_etiquette(X_test, vrais_test):.2%}")

plt.show()
