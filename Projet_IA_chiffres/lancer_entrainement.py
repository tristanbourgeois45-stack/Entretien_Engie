"""
Lance l'apprentissage du réseau (étape 7 du guide).
Usage :  python lancer_entrainement.py
"""
import matplotlib.pyplot as plt
import Reseau as R
from Donnees_chiffres import X_train, Y_train, X_val, Y_val

# ---- Réglages de départ du guide ----
EPOQUES = 20            ## attention, on voit clairement le surapprentissage pour un nombre trop grand d'époques
TAILLE_LOT = 10
ETA = 1.0     ## attention eta a une grande importance sur la cohérence entre entrainement et validation

print(f"Entraînement : {X_train.shape[1]} images, {EPOQUES} époques, lot = {TAILLE_LOT}, eta = {ETA}")

journal = R.entrainer(X_train, Y_train, EPOQUES, TAILLE_LOT, ETA, X_val, Y_val)

print(journal.round(4).to_string())
journal.to_csv("journal_entrainement.csv")
R.sauvagarder("poids_entraines.npz")
print("\nPoids sauvegardés dans poids_entraines.npz, journal dans journal_entrainement.csv")

# ---- Courbes ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(journal.index, journal["Cout d'entrainement"], label="entraînement")
ax1.plot(journal.index, journal["Cout de validation"], label="validation")
ax1.set_xlabel("époque"); ax1.set_ylabel("coût"); ax1.set_title("Coût"); ax1.legend()

ax2.plot(journal.index, journal["Precision d'entrainement"], label="entraînement")
ax2.plot(journal.index, journal["Precision de validation"], label="validation")
ax2.set_xlabel("époque"); ax2.set_ylabel("précision"); ax2.set_title("Précision"); ax2.legend()

plt.tight_layout()
plt.savefig("courbes_entrainement.png")
plt.show()
