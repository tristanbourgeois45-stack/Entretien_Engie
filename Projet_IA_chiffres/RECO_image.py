"""
Reconnaît un chiffre sur une photo que tu as prise toi-même.
Usage :  python reconnaitre_chiffre.py            (utilise CHEMIN_IMAGE)
         python reconnaitre_chiffre.py photo.png  (ou une autre image)
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import Reseau as rs

DOSSIER = "/Users/tristanbourgeois/Documents/centrale/Entretien_Engie/Projet_IA_chiffres/"
CHEMIN_POIDS = DOSSIER + "poids_entraines.npz"
CHEMIN_IMAGE = DOSSIER + "image/image.png"


def preparer_image(chemin):
    """Transforme une photo en colonne (784, 1) au format MNIST."""
    # 1. Niveaux de gris, valeurs 0-255
    pixels = np.asarray(Image.open(chemin).convert("L"), dtype=np.float64)

    # 2. Chiffre blanc sur fond noir (on n'inverse que si le fond est clair)
    if pixels.mean() > 127:
        pixels = 255 - pixels

    # 3. Fond bien noir : on efface ombres et grain du papier
    pixels[pixels < pixels.mean() + pixels.std()] = 0

    # 4. Recadrer sur le chiffre (sinon il devient minuscule une fois réduit)
    lignes = np.where(pixels.max(axis=1) > 0)[0]
    colonnes = np.where(pixels.max(axis=0) > 0)[0]
    pixels = pixels[lignes[0]:lignes[-1] + 1, colonnes[0]:colonnes[-1] + 1]         ## permet de découper le chiffre et de "jetter" le reste

    # 5. Réduire pour tenir dans 20 × 20 en gardant les proportions
    h, w = pixels.shape
    echelle = 20 / max(h, w)
    taille = (max(1, round(w * echelle)), max(1, round(h * echelle)))               ## round permet d'arondir le chiffre à l'entier le plus proche
    chiffre = np.asarray(Image.fromarray(pixels.astype(np.uint8)).resize(taille), dtype=np.float64)

    # 6. Le coller au centre d'une image 28 × 28 noire, comme dans MNIST
    image = np.zeros((28, 28))
    h, w = chiffre.shape
    haut, gauche = (28 - h) // 2, (28 - w) // 2
    image[haut:haut + h, gauche:gauche + w] = chiffre

    # 7. Centrer sur le « centre de gravité » de l'encre, comme MNIST
    ys, xs = np.indices(image.shape)
    dy = round(14 - (ys * image).sum() / image.sum())
    dx = round(14 - (xs * image).sum() / image.sum())
    image = np.roll(image, (dy, dx), axis=(0, 1))

    # 8. Même normalisation qu'à l'entraînement
    return image / 255


def reconnaitre(chemin_image):
    image = preparer_image(chemin_image)
    x = image.reshape(784, 1)                       # une image = une colonne

    sorties = rs.propager(x, rs.W_1, rs.b1, rs.W_2, rs.b2, rs.W_3, rs.b3).ravel()
    return int(np.argmax(sorties)), sorties, image


if __name__ == "__main__":
    chemin_image = sys.argv[1] if len(sys.argv) > 1 else CHEMIN_IMAGE

    rs.charger(CHEMIN_POIDS)
    chiffre, sorties, image = reconnaitre(chemin_image)

    print(f"Tu m'as montré un {chiffre}")

    plt.imshow(image, cmap="gray")
    plt.title(f"Ce que voit le réseau → {chiffre}")
    plt.axis("off")
    plt.show()
