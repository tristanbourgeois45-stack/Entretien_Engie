import numpy as np
import pandas as pd
import math
import time

import Donnees_chiffres as DC

""" création d'un réseau de neuronnes 784 * 16 * 16 * 10 """

"""     Initialisation des matrices de poids/biais    """

rng = np.random.default_rng(0)
W_1 = rng.normal(loc=0.0, scale= 1 / math.sqrt(784), size=(16, 784))
W_2 = rng.normal(loc=0.0, scale= 1 / math.sqrt(16), size=(16, 16))
W_3 = rng.normal(loc=0.0, scale= 1 / math.sqrt(10), size=(10, 16))

b1 = rng.normal(loc = 0.0, scale = 1,size = (16,1))
b2 = rng.normal(loc = 0.0, scale = 1,size = (16,1))
b3 = rng.normal(loc = 0.0, scale = 1,size = (10,1))

Taille = W_1.size + b1.size + W_2.size + b2.size + W_3.size + b3.size
print(Taille)

"""             création fonction sigmoide              """

def sig(Z):
    return 1 / (1 + np.exp(-Z))

def sig_deriv(z):
    return sig(z) * (1 - sig(z))

"""                 propagation                 """

def propager(X,W_1, b1, W_2, b2, W_3, b3):

    Z_1 = W_1 @ X + b1
    A_1 = sig(Z_1)
    Z_2 = W_2 @ A_1 + b2
    A_2 = sig(Z_2)
    A_f = sig(W_3 @ A_2 + b3)

    return A_f

def propager_detail(X,W_1, b1, W_2, b2, W_3, b3):

    L_Z = []
    L_A = [X]

    Z_1 = W_1 @ X + b1
    L_Z.append(Z_1)
    A_1 = sig(Z_1)
    L_A.append(A_1)
    Z_2 = W_2 @ A_1 + b2
    L_Z.append(Z_2)
    A_2 = sig(Z_2)
    L_A.append(A_2)
    Z_3 = W_3 @ A_2 + b3
    L_Z.append(Z_3)
    A_f = sig(Z_3)
    L_A.append(A_f)

    return L_Z,L_A   ### cette fonction renvera les liste L_A et L_Z, chaque Z_i correspondra à l'élément i de la matrice Z_i

"""                     Prédiction                      """

def predire(X,W_1, b1, W_2, b2, W_3, b3):
    A_f = propager(X,W_1, b1, W_2, b2, W_3, b3)
    return np.argmax(A_f,axis = 0)

def predire_etiquette(X,etiquettes,W_1, b1, W_2, b2, W_3, b3):
    return np.mean(predire(X,W_1, b1, W_2, b2, W_3, b3) == etiquettes)

def Cout(X, Y):
    m = X.shape[1]
    A = propager(X,W_1, b1, W_2, b2, W_3, b3)
    ecarts = []

    for j in range(m):
        ecart_j = 0
        for k in range(10):
            ecart_j += (A[k, j] - Y[k, j]) ** 2
        ecarts.append(ecart_j)

    return sum(ecarts) / m

def Cout_2(X,Y):
    A = propager(X)
    return np.sum ((A - Y) ** 2)/X.shape[1]

"""                     Rétropropagation                    """

def retropropagation(X, Y,W_1, b1, W_2, b2, W_3, b3):

    m = X.shape[1]
    L_Z, L_A = propager_detail(X,W_1, b1, W_2, b2, W_3, b3)

    Z1, Z2, Z3 = L_Z[0], L_Z[1], L_Z[2]
    A0, A1, A2, A3 = L_A[0], L_A[1], L_A[2], L_A[3]

    delta_3 = 2 * (A3 - Y) * sig_deriv(Z3)
    delta_2 = (W_3.T @ delta_3) * sig_deriv(Z2)
    delta_1 = (W_2.T @ delta_2) * sig_deriv(Z1)

    GW3 = delta_3 @ (A2.T) / m
    GW2 = delta_2 @ (A1.T) / m
    GW1 = delta_1 @ (A0.T) / m

    Gb1 = delta_1.mean(axis = 1, keepdims = True)
    Gb2 = delta_2.mean(axis = 1, keepdims = True)
    Gb3 = delta_3.mean(axis = 1, keepdims = True)

    return GW1, GW2, GW3, Gb1, Gb2, Gb3

def mise_a_jour(X_lot,Y_lot,eta):

    global W_1, W_2, W_3, b1, b2, b3
    GW1, GW2, GW3, Gb1, Gb2, Gb3 = retropropagation(X_lot, Y_lot,W_1, b1, W_2, b2, W_3, b3)

    W_1 -= eta * GW1
    W_2 -= eta * GW2
    W_3 -= eta * GW3
    b1 -= eta * Gb1
    b2 -= eta * Gb2
    b3 -= eta * Gb3

## À la fin de chaque époque, ajoute une ligne au journal : époque, coût et précision d’entraînement
## coût et précision de validation, durée. Renvoie un DataFrame pandas.

def entrainer(X, Y, epoques, taille_lot, eta, X_val, Y_val):

    m = X.shape[1]
    rng = np.random.default_rng()
    Journal = {}

    etiq_train = np.argmax(Y, axis=0)
    etiq_val   = np.argmax(Y_val, axis=0)

    for epoque in range(epoques):
        debut_epoque = time.perf_counter()   # chronomètre

        ordre = rng.permutation(m)           # permet de permuter l'ordre des colonnes
        for debut in range(0, m, taille_lot):
            echantillon = ordre[debut:debut + taille_lot]
            mise_a_jour(X[:, echantillon], Y[:, echantillon], eta)

        duree = time.perf_counter() - debut_epoque

        Journal[epoque] = {
            "Cout d'entrainement":      Cout(X, Y),
            "Precision d'entrainement": predire_etiquette(X, etiq_train,W_1, b1, W_2, b2, W_3, b3),
            "Cout de validation":       Cout(X_val, Y_val),
            "Precision de validation":  predire_etiquette(X_val, etiq_val,W_1, b1, W_2, b2, W_3, b3),
            "Duree (s)":                duree,
        }

    Journal = pd.DataFrame.from_dict(Journal, orient="index")
    Journal.index.name = "epoque"
    return Journal

def sauvegarder(chemin):
    np.savez(chemin,W_1 = W_1,W_2 = W_2,W_3 = W_3, b1 = b1, b2 = b2, b3 = b3)

def charger(chemin):
    global W_1,W_2,W_3,b1,b2,b3
    donnees = np.load(chemin)
    W_1,W_2,W_3 = donnees["W_1"], donnees["W_2"], donnees["W_3"]
    b1,b2,b3 =  donnees["b1"], donnees["b2"], donnees["b3"]




taille_lots = 32
epoques = 10

X_train = DC.X_train
X_val = DC.X_val
Y_train = DC.Y_train

etiq_train, etiq_test = DC.etiq_train,DC.etiq_test


"""     Améliorations possibles du modèles :
            - changer le nombre de neuronnes cachés
            - utliser l'entropie croisée au lieu du coût quadratique"""






