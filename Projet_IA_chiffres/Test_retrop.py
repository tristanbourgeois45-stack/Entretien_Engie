import numpy as np
import pandas as pd
import math as m
import Reseau as R

from Donnees_chiffres import *

echantillon_10 = X_train[:10, :]
print(echantillon_10.shape)

eps = 10 ** (-5)

""" Création d'un mini réseau-test de taille 20 * 8 * 6 * 5 """

rng = np.random.default_rng(0)
R.W_1 = rng.normal(loc=0.0, scale= 1 / m.sqrt(20), size=(8, 20))
R.W_2 = rng.normal(loc=0.0, scale= 1 / m.sqrt(8), size=(6, 8))
R.W_3 = rng.normal(loc=0.0, scale= 1 / m.sqrt(6), size=(5, 6))

R.b1 = np.zeros((8, 1))
R.b2 = np.zeros((6, 1))
R.b3 = np.zeros((5, 1))

X = rng.random((20,10))
classes = rng.integers(0, 5, size=10)
Y = np.zeros((5, 10))
Y[classes, np.arange(10)] = 1

## on va essayer de le tester sur 10 images



