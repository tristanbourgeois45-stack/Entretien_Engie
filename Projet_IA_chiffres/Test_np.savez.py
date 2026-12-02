import numpy as np
import pandas as pd



chemin = "/Users/tristanbourgeois/documents/centrale/Entretien_Engie/Projet_IA_chiffres/test_savez.txt"

def charger(chemin):
    np.savez(chemin,W_1 = 1000000)

charger(chemin)