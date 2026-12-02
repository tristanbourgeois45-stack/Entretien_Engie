import gzip
import os
import struct
import urllib.request
import numpy as np

MIROIR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DOSSIER = "mnist_data"
FICHIERS = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz",  "t10k-labels-idx1-ubyte.gz"]


def telecharger():
    os.makedirs(DOSSIER, exist_ok=True)
    for nom in FICHIERS:
        chemin = os.path.join(DOSSIER, nom)
        if not os.path.exists(chemin):
            print("Téléchargement de", nom)
            urllib.request.urlretrieve(MIROIR + nom, chemin)


def lire_images(nom):
    with gzip.open(os.path.join(DOSSIER, nom), "rb") as f:
        magique, n, lignes, colonnes = struct.unpack(">IIII", f.read(16))
        assert magique == 2051, "ce n'est pas un fichier d'images"
        pixels = np.frombuffer(f.read(), dtype=np.uint8)
    return pixels.reshape(n, lignes, colonnes)          # (n, 28, 28)


def lire_etiquettes(nom):
    with gzip.open(os.path.join(DOSSIER, nom), "rb") as f:
        magique, n = struct.unpack(">II", f.read(8))
        assert magique == 2049, "ce n'est pas un fichier d'étiquettes"
        return np.frombuffer(f.read(), dtype=np.uint8)  # (n,)


telecharger()
images_train = lire_images("train-images-idx3-ubyte.gz")
images_train = images_train.astype(np.float64)/255
etiq_train   = lire_etiquettes("train-labels-idx1-ubyte.gz")
images_test  = lire_images("t10k-images-idx3-ubyte.gz")
images_test = images_test.astype(np.float64)/255
etiq_test    = lire_etiquettes("t10k-labels-idx1-ubyte.gz")

# print(images_train.shape, etiq_train.shape)   # (60000, 28, 28) (60000,)
# print(images_test.shape,  etiq_test.shape)    # (10000, 28, 28) (10000,)

def flatten_images(image):

    new_im = []
    for elements in image:
        images = []
        for i in elements:
            images.extend(i)     ## attention à bien mettre le extend qui permet de ne pas faire planter le programme
        new_im.append(images)       ## permet d'ajouter sans concaténer

    return np.array(new_im)

images_train =  flatten_images(images_train).T
images_test = flatten_images(images_test).T


def one_hot(etiquette):

    etiquette = np.asarray(etiquette).astype(int)
    N = len(etiquette)
    mat_0 = np.zeros((10,N))
    mat_0[etiquette, np.arange(N)] = 1.0

    return mat_0

etiq_train = one_hot(etiq_train)
etiq_test = one_hot(etiq_test)

## on cherche à avoir 50 000 images d'entrainement et 10 000 images de test/validation

# print(images_train.shape,images_test.shape,etiq_train.shape,etiq_test.shape)

X_train = images_train[:,:50000]
Y_train = etiq_train[:,:50000]

X_val = images_train[:,50000:]
Y_val = etiq_train[:,50000:]

X_test = images_train[:,50000:]
Y_test = etiq_train[:,50000:]

# print(X_train.shape,Y_train.shape,X_val.shape,Y_val.shape,X_test.shape,Y_test.shape)

"""  X_train.shape = (784,50 000)
    Y_train.shape = (10,50 000)
    
    X_val.shape = (784,10 000)
    Y_val.shape = (10,10 000)
    
    X_test.shape = (784,10 000)
    Y_test.shape = (10,10 000)  """


