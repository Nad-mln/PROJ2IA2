import cv2
from skimage.feature import graycomatrix, graycoprops
from mahotas.features import haralick
import numpy as np


def glcm_gray(chemin):
    image = cv2.imread(chemin, 0)
    co_matrice = graycomatrix(image, [1], [np.pi/2], None, symmetric=False, normed=False)
    contrast = graycoprops(co_matrice, 'contrast')[0,0]
    dissimilarity = graycoprops(co_matrice, 'dissimilarity')[0,0]
    homogeneity = graycoprops(co_matrice, 'homogeneity')[0,0]
    correlation = graycoprops(co_matrice, 'correlation')[0,0]
    energy = graycoprops(co_matrice, 'energy')[0,0]
    ASM = graycoprops(co_matrice, 'ASM')[0,0]

    return [float(contrast), float(dissimilarity), float(homogeneity),
            float(correlation), float(energy), float(ASM)]


def haralick_feat(chemin):
    data = cv2.imread(chemin, 0)
    features = haralick(data).mean(0).tolist()
    return [float(x) for x in features]


def concat_feat(chemin):
    return glcm_gray(chemin) + haralick_feat(chemin)