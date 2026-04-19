import numpy as np
from scipy.spatial import distance

def manhattan(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    return np.sum(np.abs(v1-v2))

def chebyshev(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    return np.max(np.abs(v1-v2))

def euclidienne(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    return np.sqrt(np.sum((v1-v2)**2)) 

def canberra_dist(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    return distance.canberra(v1,v2)

def cosinus(v1, v2):
    v1 = np.array(v1).astype('float')
    v2 = np.array(v2).astype('float')
    
    num = np.dot(v1, v2)
    den = np.linalg.norm(v1) * np.linalg.norm(v2)
    if den == 0:
        return 1    
    return 1 - (num / den)

def RechercheImageSimilaire(bdd_signature, requette, distance, K):
    list_img=[]
    for x in bdd_signature:
        cara, label, chemin = x[:-2], x[-2], x[-1]

        if distance=='canberra':
            dist = canberra_dist(cara, requette)
        elif distance=='euclidienne':
            dist = euclidienne(cara, requette)
        elif distance=='chebyshev':
            dist = chebyshev(cara, requette)
        elif distance == 'cosinus':
            dist = cosinus(cara, requette)
        else:
            dist = manhattan(cara, requette)

        list_img.append((dist, chemin, label))

    list_img.sort(key=lambda x: x[0])
    return list_img[:K]