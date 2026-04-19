import numpy as np
import cv2
from descripteurs import concat_feat
import joblib
from distances import RechercheImageSimilaire
from sklearn.ensemble import RandomForestClassifier

signatures = np.load("Signatures_concat.npy", allow_pickle=True)
X = signatures[:, :-2].astype(float)
y = signatures[:, -2]
model = joblib.load("model.pkl")

chemin_requete = "dataset/bear/3a8b120f53.jpg"  
carac = concat_feat(chemin_requete)
classe_predite = model.predict([carac])[0]
print("Classe prédite :", classe_predite)
signatures_filtrees = [x for x in signatures if x[-2] == classe_predite]
signatures_filtrees = np.array(signatures_filtrees, dtype=object)
resultats = RechercheImageSimilaire(bdd_signature=signatures_filtrees,requette=carac,distance="euclidienne",K=5)
for i, res in enumerate(resultats):
    chemin = res[1]
    image = cv2.imread(f"dataset/{chemin}",0)
    if image is None:
        raise ValueError(f"Image non trouvée: {chemin}")
    cv2.imshow(f"Resultat {i}", image)

cv2.waitKey(0)
cv2.destroyAllWindows()