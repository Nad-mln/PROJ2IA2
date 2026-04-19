import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

data = np.load("Signatures_concat.npy", allow_pickle=True)

X = data[:, :-2].astype(float)
y = data[:, -2]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

models = {"Decision Tree": DecisionTreeClassifier(),"SVM": SVC(),"Random Forest": RandomForestClassifier()}

for name, model in models.items():
    print(f"\n=== {name} ===")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)
joblib.dump(best_model, "model.pkl")
print("Modèle sauvegardé")
cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm)
plt.title("Matrice de confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.colorbar()
plt.show()