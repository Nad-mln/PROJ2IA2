# Projet IA2 - CBIR avec classification

Ce projet porte sur l’amélioration d’un système de recherche d’images basée sur le contenu (CBIR) en ajoutant une étape de classification automatique.

Le principe est de prédire la classe d’une image avant de lancer la recherche, afin de limiter la comparaison aux images les plus pertinentes.

---

## Fonctionnement

### 1. Extraction des caractéristiques
Les images sont transformées en vecteurs numériques à l’aide de :
- GLCM
- Haralick
- BitDesc
- combinaison des descripteurs

---

### 2. Classification
Plusieurs modèles sont entraînés et comparés :
- Random Forest
- SVM
- Decision Tree

Le modèle le plus performant est retenu pour la suite.

---

### 3. Recherche CBIR
Pour une image requête :
1. extraction des caractéristiques
2. prédiction de la classe
3. recherche d’images similaires dans cette classe

Mesures de distance utilisées :
- Euclidienne
- Cosinus
- Canberra

---

## Interface

Une application Streamlit permet de :
- téléverser une image
- choisir le nombre de résultats
- sélectionner une distance et un descripteur
- afficher les images similaires

---

## Observations

- Le choix du descripteur influence fortement les résultats
- Les performances varient selon le modèle utilisé
- Le filtrage par classe améliore la pertinence des résultats

---

## Auteur

Nadège