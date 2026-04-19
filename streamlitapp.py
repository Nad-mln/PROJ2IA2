import streamlit as st
import numpy as np
import cv2
import joblib
from descripteurs import concat_feat
from distances import RechercheImageSimilaire

st.set_page_config(layout="wide")
st.markdown("<h1 style='text-align:center;'>Application CBIR</h1>", unsafe_allow_html=True)

signatures = np.load("Signatures_concat.npy", allow_pickle=True)
model = joblib.load("model.pkl")

col1, col2, col3 = st.columns([1,2,1])

with col2:
    image_file = st.file_uploader("Choisir une image", type=["jpg", "png"])
    k = st.selectbox("Nombre d'images similaires", [3,5,7,10])
    distance = st.selectbox("Distance utilisée", ["euclidienne","canberra","cosinus"])

if image_file:
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
    st.image(image, channels="BGR")
    st.markdown("</div>", unsafe_allow_html=True)
    chemin = "temp.jpg"
    cv2.imwrite(chemin, image)
    carac = concat_feat(chemin)
    classe = model.predict([carac])[0]
    st.markdown(f"<p style='text-align:center;'>Classe prédite : {classe}</p>", unsafe_allow_html=True)
    filt = [x for x in signatures if x[-2] == classe]
    filt = np.array(filt, dtype=object)
    results = RechercheImageSimilaire(filt, carac, distance, k)
    st.markdown("<p style='text-align:center;'>Résultats</p>", unsafe_allow_html=True)
    cols = st.columns(4)
    for i, res in enumerate(results):
        img_path = "dataset/" + res[1]
        img = cv2.imread(img_path)
        with cols[i % 4]:
            st.image(img, channels="BGR")