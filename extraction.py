from descripteurs import glcm_gray, haralick_feat, concat_feat
import os
import numpy as np

def extraction(chemin_dossier):
    list_carac = []
    for root, _, files in os.walk(chemin_dossier):
        for file in files:
            if file.lower().endswith(('.png','jpeg','jpg','bmp')):
                relative_path = os.path.relpath(os.path.join(root,file), chemin_dossier)
                path = os.path.join(root,file)
                carac = concat_feat(path)
                class_name = os.path.dirname(relative_path)
                carac = carac + [class_name, relative_path]
                list_carac.append(carac)

    signatures = np.array(list_carac, dtype=object)
    np.save('Signatures_concat', signatures)

if __name__ == '__main__':
    extraction('dataset/')