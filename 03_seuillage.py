"""Leçon Seuillage : global, Otsu, adaptatif sur une page mal éclairée."""
import cv2
import numpy as np
from scene import texte, iou

img, vrai = texte()
_, fixe = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
s, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
adapt = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 15)
for nom, m in (("seuil fixe 100", fixe), (f"Otsu (choisit {s:.0f})", otsu), ("adaptatif", adapt)):
    print(f"{nom:20s} recouvrement avec la vraie encre : {iou(m, vrai):.2f}")
cv2.imwrite("img_seuils.jpg", np.vstack([np.hstack([img, otsu]), np.hstack([fixe, adapt])]))
