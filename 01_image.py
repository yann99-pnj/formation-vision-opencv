"""Leçon Image : une image est un tableau de nombres."""
import cv2
import numpy as np

img = np.zeros((120, 200, 3), np.uint8)               # 120 lignes, 200 colonnes, 3 couleurs
img[:, :] = (200, 120, 40)                            # attention : Bleu, Vert, Rouge
cv2.circle(img, (150, 60), 30, (0, 0, 255), -1)       # centre donné en (x, y)
print("forme (lignes, colonnes, canaux) :", img.shape, " type :", img.dtype)
print("pixel ligne 60, colonne 150      :", img[60, 150], "-> rouge")
zone = img[30:90, 120:180]                            # découpe : lignes d'abord
print("zone :", zone.shape)

a, b = np.full((1, 3), 250, np.uint8), np.full((1, 3), 10, np.uint8)
print("NumPy  250 + 10 =", (a + b)[0, 0], " (déborde et repart de zéro)")
print("OpenCV 250 + 10 =", cv2.add(a, b)[0, 0], "(reste à 255)")

gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("gris du fond :", gris[0, 0], "= 0,114 x 200 + 0,587 x 120 + 0,299 x 40 =", round(.114*200 + .587*120 + .299*40))
