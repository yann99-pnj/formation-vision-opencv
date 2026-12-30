"""Leçon Contours : Sobel à la main, puis Canny."""
import cv2
import numpy as np
from scene import balles

marche = np.zeros((5, 8)); marche[:, 4:] = 100
Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
print("Sobel horizontal sur une marche de 100 :", cv2.filter2D(marche, -1, Kx)[2].astype(int))

g = cv2.cvtColor(balles()[0], cv2.COLOR_BGR2GRAY)
g = np.clip(g + np.random.default_rng(1).normal(0, 14, g.shape), 0, 255).astype(np.uint8)
sorties = [g]
for flou, bas, haut in ((0, 40, 100), (5, 40, 100), (5, 15, 40), (5, 150, 300)):
    i = cv2.GaussianBlur(g, (flou, flou), 0) if flou else g
    c = cv2.Canny(i, bas, haut)
    n, _ = cv2.connectedComponents(c, connectivity=8)
    print(f"flou {flou}, seuils {bas}/{haut} : {np.count_nonzero(c):6d} pixels de contour, {n - 1:4d} morceaux")
    sorties.append(c)
cv2.imwrite("img_canny.jpg", np.hstack([sorties[0], sorties[1], sorties[2]]))
