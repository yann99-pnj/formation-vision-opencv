"""Leçon Filtres : quel flou contre quel bruit ?"""
import cv2
import numpy as np
from scene import balles

propre = cv2.cvtColor(balles(lumiere=False)[0], cv2.COLOR_BGR2GRAY)
propre = cv2.medianBlur(propre, 5)
rng = np.random.default_rng(0)
gauss = np.clip(propre + rng.normal(0, 20, propre.shape), 0, 255).astype(np.uint8)
sel = propre.copy(); r = rng.random(propre.shape); sel[r < 0.04] = 0; sel[r > 0.96] = 255
psnr = lambda a: cv2.PSNR(propre, a)
print("PSNR (dB, plus grand = mieux)   bruit gaussien   sel et poivre")
for nom, f in (("aucun filtre", lambda i: i), ("moyenne 5x5", lambda i: cv2.blur(i, (5, 5))),
               ("gaussien 5x5", lambda i: cv2.GaussianBlur(i, (5, 5), 0)), ("médiane 5x5", lambda i: cv2.medianBlur(i, 5)),
               ("bilatéral", lambda i: cv2.bilateralFilter(i, 9, 60, 5))):
    print(f"{nom:30s}      {psnr(f(gauss)):5.1f}            {psnr(f(sel)):5.1f}")
