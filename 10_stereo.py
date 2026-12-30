"""Leçon Profondeur : deux caméras, une distance."""
import cv2
import numpy as np

F, B = 600.0, 0.12                                     # focale (px), écart entre caméras (m)
for z in (0.5, 1, 2, 5, 10):
    d = F * B / z
    print(f"à {z:4.1f} m : disparité {d:6.1f} px, une erreur de 0,5 px vaut {z**2 / (F * B) * 0.5 * 100:6.1f} cm")

rng = np.random.default_rng(0)
texture = cv2.GaussianBlur(rng.integers(0, 256, (240, 640), np.uint8), (3, 3), 0)
vraie = np.full((240, 480), 18.0)                      # fond à 4 m
vraie[60:180, 170:300] = 48                            # boîte à 1,5 m
gauche = texture[:, 80:560]
X, Y = np.meshgrid(np.arange(480), np.arange(240))
droite = np.zeros_like(gauche)
for d in (18, 48):                                     # le proche recouvre le lointain
    m = vraie == d
    xs = X[m] - d; ok = xs >= 0
    droite[Y[m][ok], xs[ok]] = gauche[m][ok]
disp = cv2.StereoSGBM_create(0, 64, 7, 8 * 49, 32 * 49).compute(gauche, droite) / 16
for nom, z in (("fond", (slice(20, 220), slice(350, 460))), ("boîte", (slice(80, 160), slice(200, 280)))):
    print(f"{nom:6s}: disparité médiane {np.median(disp[z]):.1f} px, distance {F * B / np.median(disp[z]):.2f} m")
