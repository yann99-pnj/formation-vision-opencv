"""Leçon Caméra : retrouver la focale et la distorsion avec un damier (vues simulées)."""
import cv2
import numpy as np

rng = np.random.default_rng(0)
K = np.array([[620.0, 0, 325], [0, 618, 238], [0, 0, 1]])
dist = np.array([-0.28, 0.09, 0, 0, 0])
damier = np.zeros((9 * 6, 3), np.float32)
damier[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 25                 # cases de 25 mm

def vues(n, inclinaison):
    obj, img = [], []
    while len(img) < n:
        r = rng.uniform(-inclinaison, inclinaison, 3)
        t = np.array([rng.uniform(-160, 0), rng.uniform(-110, 0), rng.uniform(350, 700)])
        p, _ = cv2.projectPoints(damier, r, t, K, dist)
        if (p > 5).all() and (p[..., 0] < 635).all() and (p[..., 1] < 475).all():
            obj.append(damier); img.append((p + rng.normal(0, 0.2, p.shape)).astype(np.float32))
    return obj, img

print("vraie focale 620, centre (325, 238), k1 = -0.28")
for n, inc in ((15, 0.02), (4, 0.6), (15, 0.6)):
    e, Kc, d, _, _ = cv2.calibrateCamera(*vues(n, inc), (640, 480), None, None)
    print(f"{n:2d} vues, inclinées de {np.degrees(inc):2.0f} deg au plus : erreur {e:.2f} px, "
          f"focale {Kc[0, 0]:6.1f}, centre ({Kc[0, 2]:.0f}, {Kc[1, 2]:.0f}), k1 {d.ravel()[0]:+.2f}")
p = cv2.projectPoints(np.float32([[300, 0, 700]]), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
s = cv2.projectPoints(np.float32([[300, 0, 700]]), np.zeros(3), np.zeros(3), K, None)[0].ravel()
print(f"au bord de l'image, la distorsion déplace un point de {np.hypot(*(p - s)):.0f} pixels")
