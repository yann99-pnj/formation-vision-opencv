"""Leçon Formes : nettoyer, compter, mesurer, reconnaître."""
import cv2
import numpy as np

rng = np.random.default_rng(1)
m = np.zeros((300, 520), np.uint8)
cv2.circle(m, (70, 80), 40, 255, -1)
cv2.rectangle(m, (150, 40), (230, 120), 255, -1)
cv2.fillPoly(m, [np.array([[290, 120], [380, 120], [335, 42]])], 255)
cv2.rectangle(m, (60, 180), (240, 230), 255, -1)
cv2.circle(m, (330, 210), 45, 255, -1); cv2.circle(m, (330, 210), 20, 0, -1)
cv2.fillPoly(m, [np.array([[440 + 45 * np.cos(a), 150 + 45 * np.sin(a)] for a in np.arange(6) * np.pi / 3], int)], 255)
m[rng.random(m.shape) < 0.02] = 255                         # poussières
m[(rng.random(m.shape) < 0.02)] = 0                         # trous

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
compte = lambda i: cv2.connectedComponents(i)[0] - 1
propre = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
propre = cv2.medianBlur(propre, 9)                          # arrondit les bords rongés par le bruit
print(f"objets avant nettoyage : {compte(m)}, après : {compte(propre)}")

cs, h = cv2.findContours(propre, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
vue = cv2.cvtColor(propre, cv2.COLOR_GRAY2BGR)
for c, info in zip(cs, h[0]):
    if info[3] >= 0 or cv2.contourArea(c) < 100: continue   # un trou, ou un grain oublié
    aire, per = cv2.contourArea(c), cv2.arcLength(c, True)
    M = cv2.moments(c); cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    rond = 4 * np.pi * aire / per**2
    n = len(cv2.approxPolyDP(c, 0.04 * per, True))
    (w, l) = sorted(cv2.minAreaRect(c)[1])
    if n > 6:
        nom = "anneau" if info[2] >= 0 else "disque"        # info[2] : numéro du premier trou
    else:
        nom = {3: "triangle", 4: "carré" if l / w < 1.15 else "rectangle", 6: "hexagone"}.get(n, f"{n} côtés")
    print(f"({cx:3.0f},{cy:3.0f})  aire {aire:6.0f}  circularité {rond:.2f}  sommets {n}  -> {nom}")
    cv2.putText(vue, nom, (int(cx) - 40, int(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
cv2.imwrite("img_formes.jpg", np.hstack([cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), vue]))
