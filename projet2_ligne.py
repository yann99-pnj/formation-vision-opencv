"""Projet 2 : un robot suit une ligne avec sa caméra. Image, mesure et commande en boucle."""
import cv2
import numpy as np

F, HAUT, PITCH = 220.0, 0.15, np.radians(35)           # focale (px), hauteur (m), inclinaison
W, Hh = 320, 240
ECH = 200                                              # pixels par mètre du sol dessiné

def circuit():
    sol = np.full((int(4 * ECH), int(6 * ECH)), 175, np.uint8)
    t = np.linspace(0, 2 * np.pi, 400)
    pts = np.column_stack([3 + 2.2 * np.cos(t), 2 + 1.3 * np.sin(t) + 0.25 * np.sin(3 * t)])
    cv2.polylines(sol, [(pts * ECH).round().astype(np.int32)], True, 40, int(0.03 * ECH))
    return sol, pts

def homographie(x, y, th):
    """Du sol (pixels du plan) vers l'image de la caméra placée en x, y, cap th."""
    c, s, cp, sp = np.cos(th), np.sin(th), np.cos(PITCH), np.sin(PITCH)
    droite, devant = np.array([s, -c]), np.array([c, s])       # repère du sol vu de dessus
    R = np.array([[droite[0], droite[1], 0], [-sp * devant[0], -sp * devant[1], -cp], [cp * devant[0], cp * devant[1], -sp]])
    t = -R @ np.array([x, y, HAUT])
    K = np.array([[F, 0, W / 2], [0, F, Hh / 2], [0, 0, 1]])
    return K @ np.column_stack([R[:, 0], R[:, 1], t]) @ np.diag([1 / ECH, 1 / ECH, 1])

def mesurer(img):
    """Écart horizontal de la ligne, dans une bande de l'image. None si perdue."""
    bande = cv2.GaussianBlur(img[110:150], (5, 5), 0)
    s, m = cv2.threshold(bande, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bande.max() < 60 or bande[m > 0].mean() > 0.6 * bande[m == 0].mean(): return None   # pas de vrai contraste
    n, _, st, ce = cv2.connectedComponentsWithStats(m)
    k = [i for i in range(1, n) if st[i, 4] > 60]
    return None if not k else (ce[max(k, key=lambda i: st[i, 4])][0] - W / 2) / (W / 2)

def essai(v, kp, kd, bruit=8, tours=1.0, sauver=False):
    sol, pts = circuit(); rng = np.random.default_rng(0)
    x, y, th = pts[0, 0], pts[0, 1] - 0.03, np.pi / 2
    e0 = 0.0; ecarts = []; perdu = 0; dt = 1 / 30
    longueur = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    for k in range(int(tours * longueur / v / dt)):
        img = cv2.warpPerspective(sol, homographie(x, y, th), (W, Hh), borderValue=175)
        img = np.clip(img * np.linspace(1.1, 0.6, W) + rng.normal(0, bruit, img.shape), 0, 255).astype(np.uint8)
        if sauver and k == 60: cv2.imwrite("img_ligne.jpg", img)
        e = mesurer(img)
        if e is None:
            perdu += 1; e = np.sign(e0) * 1.0                       # on tourne vers le dernier côté connu
        w = -(kp * e + kd * (e - e0) / dt); e0 = e
        w = np.clip(w, -4, 4)
        th += w * dt; x += v * np.cos(th) * dt; y += v * np.sin(th) * dt
        ecarts.append(np.linalg.norm(pts - [x, y], axis=1).min())
        if ecarts[-1] > 0.5: return "sorti de la piste"
    return f"tour bouclé, écart moyen {np.mean(ecarts)*1000:.0f} mm, pire {np.max(ecarts)*1000:.0f} mm, images sans ligne {perdu}"

if __name__ == "__main__":
    for v, kp, kd in ((0.3, 0.3, 0), (0.3, 2, 0), (0.3, 2, 0.1), (0.8, 2, 0.1), (0.8, 5, 0.2)):
        print(f"v={v} m/s, kp={kp}, kd={kd} : {essai(v, kp, kd, sauver=(v == 0.3 and kd > 0))}")
