"""Projet 1 : trier des pièces sur un tapis, et mesurer le taux d'erreur sur 300 images."""
import cv2
import numpy as np

COULEURS = {"rouge": (40, 40, 200), "vert": (60, 150, 40), "bleu": (190, 90, 30)}
TEINTES = {"rouge": 0, "vert": 57, "bleu": 109}
MM = 0.5                                               # millimètres par pixel

def image(rng):
    """Une pièce au hasard, tournée, éclairée au hasard, sur un tapis sale."""
    forme, coul = rng.choice(["disque", "carré", "triangle"]), rng.choice(list(COULEURS))
    img = np.full((240, 320, 3), 75.0)
    r, a = rng.uniform(28, 40), rng.uniform(0, 2 * np.pi)
    c = np.array([rng.uniform(60, 260), rng.uniform(60, 180)])
    n = {"disque": 90, "carré": 4, "triangle": 3}[forme]
    pts = c + r * np.column_stack([np.cos(a + np.arange(n) * 2 * np.pi / n), np.sin(a + np.arange(n) * 2 * np.pi / n)])
    m = np.zeros((240, 320), np.uint8); cv2.fillPoly(m, [pts.round().astype(np.int32)], 255)
    img[m > 0] = COULEURS[coul]
    for _ in range(6):                                 # taches et reflets
        p = rng.integers(0, 320), rng.integers(0, 240)
        cv2.circle(img, (int(p[0]), int(p[1])), int(rng.integers(2, 6)), (rng.uniform(40, 130),) * 3, -1)
    g = rng.uniform(0.55, 1.25) * np.linspace(rng.uniform(0.7, 1), 1, 320)[None, :, None]
    img = cv2.GaussianBlur(img * g, (3, 3), 0) + rng.normal(0, 7, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), (forme, coul, c)

def analyser(img):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 100, 30), (179, 255, 255))               # le tapis gris n'est pas saturé
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 800: return None
    M = cv2.moments(c); centre = np.array([M["m10"], M["m01"]]) / M["m00"]
    rempli = cv2.contourArea(c) / (np.pi * cv2.minEnclosingCircle(c)[1]**2)   # 1 disque, 0,64 carré, 0,41 triangle
    forme = "disque" if rempli > 0.80 else "carré" if rempli > 0.53 else "triangle"
    dedans = cv2.erode(m, k) > 0
    h = hsv[..., 0][dedans].astype(float) * np.pi / 90                # la teinte est un angle : moyenne circulaire
    t = np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) / 2 % 180
    ecart = {n: min(abs(t - v), 180 - abs(t - v)) for n, v in TEINTES.items()}
    coul = min(ecart, key=ecart.get)
    if ecart[coul] > 15 or min(abs(rempli - s) for s in (0.80, 0.53)) < 0.02:
        return "doute"
    return forme, coul, centre, np.degrees(np.arctan2(*(c[:, 0] - centre)[np.linalg.norm(c[:, 0] - centre, axis=1).argmax()][::-1]))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    juste = doute = faux = 0; err = []; vues = []
    for k in range(300):
        img, (f, c, p) = image(rng)
        r = analyser(img)
        if r is None or r == "doute": doute += 1
        elif r[:2] == (f, c): juste += 1; err.append(np.linalg.norm(r[2] - p) * MM)
        else: faux += 1
        if k < 6:
            v = img.copy()
            if r and r != "doute":
                cv2.circle(v, r[2].astype(int).tolist(), 4, (255, 255, 255), -1)
                cv2.putText(v, f"{r[0]} {r[1]}".replace("é", "e"), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            vues.append(v)
    print(f"300 pièces : {juste} justes, {doute} mises de côté, {faux} erreurs")
    print(f"position du centre : erreur moyenne {np.mean(err):.2f} mm, pire {np.max(err):.2f} mm")
    cv2.imwrite("img_tri.jpg", np.vstack([np.hstack(vues[:3]), np.hstack(vues[3:])]))
