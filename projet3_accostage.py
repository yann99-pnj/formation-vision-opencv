"""Projet 3 : se garer devant une borne marquée d'un ArUco, à 30 cm et bien en face."""
import cv2
import numpy as np

K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]); TAILLE = 0.12       # marqueur de 12 cm
DICO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARQUE = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(DICO, 7, 240), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
s = TAILLE / 2
COINS = np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])            # ordre d'OpenCV
REGLAGE = cv2.aruco.DetectorParameters(); REGLAGE.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detecteur = cv2.aruco.ArucoDetector(DICO, REGLAGE)

def photo(x, y, th, rng):
    """Robot en (x, y), cap th ; marqueur à l'origine, face aux x positifs. Caméra à sa hauteur."""
    c, sn = np.cos(th), np.sin(th)
    R = np.array([[sn, -c, 0], [0, 0, -1], [c, sn, 0]])                         # monde -> caméra
    p = np.array([[0, a, b] for a, b in ((-1.5*s, 1.5*s), (1.5*s, 1.5*s), (1.5*s, -1.5*s), (-1.5*s, -1.5*s))])
    q = (R @ (p - [x, y, 0]).T).T
    if (q[:, 2] < 0.05).any(): return np.full((480, 640), 110, np.uint8)
    u = (K @ q.T).T; u = (u[:, :2] / u[:, 2:]).astype(np.float32)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]), u)
    img = cv2.warpPerspective(MARQUE, H, (640, 480), flags=cv2.INTER_AREA, borderValue=110)
    return np.clip(cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)

def pose(img, avant=None):
    """Position (distance, côté, cap) dans le repère du marqueur, ou None.
    Vu de loin, un carré a deux poses presque aussi plausibles : en cas de doute, on suit la précédente."""
    coins, ids, _ = detecteur.detectMarkers(img)
    if ids is None or 7 not in ids: return None
    c = coins[list(ids.ravel()).index(7)].reshape(4, 2)
    _, rs, ts, err = cv2.solvePnPGeneric(COINS, c, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    choix = []
    for r, t, e in zip(rs, ts, err.ravel()):
        R, _ = cv2.Rodrigues(r)
        cam, axe = -R.T @ t.ravel(), R.T[:, 2]                                  # centre et axe optique
        p = np.array([cam[2], cam[0], np.arctan2(axe[0], axe[2])])
        if cam[2] > 0: choix.append((e, p))
    if not choix: return None
    choix.sort(key=lambda q: q[0])                                              # la meilleure superposition d'abord
    if avant is not None and len(choix) == 2 and choix[1][0] < 1.5 * choix[0][0]:
        return min(choix, key=lambda q: np.abs(q[1][:2] - avant[:2]).sum())[1]  # trop proches : la plus cohérente
    return choix[0][1]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("précision de la mesure (50 images)")
    for d in (0.3, 0.8, 1.5, 2.5):
        m = [pose(photo(d, 0.03, np.pi, rng)) for _ in range(50)]
        m = np.array([(np.nan,) * 3 if p is None else p for p in m]); m[:, 2] %= 2 * np.pi
        print(f"  à {d} m : distance {np.nanmean(m[:, 0]):.3f} +/- {np.nanstd(m[:, 0])*1000:.1f} mm, "
              f"cote +/- {np.nanstd(m[:, 1])*1000:.0f} mm, cap +/- {np.degrees(np.nanstd(m[:, 2])):.1f} deg, vus {np.isfinite(m[:, 0]).mean():.0%}")
    for y0 in (0.0, 0.2, 0.4, -0.5):
        x, y, th = 2.0, y0, np.pi + np.arctan2(y0, 2.0)
        dt, perdu, v, w = 0.1, 0, 0.0, 0.0
        est = np.median([p for p in (pose(photo(x, y, th, rng)) for _ in range(25)) if p is not None], axis=0)   # 2,5 s immobile
        for k in range(600):
            est = est + dt * np.array([v * np.cos(est[2]), v * np.sin(est[2]), w])   # prédire : l'odométrie
            m = pose(photo(x, y, th, rng), est)
            if m is None: perdu += 1
            else:                                                               # corriger : l'image
                g = np.clip(0.12 / m[0]**2, 0.03, 0.6)                          # de près, on la croit plus
                de = m - est; de[2] = np.arctan2(np.sin(de[2]), np.cos(de[2]))
                est = est + g * de
            d, cote, cap = est
            if d < 0.302: break
            vers = np.arctan2(cote, d)                                          # direction de la borne
            vise = vers + np.clip(2.5 * cote, -0.35, 0.35)                      # la garder dans l'image
            e_cap = np.arctan2(np.sin(cap - np.pi - vise), np.cos(cap - np.pi - vise))
            v, w = np.clip(0.4 * (d - 0.30), 0.02, 0.20), np.clip(-2.0 * e_cap, -0.8, 0.8)
            x += v * np.cos(th) * dt; y += v * np.sin(th) * dt; th += w * dt
        print(f"départ décalé de {y0:+.1f} m : arrivée en {k*dt:.0f} s à {x*100:.1f} cm, côté {y*1000:+.0f} mm, "
              f"cap {np.degrees(np.arctan2(np.sin(th-np.pi), np.cos(th-np.pi))):+.1f} deg, images perdues {perdu}")
    cv2.imwrite("img_accostage.jpg", photo(0.8, 0.35, np.pi + 0.35, rng))
