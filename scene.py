"""Images de synthèse utilisées par les leçons : on connaît ainsi la bonne réponse."""
import cv2
import numpy as np

def balles(lumiere=True, graine=0):
    """Des balles colorées, éclairées de gauche à droite. Renvoie l'image et le masque des rouges."""
    rng = np.random.default_rng(graine)
    img = np.full((300, 480, 3), (150, 160, 165), np.uint8)
    masque = np.zeros((300, 480), np.uint8)
    coul = {"rouge": (45, 40, 200), "vert": (60, 160, 50), "bleu": (190, 90, 40), "orange": (30, 130, 235)}
    for k, (x, y) in enumerate([(60, 80), (160, 200), (250, 80), (340, 210), (430, 90), (60, 230), (430, 240), (250, 200)]):
        nom = list(coul)[k % 4]
        cv2.circle(img, (x, y), 34, coul[nom], -1)
        if nom == "rouge": cv2.circle(masque, (x, y), 34, 255, -1)
    f = img.astype(float)
    if lumiere: f *= np.linspace(1.15, 0.30, 480)[None, :, None]
    f += rng.normal(0, 5, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), masque

def texte(graine=0):
    """Une page mal éclairée. Renvoie l'image et le vrai masque de l'encre."""
    m = np.zeros((220, 480), np.uint8)
    for i, t in enumerate(["ROBOT 2027", "capteur + calcul", "= decision"]):
        cv2.putText(m, t, (25, 65 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3)
    fond = np.linspace(230, 70, 480)[None, :] * np.ones((220, 1))
    img = np.where(m > 127, fond * 0.45, fond) + np.random.default_rng(graine).normal(0, 4, m.shape)
    return np.clip(img, 0, 255).astype(np.uint8), m

def iou(a, b):
    """Recouvrement de deux masques : 1 = parfait."""
    a, b = a > 0, b > 0
    return (a & b).sum() / max((a | b).sum(), 1)
