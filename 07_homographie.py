"""Leçon Perspective : mesurer sur une table filmée de travers."""
import cv2
import numpy as np

# Une feuille A4 (297 x 210 mm) avec deux pièces, dessinée à 2 pixels par mm
f = np.full((420, 594, 3), 245, np.uint8)
cv2.rectangle(f, (60, 60), (60 + 160, 60 + 80), (180, 90, 30), -1)           # 80 x 40 mm
cv2.circle(f, (440, 290), 50, (40, 60, 200), -1)                             # diamètre 50 mm
src = np.float32([[0, 0], [594, 0], [594, 420], [0, 420]])
vus = np.float32([[180, 90], [500, 120], [610, 400], [40, 340]])             # coins vus par la caméra
photo = cv2.warpPerspective(f, cv2.getPerspectiveTransform(src, vus), (640, 480), borderValue=(70, 80, 85))

H = cv2.getPerspectiveTransform(vus, src)                                    # de la photo vers les millimètres
droit = cv2.warpPerspective(photo, H, (594, 420))
def tailles(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 110, 60), (179, 255, 255))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [np.round(np.array(sorted(cv2.minAreaRect(c)[1])) + 1, 0) for c in cs if cv2.contourArea(c) > 500]
print("sur la photo, en pixels  :", [t.tolist() for t in tailles(photo)])
print("après redressement, en mm:", [(t / 2).tolist() for t in tailles(droit)], " (vrai : 40 x 80 et 50 x 50)")

p = np.array([340.0, 250, 1]); q = H @ p
print(f"le pixel (340, 250) est à ({q[0]/q[2]/2:.0f}, {q[1]/q[2]/2:.0f}) mm du coin de la feuille")
cv2.imwrite("img_homographie.jpg", np.hstack([photo, cv2.copyMakeBorder(droit, 30, 30, 20, 20, cv2.BORDER_CONSTANT)]))
