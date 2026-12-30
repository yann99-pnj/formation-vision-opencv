"""Leçon Couleurs : trouver le rouge quand la lumière change."""
import cv2
import numpy as np
from scene import balles, iou

img, vrai = balles()
bgr = cv2.inRange(img, (0, 0, 120), (90, 90, 255))                    # rouge « à l'œil » en BGR
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)                            # H de 0 à 179 dans OpenCV
rouge = cv2.inRange(hsv, (0, 120, 25), (6, 255, 255)) | cv2.inRange(hsv, (172, 120, 25), (179, 255, 255))
print(f"seuils en BGR : recouvrement {iou(bgr, vrai):.2f}")
print(f"seuils en HSV : recouvrement {iou(rouge, vrai):.2f}")
for x, y in ((60, 80), (430, 90)):
    print(f"balle rouge en x={x} : BGR {img[y-5:y+5, x-5:x+5].mean((0, 1)).round().astype(int)}  "
          f"HSV {np.median(hsv[y-5:y+5, x-5:x+5].reshape(-1, 3), 0).astype(int)}")
cv2.imwrite("img_couleurs.jpg", np.hstack([img, cv2.merge([bgr] * 3), cv2.merge([rouge] * 3)]))
