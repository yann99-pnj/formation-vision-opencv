"""Leçon Points d'intérêt : retrouver un objet tourné, réduit et partiellement caché."""
import cv2
import numpy as np

rng = np.random.default_rng(0)
objet = cv2.GaussianBlur(rng.integers(0, 256, (24, 32), np.uint8), (3, 3), 0)
objet = cv2.resize(objet, (320, 240), interpolation=cv2.INTER_CUBIC)
cv2.putText(objet, "ROBOT", (40, 140), cv2.FONT_HERSHEY_DUPLEX, 2.2, 255, 6)

V = cv2.getRotationMatrix2D((160, 120), 35, 0.7); V[:, 2] += (150, 110)
scene = cv2.resize(rng.integers(60, 200, (30, 40), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
m = cv2.warpAffine(np.full_like(objet, 255), V, (640, 480))
scene = np.where(m > 0, cv2.warpAffine(objet, V, (640, 480)), scene)
scene[180:260, 330:400] = 120                                            # un obstacle devant
scene = np.clip(scene + rng.normal(0, 6, scene.shape), 0, 255).astype(np.uint8)

orb = cv2.ORB_create(1500)
k1, d1 = orb.detectAndCompute(objet, None); k2, d2 = orb.detectAndCompute(scene, None)
paires = [p[0] for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2) if p[0].distance < 0.75 * p[1].distance]
a = np.float32([k1[p.queryIdx].pt for p in paires]); b = np.float32([k2[p.trainIdx].pt for p in paires])
A, ok = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)   # rotation, échelle, déplacement
angle, ech = np.degrees(np.arctan2(-A[1, 0], A[0, 0])), np.hypot(A[0, 0], A[1, 0])
print(f"{len(k1)} points sur l'objet, {len(k2)} dans la scène, {len(paires)} paires, {ok.sum()} validées par RANSAC")
print(f"rotation trouvée {angle:.1f} deg (vraie 35), échelle {ech:.2f} (vraie 0,70)")
c = cv2.transform(np.float32([[[0, 0], [320, 0], [320, 240], [0, 240]]]), A)
vue = cv2.polylines(cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR), [c.astype(int)], True, (0, 0, 255), 4)
cv2.imwrite("img_points.jpg", np.hstack([cv2.copyMakeBorder(cv2.cvtColor(objet, cv2.COLOR_GRAY2BGR), 120, 120, 20, 20, cv2.BORDER_CONSTANT), vue]))
