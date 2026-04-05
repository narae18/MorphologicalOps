import cv2
import numpy as np
import os
img = cv2.imread("images.png", 0)
os.makedirs("results/morphology", exist_ok=True)

# 이진화
_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((5,5), np.uint8)
# Dilation
dilation = cv2.dilate(binary, kernel, iterations=1)

# Erosion
erosion = cv2.erode(binary, kernel, iterations=1)

# Opening (Erosion → Dilation)
opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

# Closing (Dilation → Erosion)
closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

# 저장
cv2.imwrite("results/morphology/dilation.png", dilation)
cv2.imwrite("results/morphology/erosion.png", erosion)
cv2.imwrite("results/morphology/opening.png", opening)
cv2.imwrite("results/morphology/closing.png", closing)

print("Morphological operations complete, CHECK results/morphology/  ")
