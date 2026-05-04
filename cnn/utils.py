# cnn/utils.py
import cv2
import numpy as np

def extract_morph_features(mask):
    mask = mask.astype(np.uint8)

    area = np.sum(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return np.zeros(6)

    cnt = contours[0]
    perimeter = cv2.arcLength(cnt, True)

    circularity = 0 if perimeter == 0 else 4 * np.pi * area / (perimeter ** 2)

    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = w / (h + 1e-6)

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull) + 1e-6
    solidity = area / hull_area

    equiv_diameter = np.sqrt(4 * area / np.pi)

    return np.array([area, perimeter, circularity, aspect_ratio, solidity, equiv_diameter], dtype=np.float32)