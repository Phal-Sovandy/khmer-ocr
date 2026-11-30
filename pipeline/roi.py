import cv2
import numpy as np


def crop_rectified(img, quad, rotate_vertical=False, ratio=1.5):
    """Perspective-rectify a quad (TL,TR,BR,BL) from an RGB image into an upright rectangle."""
    q = np.asarray(quad, np.float32)
    w = int(round(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2]))))
    h = int(round(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))))
    w, h = max(w, 1), max(h, 1)
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if rotate_vertical and h / w >= ratio:      # off by default: Khmer lines are horizontal
        out = np.ascontiguousarray(np.rot90(out))
    return out
