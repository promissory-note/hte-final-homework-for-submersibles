#!/usr/bin/env python3
"""Underwater murky-frame contrast enhancement used for training and inference.

Method: CLAHE on the L channel in CIELAB with clipLimit=2.0, tile 8x8.
- Boosts local contrast of faint gate pipes/digit edges in green/overcast water.
- Keeps colour cast (no gray-world magenta shift) and avoids heavy tile artifacts
  compared with stronger CLAHE/unsharp variants tested on gate val_04/test_04.
Used by dataset preparation, evaluation and inference scripts.
"""
import cv2

_CLAHE = None


def enhance_underwater(frame_bgr):
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        img = cv2.imread(sys.argv[1])
        cv2.imwrite(sys.argv[2], enhance_underwater(img))
        print("saved", sys.argv[2])
