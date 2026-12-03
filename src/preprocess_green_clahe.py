"""Yesil kanal + retina (gorus alani) maskesi + CLAHE on isleme. Etiketler degismez (geometri ayni).
Cikti 3 kanala kopyalanir (YOLO 3 kanal bekler). Not: bu kopyalama renk bilgisini siler.
Kullanim: python src/preprocess_green_clahe.py --src ddr_yolo --dst ddr_yolo_clahe
"""
import argparse, glob, os, shutil
import cv2, numpy as np

def preprocess(bgr, clip=2.0, tile=8, use_mask=True):
    g = bgr[:, :, 1]
    e = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)
    if use_mask:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = cv2.erode((gray > 15).astype(np.uint8), np.ones((15, 15), np.uint8))
        e = e * mask
    return cv2.merge([e, e, e])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ddr_yolo"); ap.add_argument("--dst", default="ddr_yolo_clahe")
    ap.add_argument("--clip", type=float, default=2.0); ap.add_argument("--tile", type=int, default=8)
    a = ap.parse_args()
    for s in ["train", "val", "test"]:
        os.makedirs(f"{a.dst}/images/{s}", exist_ok=True)
        shutil.copytree(f"{a.src}/labels/{s}", f"{a.dst}/labels/{s}", dirs_exist_ok=True)
        for p in glob.glob(f"{a.src}/images/{s}/*.jpg"):
            cv2.imwrite(f"{a.dst}/images/{s}/{os.path.basename(p)}", preprocess(cv2.imread(p), a.clip, a.tile),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
    open(f"{a.dst}/data.yaml", "w").write(
        f"path: {os.path.abspath(a.dst)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: ma\n  1: he\n  2: ex\n  3: se\n")
