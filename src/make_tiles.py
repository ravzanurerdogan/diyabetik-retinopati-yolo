"""Goruntuleri orijinal cozunurlukte 1024x1024 parcalara boler (128 px ortusme).
Kutular parcaya gore kirpilir; kutunun yarisindan azi parcadaysa atlanir.
Lezyonsuz parcalarin %15'i tutulur. Sadece train ve val icin uretilir; test tam goruntude degerlendirilir.
Kullanim: python src/make_tiles.py --src ddr_yolo --dst ddr_yolo_tiles
"""
import argparse, glob, os, random
import cv2
T, OVERLAP, KEEP_NEG, SEED = 1024, 128, 0.15, 0
S = T - OVERLAP

def starts(L):
    xs = list(range(0, max(L - T, 0) + 1, S))
    if xs[-1] + T < L: xs.append(max(L - T, 0))
    return xs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ddr_yolo"); ap.add_argument("--dst", default="ddr_yolo_tiles")
    a = ap.parse_args(); random.seed(SEED)
    for split in ["train", "val"]:
        os.makedirs(f"{a.dst}/images/{split}", exist_ok=True); os.makedirs(f"{a.dst}/labels/{split}", exist_ok=True)
        n_t = n_pos = 0
        for p in sorted(glob.glob(f"{a.src}/images/{split}/*.jpg")):
            stem = os.path.splitext(os.path.basename(p))[0]
            img = cv2.imread(p); H, W = img.shape[:2]; boxes = []
            for l in open(f"{a.src}/labels/{split}/{stem}.txt").read().split("\n"):
                if not l.strip(): continue
                c, cx, cy, w, h = l.split(); cx, cy, w, h = [float(v) for v in (cx, cy, w, h)]
                boxes.append((int(c), (cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H))
            for y0 in starts(H):
                for x0 in starts(W):
                    x1t, y1t = min(x0 + T, W), min(y0 + T, H); tw, th = x1t - x0, y1t - y0; lines = []
                    for c, bx1, by1, bx2, by2 in boxes:
                        ix1, iy1, ix2, iy2 = max(bx1, x0), max(by1, y0), min(bx2, x1t), min(by2, y1t)
                        if ix2 <= ix1 or iy2 <= iy1: continue
                        if (ix2-ix1)*(iy2-iy1) < 0.5*(bx2-bx1)*(by2-by1): continue
                        lines.append(f"{c} {((ix1+ix2)/2-x0)/tw:.6f} {((iy1+iy2)/2-y0)/th:.6f} {(ix2-ix1)/tw:.6f} {(iy2-iy1)/th:.6f}")
                    if not lines and random.random() > KEEP_NEG: continue
                    name = f"{stem}_x{x0}_y{y0}"
                    cv2.imwrite(f"{a.dst}/images/{split}/{name}.jpg", img[y0:y1t, x0:x1t], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f"{a.dst}/labels/{split}/{name}.txt", "w").write("\n".join(lines))
                    n_t += 1; n_pos += bool(lines)
        print(split, "parca:", n_t, "| lezyonlu:", n_pos)
    open(f"{a.dst}/data.yaml", "w").write(
        f"path: {os.path.abspath(a.dst)}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: ma\n  1: he\n  2: ex\n  3: se\n")
