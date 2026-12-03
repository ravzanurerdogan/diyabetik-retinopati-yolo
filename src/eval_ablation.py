"""Uc yapilandirmayi AYNI degerlendiriciyle, tam test goruntuleri uzerinde karsilastirir.
A: baseline (tam goruntu) | B: baseline + parcali cikarim | C: parcalarla egitilmis model + parcali cikarim
AP50 (101 nokta), sabit guven esigi 0.25'te recall / kacirilan lezyon orani. Parcalar NMS (IoU 0.5) ile birlestirilir.
Kullanim: python src/eval_ablation.py --data ddr_yolo --base runs/baseline_v8s/weights/best.pt --tile runs/tiling_v8s/weights/best.pt
"""
import argparse, glob, json, os
import cv2, numpy as np
from ultralytics import YOLO

T, OVERLAP = 1024, 128; S = T - OVERLAP
CONF_EVAL, NMS_IOU = 0.25, 0.5
NAMES = ["ma", "he", "ex", "se"]
trapz = getattr(np, "trapezoid", None) or np.trapz

def starts(L):
    xs = list(range(0, max(L - T, 0) + 1, S))
    if xs[-1] + T < L: xs.append(max(L - T, 0))
    return xs

def iou_1n(a, b):
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]) - inter + 1e-9)

def nms(b, iou_thr):
    keep = []
    for c in np.unique(b[:, 5]):
        ids = np.where(b[:, 5] == c)[0]; order = ids[np.argsort(-b[ids, 4])]
        while len(order):
            i = order[0]; keep.append(i)
            if len(order) == 1: break
            rest = order[1:]; order = rest[iou_1n(b[i, :4], b[rest, :4]) < iou_thr]
    return b[keep]

def predict(model, imgs, tiled):
    out = {}
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]; im = cv2.imread(p); H, W = im.shape[:2]; boxes = []
        crops = [(0, 0, im)] if not tiled else [(x0, y0, im[y0:min(y0+T, H), x0:min(x0+T, W)])
                                               for y0 in starts(H) for x0 in starts(W)]
        for x0, y0, t in crops:
            r = model.predict(t, imgsz=1024, conf=0.001, iou=0.6, max_det=1000, verbose=False, device=0)[0]
            b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; boxes.append(b)
        b = np.concatenate(boxes) if boxes else np.zeros((0, 6))
        out[stem] = nms(b, NMS_IOU) if (tiled and len(b)) else b
    return out

def evaluate(preds, gts):
    res = {}
    for c, name in enumerate(NAMES):
        entries, n_gt = [], 0
        for s in preds:
            g = gts[s][gts[s][:, 0] == c][:, 1:]; n_gt += len(g)
            for row in preds[s][preds[s][:, 5] == c]: entries.append((row[4], s, row[:4]))
        entries.sort(key=lambda e: -e[0])
        used = {s: np.zeros(int((gts[s][:, 0] == c).sum()), bool) for s in preds}; tp = np.zeros(len(entries))
        for i, (cf, s, bx) in enumerate(entries):
            g = gts[s][gts[s][:, 0] == c][:, 1:]
            if len(g) == 0: continue
            io = iou_1n(bx, g); io[used[s]] = 0; j = io.argmax()
            if io[j] >= 0.5: tp[i] = 1; used[s][j] = True
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec = ctp / max(n_gt, 1); prec = ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101); ap = trapz(np.interp(x, mrec, mpre), x)
        k = (np.array([e[0] for e in entries]) >= CONF_EVAL).sum()
        r_at = float(ctp[k-1] / max(n_gt, 1)) if k > 0 else 0.0; p_at = float(ctp[k-1] / k) if k > 0 else 0.0
        res[name] = {"AP50": float(ap), "recall@0.25": r_at, "miss_rate@0.25": 1 - r_at, "precision@0.25": p_at, "n_gt": n_gt}
    res["mAP50"] = float(np.mean([res[n]["AP50"] for n in NAMES]))
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ddr_yolo"); ap.add_argument("--base", required=True)
    ap.add_argument("--tile", required=True); ap.add_argument("--out", default="results/ablasyon_test.json")
    a = ap.parse_args()
    imgs = sorted(glob.glob(f"{a.data}/images/test/*.jpg")); gts = {}
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]; H, W = cv2.imread(p).shape[:2]; rows = []
        for l in open(f"{a.data}/labels/test/{stem}.txt").read().split("\n"):
            if not l.strip(): continue
            c, cx, cy, w, h = l.split(); cx, cy, w, h = [float(v) for v in (cx, cy, w, h)]
            rows.append([int(c), (cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H])
        gts[stem] = np.array(rows).reshape(-1, 5)
    base, tile = YOLO(a.base), YOLO(a.tile)
    configs = {"A_baseline_tam": (base, False), "B_baseline_parcali_cikarim": (base, True), "C_parca_egitim_parcali": (tile, True)}
    final = {k: evaluate(predict(m, imgs, t), gts) for k, (m, t) in configs.items()}
    for k in final: print(k, "mAP50 =", round(final[k]["mAP50"], 4))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(final, open(a.out, "w"), indent=1)
