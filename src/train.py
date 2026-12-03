"""Tum yapilandirmalar icin ortak egitim betigi (ayni model ve hiperparametreler).
Baseline : python src/train.py --data ddr_yolo/data.yaml --name baseline_v8s --epochs 100
CLAHE    : python src/train.py --data ddr_yolo_clahe/data.yaml --name green_clahe_v8s --epochs 100
Parcalama: python src/train.py --data ddr_yolo_tiles/data.yaml --name tiling_v8s --epochs 30 --no_eval
Kesilirse ayni komut last.pt'den devam eder.
"""
import argparse, json, os
from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--project", default="runs")
    ap.add_argument("--model", default="yolov8s.pt"); ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_eval", action="store_true")
    a = ap.parse_args()
    run = f"{a.project}/{a.name}"; last, best = f"{run}/weights/last.pt", f"{run}/weights/best.pt"
    csv = f"{run}/results.csv"
    done = os.path.exists(csv) and os.path.exists(best) and sum(1 for _ in open(csv)) - 1 >= a.epochs
    if done: print("Egitim zaten bitmis")
    elif os.path.exists(last): YOLO(last).train(resume=True)
    else:
        YOLO(a.model).train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=8, seed=a.seed, deterministic=True,
                            optimizer="AdamW", lr0=0.001, patience=a.epochs, workers=2, device=0, plots=False,
                            project=a.project, name=a.name, exist_ok=True)
    if not a.no_eval:
        m_best, res = YOLO(best), {}
        for split in ["val", "test"]:
            m = m_best.val(data=a.data, split=split, imgsz=a.imgsz, batch=8, plots=False, device=0, verbose=False)
            b = m.box
            res[split] = {"mAP50": float(b.map50), "mAP50-95": float(b.map), "precision": float(b.mp), "recall": float(b.mr),
                          "per_class": {m.names[c]: {"AP50": float(b.ap50[i]), "recall": float(b.r[i]),
                                                      "miss_rate": 1 - float(b.r[i])} for i, c in enumerate(b.ap_class_index)}}
        json.dump(res, open(f"{a.project}/{a.name}_sonuc.json", "w"), indent=1, ensure_ascii=False)
        print(json.dumps(res, indent=1))
