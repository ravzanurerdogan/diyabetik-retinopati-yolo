"""DDR lezyon tespiti verisini (10 parcali zip) YOLO bicimine cevirir.
Parcalari birlestirmeden okur. Resmi bolme kullanilir: 383 egitim / 149 dogrulama / 225 test.
Siniflar: 0=ma (mikroanevrizma), 1=he (kanama), 2=ex (sert eksuda), 3=se (yumusak eksuda)
Kullanim: python src/prepare_data.py --parts_dir <klasor> --out ddr_yolo
"""
import argparse, io, os, re, glob, zipfile
import xml.etree.ElementTree as ET
from PIL import Image

CLASSES = ["ma", "he", "ex", "se"]

class SplitFile(io.RawIOBase):
    """Bolunmus zip parcalarini tek dosya gibi okur (diskte birlestirme yok)."""
    def __init__(self, paths):
        self.f = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.total, self.pos = sum(self.sizes), 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.total + off)
        return self.pos
    def readinto(self, b):
        n, out = len(b), 0
        while out < n and self.pos < self.total:
            i = max(j for j in range(len(self.f)) if self.starts[j] <= self.pos)
            off = self.pos - self.starts[i]
            self.f[i].seek(off)
            chunk = self.f[i].read(min(n - out, self.sizes[i] - off))
            if not chunk: break
            b[out:out + len(chunk)] = chunk; out += len(chunk); self.pos += len(chunk)
        return out

def main(parts_dir, out):
    cand = glob.glob(os.path.join(parts_dir, "**", "*DDR-dataset.zip.0*"), recursive=True)
    parts = sorted(cand, key=lambda p: int(re.search(r"DDR-dataset\.zip\.(\d+)", p).group(1)))
    assert len(parts) == 10, f"10 parca bekleniyordu, {len(parts)} bulundu"
    zin = zipfile.ZipFile(SplitFile(parts)); names = zin.namelist()
    jpgs = {os.path.splitext(os.path.basename(n))[0]: n for n in names
            if n.startswith("DDR-dataset/lesion_segmentation/") and n.lower().endswith(".jpg")}
    cnt = {"train": 0, "val": 0, "test": 0}
    for src, split in [("train", "train"), ("valid", "val"), ("test", "test")]:
        os.makedirs(f"{out}/images/{split}", exist_ok=True); os.makedirs(f"{out}/labels/{split}", exist_ok=True)
        xmls = sorted(n for n in names if n.startswith(f"DDR-dataset/lesion_detection/{src}/") and n.endswith(".xml"))
        for xn in xmls:
            stem = os.path.splitext(os.path.basename(xn))[0]
            if stem not in jpgs: continue
            data = zin.read(jpgs[stem]); W, H = Image.open(io.BytesIO(data)).size
            lines = []
            for o in ET.fromstring(zin.read(xn)).findall("object"):
                c = o.find("name").text.strip().lower()
                if c not in CLASSES: continue
                b = o.find("bndbox")
                x1, y1 = max(0, float(b.find("xmin").text)), max(0, float(b.find("ymin").text))
                x2, y2 = min(W, float(b.find("xmax").text)), min(H, float(b.find("ymax").text))
                if x2 <= x1 or y2 <= y1: continue
                lines.append(f"{CLASSES.index(c)} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            open(f"{out}/images/{split}/{stem}.jpg", "wb").write(data)
            open(f"{out}/labels/{split}/{stem}.txt", "w").write("\n".join(lines))
            cnt[split] += 1
    print("Bolmeler:", cnt)
    assert cnt == {"train": 383, "val": 149, "test": 225}
    open(f"{out}/data.yaml", "w").write(
        f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: ma\n  1: he\n  2: ex\n  3: se\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_dir", required=True); ap.add_argument("--out", default="ddr_yolo")
    a = ap.parse_args(); main(a.parts_dir, a.out)
