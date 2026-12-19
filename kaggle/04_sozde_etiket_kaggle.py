# ===== KAGGLE: SÖZDE ETİKETLEME (pseudo-label) — 1. adım, EĞİTİMSİZ — tek hücre =====
# Amaç: DDR'nin etiketsiz "DR_grading" görüntülerinden, DR tanısı konmuş (derece 1–4) olanlarda
#   topluluğumuzla lezyon tahmini yapıp YALNIZCA güvenilir tahminleri etiket olarak kaydetmek.
#   2. adımda bu "sözde etiketler" gerçek etiketlere eklenip yeni model eğitilecek (eğitim hücresinde R12).
# Güvenilirlik eşiği: her sınıf için DOĞRULAMADA kesinliği (precision) en az HEDEF_KESINLIK olan en düşük güven.
# SIZINTI KORUMASI: lezyon kümesindeki 757 görüntünün (eğitim/doğrulama/test) aynısı ya da kopyası olan
#   etiketsiz görüntüler dosya adı + küçük görüntü özeti (aHash) ile bulunup ÇIKARILIR.
# Test kümesi bu hücrede hiç kullanılmaz.
# Hazırlık (Add Input): veri + c30-pt + R4, R5, R7, R10, R11 not defteri çıktıları. GPU, Internet = On.
# Uzun sürer (~1–1,5 sa): "Save Version → Save & Run All (Commit)" ile çalıştır; çıktı küçük (etiket dosyaları).
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, time, random
import cv2, numpy as np
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
T, OVERLAP = 1024, 128; S = T - OVERLAP
NAMES = ['ma', 'he', 'ex', 'se']
trapz = getattr(np, 'trapezoid', None) or np.trapz

def bul(*desenler):
    for d in desenler:
        h = sorted(glob.glob(f'/kaggle/input/**/{d}', recursive=True))
        if h: return h[0]
    return None

N_SOZDE = 1000                  # kullanılacak etiketsiz görüntü sayısı (eğitim süresini belirler)
HEDEF_KESINLIK = 0.5            # sözde etiketin doğrulamadaki en düşük kesinliği
DORT = ['C30', 'R4', 'R5', 'R7']                # he/ex/se kaynağı (hız için 7 yerine 4 dört-sınıflı model)
MA_K = ['R10', 'R11', 'R7']                     # ma kaynağı (son yapılandırmayla aynı)
UYELER = list(dict.fromkeys(DORT + MA_K))
ONI = {m: 'yok' for m in UYELER}
yollar = {'C30': bul('C30.pt', 'tiling_v8s/weights/best.pt'), **{m: bul(f'tiling_{m}/weights/best.pt') for m in UYELER if m != 'C30'}}
for m, y in yollar.items(): print(f'{m}: {y or "BULUNAMADI"}')
assert all(yollar.values()), 'Bir model eksik: Add Input ile ekle.'
OUT = '/kaggle/working/sozde'; os.makedirs(f'{OUT}/labels', exist_ok=True)

# ---- 1) Veri: DDR klasöründen YOLO biçimine (src/prepare_data.py ile aynı dönüşüm) ----
# Görüntüler lesion_segmentation'dan, kutular lesion_detection/{train,valid,test}/*.xml'den alınır.
SINIFLAR = ['ma', 'he', 'ex', 'se']
if not os.path.exists(f'{SRC}/ok'):
    det = [d for d in glob.glob('/kaggle/input/**/lesion_detection', recursive=True) if os.path.isdir(d)]
    seg = [d for d in glob.glob('/kaggle/input/**/lesion_segmentation', recursive=True) if os.path.isdir(d)]
    assert det and seg, 'lesion_detection / lesion_segmentation bulunamadı: veri kümesini Add Input ile ekledin mi?'
    jpgs = {os.path.basename(p)[:-4]: p for p in glob.glob(f'{seg[0]}/**/*.jpg', recursive=True)}
    cnt = {}
    for kaynak, split in [('train', 'train'), ('valid', 'val'), ('test', 'test')]:
        os.makedirs(f'{SRC}/images/{split}', exist_ok=True); os.makedirs(f'{SRC}/labels/{split}', exist_ok=True)
        cnt[split] = 0
        for xn in sorted(glob.glob(f'{det[0]}/{kaynak}/**/*.xml', recursive=True)):
            stem = os.path.basename(xn)[:-4]
            if stem not in jpgs: continue
            H, W = cv2.imread(jpgs[stem]).shape[:2]; lines = []
            for o in ET.parse(xn).getroot().findall('object'):
                c = o.find('name').text.strip().lower()
                if c not in SINIFLAR: continue
                b = o.find('bndbox')
                x1, y1 = max(0, float(b.find('xmin').text)), max(0, float(b.find('ymin').text))
                x2, y2 = min(W, float(b.find('xmax').text)), min(H, float(b.find('ymax').text))
                if x2 <= x1 or y2 <= y1: continue
                lines.append(f'{SINIFLAR.index(c)} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}')
            shutil.copy(jpgs[stem], f'{SRC}/images/{split}/{stem}.jpg')
            open(f'{SRC}/labels/{split}/{stem}.txt', 'w').write('\n'.join(lines))
            cnt[split] += 1
    print('Bölmeler:', cnt)
    assert cnt == {'train': 383, 'val': 149, 'test': 225}, 'Bölme sayıları Colab verisiyle aynı değil: DURDUR ve bana yaz'
    open(f'{SRC}/ok', 'w').write('ok')

# ---- Ortak fonksiyonlar (parcali_egitim.py ile aynı) ----
def onisle(bgr, yontem):
    if yontem == 'yok': return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def starts(L):
    xs = list(range(0, max(L - T, 0) + 1, S))
    if xs[-1] + T < L: xs.append(max(L - T, 0))
    return xs

def kutular(p, H, W):
    rows = []
    for l in open(p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt').read().split('\n'):
        if not l.strip(): continue
        c, cx, cy, w, h = l.split(); cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append([int(c), (cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H])
    return np.array(rows).reshape(-1, 5)

def iou_1n(a, b):
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2-ix1, 0, None) * np.clip(iy2-iy1, 0, None)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]) - inter + 1e-9)

def nms(b, thr=0.5):
    keep = []
    for c in np.unique(b[:, 5]):
        ids = np.where(b[:, 5] == c)[0]; order = ids[np.argsort(-b[ids, 4])]
        while len(order):
            i = order[0]; keep.append(i); rest = order[1:]
            order = rest[iou_1n(b[i, :4], b[rest, :4]) < thr] if len(rest) else rest
    return b[keep]

def degerlendir(preds, gts, conf_eval=0.25, esikler=None):
    res = {}
    for c, ad in enumerate(NAMES):
        ent, n_gt = [], 0
        for s in preds:
            n_gt += int((gts[s][:, 0] == c).sum())
            for row in preds[s][preds[s][:, 5] == c]: ent.append((row[4], s, row[:4]))
        ent.sort(key=lambda e: -e[0])
        if not ent or n_gt == 0:
            res[ad] = {'AP50': 0.0, 'kacirilan@0.25': 1.0, 'n_gt': n_gt, 'f1_esik': 1.0,
                       'esik': None, 'recall@esik': 0.0, 'precision@esik': 0.0, 'kacirilan@esik': 1.0}; continue
        used = {s: np.zeros(int((gts[s][:, 0] == c).sum()), bool) for s in preds}; tp = np.zeros(len(ent))
        for i, (cf, s, bx) in enumerate(ent):
            g = gts[s][gts[s][:, 0] == c][:, 1:]
            if len(g) == 0: continue
            io = iou_1n(bx, g); io[used[s]] = 0; j = io.argmax()
            if io[j] >= 0.5: tp[i] = 1; used[s][j] = True
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec = ctp / max(n_gt, 1); prec = ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.r_[0, rec, 1]; mpre = np.flip(np.maximum.accumulate(np.flip(np.r_[1, prec, 0])))
        x = np.linspace(0, 1, 101); ap = trapz(np.interp(x, mrec, mpre), x)
        confs = np.array([e[0] for e in ent])
        k = int((confs >= conf_eval).sum())
        r_at = float(ctp[k-1] / max(n_gt, 1)) if k else 0.0
        res[ad] = {'AP50': round(float(ap), 4), 'kacirilan@0.25': round(1 - r_at, 3), 'n_gt': n_gt}
        # F1'i en yüksek yapan güven eşiği (yalnızca doğrulamada SEÇİLİR, testte esikler ile UYGULANIR)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); i = int(f1.argmax())
        res[ad]['f1_esik'] = round(float(confs[i]), 4)
        if esikler is not None:
            k = int((confs >= esikler[ad]).sum())
            r = float(ctp[k-1] / max(n_gt, 1)) if k else 0.0; pr = float(ctp[k-1] / k) if k else 0.0
            res[ad].update({'esik': esikler[ad], 'recall@esik': round(r, 3), 'precision@esik': round(pr, 3),
                            'kacirilan@esik': round(1 - r, 3)})
    res['mAP50'] = round(float(np.mean([res[n]['AP50'] for n in NAMES])), 4)
    return res


# ---- Tahmin: parçalı (topluluk üyeleri) ya da tam görüntü (baseline) ----
def tahmin_ham(agirlik, imgs, oni, parcali=True):
    model = YOLO(agirlik); out = {}
    for p in imgs:
        im = onisle(cv2.imread(p), oni); H, W = im.shape[:2]; bs = []
        kirp = [(x0, y0) for y0 in starts(H) for x0 in starts(W)] if parcali else [(0, 0)]
        for x0, y0 in kirp:
            t = im[y0:min(y0+T, H), x0:min(x0+T, W)] if parcali else im
            r = model.predict(t, imgsz=1024, conf=0.001, iou=0.6, max_det=1000, verbose=False, device=0)[0]
            b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; bs.append(b)
        out[p] = np.concatenate(bs) if bs else np.zeros((0, 6))
    return out

def wbf(ham, ms, imgs, boyut, iou=0.55, esik=0.01):
    out = {}
    for p in imgs:
        H, W = boyut[p]; n = np.array([W, H, W, H], np.float32); bl, sl, ll = [], [], []
        for m in ms:
            b = nms(ham[m][p]); b = b[b[:, 4] >= esik]
            bl.append(np.clip(b[:, :4] / n, 0, 1)); sl.append(b[:, 4]); ll.append(b[:, 5])
        bb, ss, cc = weighted_boxes_fusion(bl, sl, ll, iou_thr=iou, skip_box_thr=esik, conf_type='avg')
        out[p] = np.c_[bb * n, ss, cc] if len(bb) else np.zeros((0, 6))
    return out

def yonlendir(ham, imgs, boyut):                     # ma ← MA_K WBF, he/ex/se ← DORT WBF
    a = wbf(ham, MA_K, imgs, boyut); d = wbf(ham, DORT, imgs, boyut)
    return {p: np.concatenate([a[p][a[p][:, 5] == 0], d[p][d[p][:, 5] != 0]]) for p in imgs}

def hazirla(split):
    imgs = sorted(glob.glob(f'{SRC}/images/{split}/*.jpg'))
    boyut = {p: cv2.imread(p).shape[:2] for p in imgs}
    return imgs, boyut, {p: kutular(p, *boyut[p]) for p in imgs}


# ---- Doğrulamada sınıf başına "kesinlik ≥ hedef" eşiği ----
def kesinlik_esigi(preds, gts, c, hedef):
    ent = sorted([(r[4], s, r[:4]) for s in preds for r in preds[s][preds[s][:, 5] == c]], key=lambda e: -e[0])
    used = {s: np.zeros(int((gts[s][:, 0] == c).sum()), bool) for s in preds}; tp = np.zeros(len(ent))
    for i, (cf, s, bx) in enumerate(ent):
        g = gts[s][gts[s][:, 0] == c][:, 1:]
        if len(g) == 0: continue
        io = iou_1n(bx, g); io[used[s]] = 0; j = io.argmax()
        if io[j] >= 0.5: tp[i] = 1; used[s][j] = True
    ctp = np.cumsum(tp); prec = ctp / np.arange(1, len(ent) + 1); n_gt = sum(len(used[s]) for s in used)
    ok = np.where(prec >= hedef)[0]
    ok = ok[ok >= 9]                                           # en az 10 tahmin (tek tük kutuya güvenme)
    if len(ok) == 0: return None, 0.0, 0.0
    k = ok.max()                                               # hedefi sağlayan en uzun liste
    return float(ent[k][0]), float(prec[k]), float(ctp[k] / max(n_gt, 1))

v_imgs, v_boyut, v_gts = hazirla('val')
t0 = time.time(); v_ham = {m: tahmin_ham(yollar[m], v_imgs, ONI[m]) for m in UYELER}
v_pred = yonlendir(v_ham, v_imgs, v_boyut)
r = degerlendir(v_pred, v_gts)
print(f"Doğrulama (bu hafif toplulukla): mAP50 {r['mAP50']} | " + ' '.join(f"{n} {r[n]['AP50']}" for n in NAMES) + f" | {(time.time()-t0)/60:.1f} dk")
ESIK = {}
for c, n in enumerate(NAMES):
    e, p, rc = kesinlik_esigi(v_pred, v_gts, c, HEDEF_KESINLIK)
    ESIK[n] = e
    print(f"  {n}: eşik {e if e is None else round(e, 3)} → doğrulamada kesinlik {p:.2f}, yakalanan lezyon oranı {rc:.2f}"
          + ('' if e is not None else '  (hedef kesinliğe ulaşılamadı → bu sınıf için sözde etiket ÜRETİLMEZ)'))

# ---- Etiketsiz aday görüntüler: DR_grading, derece 1–4 ----
grad = [d for d in glob.glob('/kaggle/input/**/DR_grading', recursive=True) if os.path.isdir(d)]
assert grad, 'DR_grading klasörü bulunamadı (veri kümesi girdisi eklendi mi?)'
aday = []
for txt in glob.glob(f'{grad[0]}/*.txt'):
    bolum = os.path.splitext(os.path.basename(txt))[0]
    for l in open(txt).read().split('\n'):
        p = l.split()
        if len(p) == 2 and p[1] in {'1', '2', '3', '4'}:
            yol = glob.glob(f'{grad[0]}/{bolum}/**/{p[0]}', recursive=True)
            if yol: aday.append(yol[0])
print('Derece 1–4 etiketsiz aday:', len(aday))

# ---- Sızıntı koruması: lezyon kümesindeki 757 görüntünün kopyalarını çıkar ----
def ahash(p):
    g = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    g = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()
lez = sorted(glob.glob(f'{SRC}/images/*/*.jpg'))
lez_ad = {os.path.basename(p) for p in lez}
lez_h = np.array([ahash(p) for p in lez])
random.seed(0); random.shuffle(aday)
secilen, cikan = [], 0
for p in aday:
    if len(secilen) >= N_SOZDE: break
    if os.path.basename(p) in lez_ad: cikan += 1; continue
    if (np.abs(lez_h != ahash(p)).sum(axis=1) <= 10).any(): cikan += 1; continue   # 256 bitin ≤10'u farklı → kopya say
    secilen.append(p)
print(f'Seçilen: {len(secilen)} | kopya/aynı ad diye çıkarılan: {cikan}')

# ---- Sözde etiketleme ----
t0 = time.time()
s_ham = {m: tahmin_ham(yollar[m], secilen, ONI[m]) for m in UYELER}
s_boyut = {p: cv2.imread(p).shape[:2] for p in secilen}
s_pred = yonlendir(s_ham, secilen, s_boyut)
say = np.zeros(4, int); bos = 0
manifest = []
for p in secilen:
    b = s_pred[p]; H, W = s_boyut[p]; lines = []
    for x1, y1, x2, y2, cf, c in b:
        e = ESIK[NAMES[int(c)]]
        if e is None or cf < e: continue
        lines.append(f'{int(c)} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}'); say[int(c)] += 1
    ad = 'sozde_' + os.path.splitext(os.path.basename(p))[0]
    open(f'{OUT}/labels/{ad}.txt', 'w').write('\n'.join(lines))
    manifest.append({'ad': ad, 'kaynak': p, 'kutu': len(lines)}); bos += (len(lines) == 0)
json.dump({'esik': ESIK, 'hedef_kesinlik': HEDEF_KESINLIK, 'uyeler': {'dort': DORT, 'ma': MA_K},
           'goruntuler': manifest}, open(f'{OUT}/manifest.json', 'w'), indent=1)
gercek = np.zeros(4, int)
for p in glob.glob(f'{SRC}/labels/train/*.txt'):
    for l in open(p).read().split('\n'):
        if l.strip(): gercek[int(l.split()[0])] += 1
print(f'Sözde etiketleme: {(time.time()-t0)/60:.1f} dk')
print(f'Sözde kutu sayısı (ma/he/ex/se): {"/".join(map(str, say))} | hiç kutusu olmayan görüntü: {bos}/{len(secilen)}')
print(f'Karşılaştırma — gerçek eğitim etiketleri (383 görüntü): {"/".join(map(str, gercek))}')
print('Kaydedildi:', OUT)
