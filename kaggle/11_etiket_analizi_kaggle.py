# ===== KAGGLE: ETİKET TUTARLILIĞI ANALİZİ — CPU, tek hücre, YENİ TAHMİN/EĞİTİM YOK =====
# Soru: DDR'de aynı lezyon için iki etiket var (piksel maskesi + XML kutusu) ve kalibrasyonda yalnız ~%45–67 örtüştüler.
#  (1) Kutular maskeye göre SİSTEMATİK kaymış mı / büyük-küçük mü? (eğitim kümesi, eşleşen çiftler)
#  (2) Nihai modelin (SON, 12 Aralık) skoru kutu hassasiyetine ne kadar bağlı? → aynı test tahminleri
#      IoU ≥ 0,5 (resmî) / 0,3 / 0,1 ile ve maskeden üretilen kutulara karşı yeniden SAYILIR.
#  Model, eşik, ayar DEĞİŞMEZ; test tahminleri 12 Aralık'ta kaydedilmiş dosyadan okunur (yeni seçim yapılmaz).
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, time
import cv2, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
OUT = '/kaggle/working/etiket_analizi'; os.makedirs(OUT, exist_ok=True)
T, OVERLAP = 1024, 128; S = T - OVERLAP
NAMES = ['ma', 'he', 'ex', 'se']
trapz = getattr(np, 'trapezoid', None) or np.trapz

def bul(*desenler):
    for d in desenler:
        h = sorted(glob.glob(f'/kaggle/input/**/{d}', recursive=True))
        if h: return h[0]
    return None
DORT  = ['C30', 'R3', 'R4', 'R5', 'R6', 'R7', 'R9']                # SON yapılandırma: he/ex/se kaynağı
MA_K  = ['R10', 'R11', 'R7']                                         # SON yapılandırma: ma kaynağı
EK    = ['R14']                                                      # R13 (hist. eşleme) tek başına 0,282 → topluluğa alınmadı; R14 (top-hat) ekleniyor
ONI = {m: 'yok' for m in DORT + MA_K + EK}; ONI.update({'R3': 'lab_clahe', 'R13': 'hist_esle', 'R14': 'tophat_b'})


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
_REF_CDF = None
def fov_maske(bgr):                                    # görüş alanı: kırmızı kanal > 15 (siyah çerçeve dışarıda)
    return (bgr[:, :, 2] > 15).astype(np.uint8)

def _referans_cdf():                                   # histogram eşleme referansı: eğitimdeki ilk 50 görüntünün ortalama CDF'si
    global _REF_CDF
    if _REF_CDF is None:
        toplam = np.zeros((3, 256))
        for p in sorted(glob.glob(f'{SRC}/images/train/*.jpg'))[:50]:
            b = cv2.imread(p); m = fov_maske(b).astype(bool)
            for k in range(3):
                h = np.bincount(b[:, :, k][m], minlength=256).astype(float); toplam[k] += np.cumsum(h) / h.sum()
        _REF_CDF = toplam / 50
    return _REF_CDF

def onisle(bgr, yontem):
    if yontem == 'yok': return bgr
    if yontem == 'lab_clahe':
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if yontem == 'hist_esle':                          # HİSTOGRAM ESLEME (histogram specification), kanal başına, yalnız FOV içinde
        ref = _referans_cdf(); m = fov_maske(bgr).astype(bool); out = bgr.copy()
        for k in range(3):
            h = np.bincount(bgr[:, :, k][m], minlength=256).astype(float); cdf = np.cumsum(h) / max(h.sum(), 1)
            lut = np.searchsorted(ref[k], cdf).clip(0, 255).astype(np.uint8)   # kaynak CDF değerini referansta bul
            out[:, :, k] = np.where(m, lut[bgr[:, :, k]], 0)
        return out
    if yontem == 'tophat_b':                           # MAVİ kanal yerine yeşilin SİYAH TOP-HAT'i (koyu küçük yapılar: ma/he)
        g = bgr[:, :, 1]
        r = int(np.sqrt(fov_maske(bgr).sum() / np.pi)); k = max(7, (r // 60) | 1)   # çekirdek ≈ FOV yarıçapının 1/60'ı
        th = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out = bgr.copy(); out[:, :, 0] = cv2.convertScaleAbs(th, alpha=4)   # 4 kat güçlendirme
        return out
    raise ValueError(yontem)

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

IOU_ESIK = 0.5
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
            if io[j] >= IOU_ESIK: tp[i] = 1; used[s][j] = True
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




# ---- 0) Girdi kontrolü ----
_e = []
if not glob.glob('/kaggle/input/**/lesion_segmentation', recursive=True): _e.append('ddr-dataset (tinnkanjananuwat)')
TS = sorted(glob.glob('/kaggle/input/**/test_tahmin_SON.npz', recursive=True)); TC = sorted(glob.glob('/kaggle/input/**/test_ham_C30.npz', recursive=True))
if not TS: _e.append('topluluk-kar-la-t-rmas-2 (içinde test_sonuc/test_tahmin_SON.npz olmalı)')
assert not _e, 'EKSİK GİRDİ: ' + ', '.join(_e)

KOD = ['MA', 'HE', 'EX', 'SE']
seg = [d for d in glob.glob('/kaggle/input/**/lesion_segmentation', recursive=True) if os.path.isdir(d)][0]
MASKE = {'train': {}, 'test': {}}
for f in glob.glob(f'{seg}/**/*', recursive=True):
    ust = os.path.basename(os.path.dirname(f)).upper(); yol = f.replace('\\', '/')
    for sp in MASKE:
        if ust in KOD and f'/{sp}/' in yol: MASKE[sp].setdefault(os.path.splitext(os.path.basename(f))[0], {})[ust] = f
print('Maskeli görüntü: eğitim', len(MASKE['train']), '| test', len(MASKE['test']))
def maske_oku(f):
    m = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if m is None: return None
    if m.ndim == 3: m = m.max(axis=2)
    return (m > 0).astype(np.uint8)
def maske_kutulari(st, sp, H, W):                     # bağlı bileşen (8) → kutu; R16 kalibrasyonunda en iyi ayar
    rows = []
    for ci, k in enumerate(KOD):
        if k not in MASKE[sp].get(st, {}): continue
        m = maske_oku(MASKE[sp][st][k])
        if m is None or m.shape[:2] != (H, W): continue
        n, lbl, stt, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for x, y, w, h, a in stt[1:]: rows.append([ci, x, y, x + w, y + h])
    return np.array(rows, float).reshape(-1, 5)

# ---- 1) Eğitimde: XML kutusu ile maske kutusu eşleşmeleri (IoU ≥ 0,3) → kayma ve boyut oranı ----
tr_imgs = sorted(glob.glob(f'{SRC}/images/train/*.jpg')); kay = {k: [] for k in KOD}; ozet1 = {}
esles_say = {k: [0, 0, 0] for k in KOD}                                 # [eşleşen(IoU≥0,5), maske kutusu, XML kutusu]
for p in tr_imgs:
    st = os.path.basename(p)[:-4]
    if st not in MASKE['train']: continue
    H, W = cv2.imread(p).shape[:2]; g = kutular(p, H, W); mk = maske_kutulari(st, 'train', H, W)
    for ci, k in enumerate(KOD):
        a, b = g[g[:, 0] == ci, 1:], mk[mk[:, 0] == ci, 1:]
        esles_say[k][1] += len(b); esles_say[k][2] += len(a)
        if not len(a) or not len(b): continue
        for x in a:
            io = iou_1n(x, b); j = int(io.argmax())
            if io[j] >= 0.5: esles_say[k][0] += 1
            if io[j] >= 0.3:
                y = b[j]; w, h = x[2] - x[0], x[3] - x[1]
                kay[k].append([(x[0] + x[2]) / 2 - (y[0] + y[2]) / 2, (x[1] + x[3]) / 2 - (y[1] + y[3]) / 2,
                               w * h / max((y[2] - y[0]) * (y[3] - y[1]), 1), io[j], w, h])
print('\n(1) EĞİTİM: XML kutusu ↔ maske kutusu (DDR\'nin iki etiketi)')
print(f"{'sınıf':5s} {'XML':>6s} {'maske':>6s} {'F1@0,5':>7s} {'n(IoU≥0,3)':>10s} {'ort.dx':>7s} {'ort.dy':>7s} {'alan oranı(XML/maske) medyan':>28s} {'medyan IoU':>10s}")
for k in KOD:
    e = np.array(kay[k]).reshape(-1, 6); m_, b_, a_ = esles_say[k]; f1 = 2 * m_ / max(b_ + a_, 1)
    ozet1[k] = {'xml': a_, 'maske': b_, 'f1_05': round(f1, 3), 'n': len(e),
                'dx': round(float(e[:, 0].mean()), 2) if len(e) else None, 'dy': round(float(e[:, 1].mean()), 2) if len(e) else None,
                'alan_orani_medyan': round(float(np.median(e[:, 2])), 2) if len(e) else None, 'iou_medyan': round(float(np.median(e[:, 3])), 2) if len(e) else None}
    o = ozet1[k]; print(f"{k:5s} {a_:6d} {b_:6d} {f1:7.2f} {o['n']:10d} {o['dx'] or 0:7.2f} {o['dy'] or 0:7.2f} {o['alan_orani_medyan'] or 0:28.2f} {o['iou_medyan'] or 0:10.2f}")

# ---- 2) TEST: nihai tahminler farklı ölçütlerle (YENİ SEÇİM YOK) ----
t_imgs, t_boyut, t_gts = hazirla('test')
yukle = lambda f: (lambda z: {p: z[os.path.basename(p)] for p in t_imgs})(np.load(f))
SONP = yukle(TS[0]); C30P = {p: nms(b) for p, b in yukle(TC[0]).items()} if TC else None
t_mk = {p: maske_kutulari(os.path.basename(p)[:-4], 'test', *t_boyut[p]) for p in t_imgs}
sonuc = {}
for gt_ad, GT in [('XML kutu', t_gts), ('maske kutusu', t_mk)]:
    for esik in [0.5, 0.3, 0.1]:
        IOU_ESIK = esik
        for ad, P in [('SON', SONP), ('C30', C30P)]:
            if P is None: continue
            sonuc[f'{ad} | {gt_ad} | IoU≥{esik}'] = degerlendir(P, GT)
IOU_ESIK = 0.5
json.dump({'egitim_kayma': ozet1, 'test': sonuc}, open(f'{OUT}/etiket_analizi.json', 'w'), indent=1)
print(f"\n(2) TEST (225 görüntü, 12 Aralık'taki nihai tahminler; resmî ölçüt = XML kutu, IoU≥0,5)")
print(f"{'tahmin | doğru etiket | ölçüt':34s} {'mAP':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES))
for k, v in sonuc.items():
    print(f"{k:34s} {v['mAP50']:6.3f} " + ' '.join(f"{v[n]['AP50']:6.3f}" for n in NAMES))
print('Kontrol: "SON | XML kutu | IoU≥0.5" = 0,224 ve "C30 | XML kutu | IoU≥0.5" = 0,192 olmalı.')
