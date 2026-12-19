# ===== KAGGLE: 3. VE SON TEST — SON + R14 + düzeltilmiş yatay ayna TTA (x + 5 px) — tek hücre =====
# Neden: etiket analizinde DDR XML kutularının maskelere göre +1 px kaydığı bulundu; aynalamada bu kayma ters dönüp küçük kutuları bozuyordu.
#   Aynalı kutulara x + PX_H düzeltmesiyle DOĞRULAMADA 0,409 → 0,445 (+0,036; önceden konan +0,01 eşiğini geçti).
# Tüm seçimler (üyeler, PX_H = 5, sınıf eşikleri) YALNIZCA doğrulamada yapıldı; test bu hücrede TEK KEZ kullanılır (toplam 3. kullanım, raporda açıkça).
# Girdiler (Add Input), 13 adet: 1) ddr-dataset (tinnkanjananuwat)  2) c30-pt  3) deney-r3  4) deney-r4  5) deney-r5
#   6) deneme-yolov8m-deney-r6  7) deney-r7  8) deney-r9  9) deney-r10  10) deney-r11  11) deney-r14
#   12) topluluk-kar-la-t-rmas-2 (eski test tahminleri)  13) tta (doğrulama tahminleri).
# Ayarlar: GPU T4, Internet = On. Save Version (~25–35 dk).
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, time
import cv2, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
OUT = '/kaggle/working/test_sonuc_3'; os.makedirs(OUT, exist_ok=True)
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
EK    = ['R14']                                                      # SON + R14 + yatay ayna (x+5)
ONI = {m: 'yok' for m in DORT + MA_K + EK}; ONI.update({'R3': 'lab_clahe', 'R13': 'hist_esle', 'R14': 'tophat_b'})
yollar = {'C30': bul('C30.pt', 'tiling_v8s/weights/best.pt'), **{m: bul(f'tiling_{m}/weights/best.pt') for m in DORT + MA_K + EK if m != 'C30'}}
for m, y in yollar.items(): print(f'{m}: {y or "BULUNAMADI"}')
KAGGLE_ADI = {'C30': 'datasets/ravzanurerdoan/c30-pt', 'R3': 'deney-r3', 'R4': 'deney-r4', 'R5': 'deney-r5',
              'R6': 'deneme-yolov8m-deney-r6', 'R7': 'deney-r7', 'R9': 'deney-r9', 'R10': 'deney-r10', 'R11': 'deney-r11', 'R14': 'deney-r14'}
eksik = [m for m in DORT + MA_K + ['R14'] if not yollar.get(m)]
assert not eksik, 'EKSİK GİRDİ → Add Input ile şunları ekle: ' + ', '.join(f'{m} ({KAGGLE_ADI[m]})' for m in eksik)
EK = [m for m in EK if yollar[m]]
UYELER = list(dict.fromkeys(DORT + MA_K + EK))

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




PX_H = 5                                                               # doğrulamada seçildi (x+4: 0,440, x+5: 0,445, x+6: 0,439)
for f in glob.glob('/kaggle/input/**/val_ham_*.npz', recursive=True) + glob.glob('/kaggle/input/**/test_ham_*.npz', recursive=True):
    if not os.path.exists(f'{OUT}/{os.path.basename(f)}'): shutil.copy(f, OUT)

# ---- 1) Aynalı tahmin: önce ön işle, sonra aynala, parçalı tahmin et, kutuları geri çevir ----
def tahmin_ayna(agirlik, imgs, oni, yon):
    model = YOLO(agirlik); out = {}
    for p in imgs:
        im = onisle(cv2.imread(p), oni); H, W = im.shape[:2]
        im = cv2.flip(im, 1 if yon == 'h' else 0); bs = []
        for y0 in starts(H):
            for x0 in starts(W):
                t = im[y0:min(y0+T, H), x0:min(x0+T, W)]
                r = model.predict(t, imgsz=1024, conf=0.001, iou=0.6, max_det=1000, verbose=False, device=0)[0]
                b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; bs.append(b)
        b = np.concatenate(bs) if bs else np.zeros((0, 6))
        if yon == 'h': b[:, [0, 2]] = W - b[:, [2, 0]]                 # x geri çevrilir
        else:          b[:, [1, 3]] = H - b[:, [3, 1]]                 # y geri çevrilir
        out[p] = b
    return out


def kaydir_x(d, px):
    out = {}
    for p, b in d.items():
        b = b.copy(); b[:, [0, 2]] += px; out[p] = b
    return out
def tahminler(split, imgs):
    ham = {}
    for m in UYELER:
        for ek, yon in [('', None), ('_h', 'h')]:
            f = f'{OUT}/{split}_ham_{m}{ek}.npz'
            if os.path.exists(f): z = np.load(f); ham[m + ek] = {p: z[os.path.basename(p)] for p in imgs}; continue
            t0 = time.time()
            ham[m + ek] = tahmin_ham(yollar[m], imgs, ONI[m]) if yon is None else tahmin_ayna(yollar[m], imgs, ONI[m], yon)
            np.savez_compressed(f, **{os.path.basename(p): x for p, x in ham[m + ek].items()})
            print(f'{split} {m}{ek}: {(time.time()-t0)/60:.1f} dk')
    for m in UYELER: ham[m + '_h'] = kaydir_x(ham[m + '_h'], PX_H)
    return ham
D0, M0 = list(DORT), list(MA_K)
def yapilandir(ham, imgs, boyut, ad):
    ekD, ekM, ekler = {'SON': ([], [], ['']), 'SON+R14': (EK, EK, ['']), 'SON+R14+yatay ayna (x+5)': (EK, EK, ['', '_h'])}[ad]
    DORT[:] = [m + e for m in D0 + ekD for e in ekler]; MA_K[:] = [m + e for m in M0 + ekM for e in ekler]
    out = yonlendir(ham, imgs, boyut); DORT[:] = D0; MA_K[:] = M0; return out
ADLAR = ['SON', 'SON+R14', 'SON+R14+yatay ayna (x+5)']

# ---- 1) DOĞRULAMA: eşikler (F1-en-iyi) burada seçilir ----
v_imgs, v_boyut, v_gts = hazirla('val'); v_ham = tahminler('val', v_imgs)
v = {ad: degerlendir(yapilandir(v_ham, v_imgs, v_boyut, ad), v_gts) for ad in ADLAR}
ESIK = {ad: {n: v[ad][n]['f1_esik'] for n in NAMES} for ad in ADLAR}
print('DOĞRULAMA:', {ad: v[ad]['mAP50'] for ad in ADLAR}, '(beklenen 0,409 / 0,413 / 0,445)')

# ---- 2) TEST: TEK KEZ ----
t_imgs, t_boyut, t_gts = hazirla('test'); t_ham = tahminler('test', t_imgs)
sonuc, t_tahmin = {}, {}
for ad in ADLAR:
    t_tahmin[ad] = yapilandir(t_ham, t_imgs, t_boyut, ad)
    sonuc[ad] = degerlendir(t_tahmin[ad], t_gts, esikler=ESIK[ad])
json.dump({'dogrulama': v, 'test': sonuc, 'esikler': ESIK, 'PX_H': PX_H}, open(f'{OUT}/test_sonuc_3.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/test_tahmin_SON3.npz', **{os.path.basename(p): x for p, x in t_tahmin[ADLAR[-1]].items()})
print(f"\nTEST (225 tam görüntü, AP50) — {OUT}/test_sonuc_3.json")
print(f"{'yapılandırma':28s} {'mAP50':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES) + '   kaçırılan% @0,25 | @seçilen eşik (ma/he/ex/se)')
for k, r in sonuc.items():
    print(f"{k:28s} {r['mAP50']:6.3f} " + ' '.join(f"{r[n]['AP50']:6.3f}" for n in NAMES) + '   ' +
          '/'.join(f"{100*r[n]['kacirilan@0.25']:.0f}" for n in NAMES) + ' | ' + '/'.join(f"{100*r[n]['kacirilan@esik']:.0f}" for n in NAMES))
print('\nSeçilen eşikte kesinlik %:')
for k, r in sonuc.items(): print(f"{k:28s} " + '/'.join(f"{100*r[n]['precision@esik']:.0f}" for n in NAMES))
print('Kontrol: TEST "SON" = 0,224 olmalı (12 Aralık ile aynı).')
