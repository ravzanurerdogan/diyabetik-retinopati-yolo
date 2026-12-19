# ===== KAGGLE: DERS YÖNTEMLERİYLE SON İŞLEME MASKELERİ (yalnız DOĞRULAMA) — tek hücre =====
# Hata analizinde görülen yanlış alarm kaynaklarına klasik görüntü işleme maskeleriyle müdahale:
#   F1 Görüş alanı (FOV) kenar maskesi  — eşikleme + morfolojik açma + uzaklık dönüşümü; kenara çok yakın TÜM tespitler atılır
#   F2 Optik disk maskesi                — bulanıklaştırma + en parlak bölge; optik disk içindeki ex/se tespitleri atılır
#   F3 Damar maskesi                     — yeşil kanalda siyah top-hat + Otsu + bağlı bileşen (büyük/uzun yapılar); damar üstündeki ma tespitleri atılır
# Her maskenin ayarı ve açık/kapalı oluşu YALNIZCA doğrulamada seçilir. Test kümesine dokunulmaz.
# Ayrıca (varsa) R13 / R14 modelleri tek başına ve SON yapılandırmaya eklenerek doğrulamada ölçülür.
# Hazırlık (Add Input): veri + c30-pt + R3, R4, R5, R6, R7, R9, R10, R11 not defteri çıktıları (+ varsa R13, R14).
# Ayarlar: GPU (yalnız ilk tahmin için), Internet = On. Save Version ile çalıştır (~20 dk).
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, time
import cv2, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
OUT = '/kaggle/working/sonisleme'; os.makedirs(OUT, exist_ok=True)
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
yollar = {'C30': bul('C30.pt', 'tiling_v8s/weights/best.pt'), **{m: bul(f'tiling_{m}/weights/best.pt') for m in DORT + MA_K + EK if m != 'C30'}}
for m, y in yollar.items(): print(f'{m}: {y or "BULUNAMADI"}')
assert all(yollar[m] for m in DORT + MA_K), 'SON yapılandırmanın bir modeli eksik: Add Input ile ekle.'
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


# ---- 1) Doğrulama tahminleri (önbellekli) ----
v_imgs, v_boyut, v_gts = hazirla('val')
v_ham = {}
for m in UYELER:
    f = f'{OUT}/val_ham_{m}.npz'
    if os.path.exists(f): z = np.load(f); v_ham[m] = {p: z[os.path.basename(p)] for p in v_imgs}; continue
    t0 = time.time(); v_ham[m] = tahmin_ham(yollar[m], v_imgs, ONI[m])
    np.savez_compressed(f, **{os.path.basename(p): x for p, x in v_ham[m].items()}); print(f'{m}: {(time.time()-t0)/60:.1f} dk')

# ---- 2) Her görüntü için maskeler (orijinal görüntüden) ----
def maskeler(p):
    bgr = cv2.imread(p); H, W = bgr.shape[:2]
    fov = cv2.morphologyEx(fov_maske(bgr), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    r = np.sqrt(fov.sum() / np.pi)
    uzak = cv2.distanceTransform(fov, cv2.DIST_L2, 5)                       # her pikselin FOV kenarına uzaklığı
    # Optik disk: FOV kenarından uzak bölgede, bulanık parlaklığın en büyük olduğu nokta
    v = bgr.max(axis=2).astype(np.float32)
    v = cv2.GaussianBlur(v, (0, 0), max(3, r / 20)); v[uzak < 0.1 * r] = 0
    od = np.unravel_index(np.argmax(v), v.shape)                            # (y, x)
    # Damar: yeşil kanalda siyah top-hat → Otsu → büyük bağlı bileşenler
    g = bgr[:, :, 1]; k = max(7, int(r // 40) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    th[fov == 0] = 0; th[uzak < 0.03 * r] = 0                               # kenar parlamasını damar sanmasın
    _, bw = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    buyuk = np.zeros(n, bool); buyuk[1:] = st[1:, cv2.CC_STAT_AREA] >= 0.0003 * fov.sum()
    damar = buyuk[lbl]
    return {'uzak': uzak, 'r': r, 'od': od, 'damar': damar, 'bgr': bgr}

def filtrele(pred, M, kenar=0.0, od=0.0, damar=False):
    out = {}
    for p, b in pred.items():
        m = M[p]; cx = ((b[:, 0] + b[:, 2]) / 2).astype(int).clip(0, m['uzak'].shape[1] - 1)
        cy = ((b[:, 1] + b[:, 3]) / 2).astype(int).clip(0, m['uzak'].shape[0] - 1); tut = np.ones(len(b), bool)
        if kenar > 0: tut &= m['uzak'][cy, cx] >= kenar * m['r']
        if od > 0:
            ic = np.hypot(cy - m['od'][0], cx - m['od'][1]) < od * m['r']
            tut &= ~(ic & np.isin(b[:, 5], [2, 3]))                       # yalnız ex (2) ve se (3)
        if damar: tut &= ~(m['damar'][cy, cx] & (b[:, 5] == 0))              # yalnız ma (0)
        out[p] = b[tut]
    return out

t0 = time.time(); M = {p: maskeler(p) for p in v_imgs}; print(f'Maskeler: {(time.time()-t0)/60:.1f} dk')
for p in v_imgs: M[p].pop('bgr')

# ---- 3) Değerlendirme: önce SON, sonra her maske ayrı ayrı ----
son = yonlendir(v_ham, v_imgs, v_boyut)
sonuc = {'SON (maskesiz)': degerlendir(son, v_gts)}
print(f"SON doğrulama: {sonuc['SON (maskesiz)']['mAP50']} (beklenen 0,409)")
for d in [0.01, 0.02, 0.04, 0.08]: sonuc[f'F1 kenar {d:.2f}r'] = degerlendir(filtrele(son, M, kenar=d), v_gts)
for o in [0.10, 0.15, 0.20]: sonuc[f'F2 optik disk {o:.2f}r'] = degerlendir(filtrele(son, M, od=o), v_gts)
sonuc['F3 damar (ma)'] = degerlendir(filtrele(son, M, damar=True), v_gts)

# En iyi ayarları seç (yalnız SON'dan iyiyse) ve birleştir
taban = sonuc['SON (maskesiz)']['mAP50']
def en_iyi(onek):
    adaylar = {k: v['mAP50'] for k, v in sonuc.items() if k.startswith(onek)}
    k = max(adaylar, key=adaylar.get); return (k, adaylar[k]) if adaylar[k] > taban else (None, None)
secim = {'kenar': 0.0, 'od': 0.0, 'damar': False}
k1, _ = en_iyi('F1'); k2, _ = en_iyi('F2'); k3, _ = en_iyi('F3')
if k1: secim['kenar'] = float(k1.split()[2][:-1])
if k2: secim['od'] = float(k2.split()[3][:-1])
if k3: secim['damar'] = True
if any([k1, k2, k3]): sonuc['BİRLEŞİK (seçilenler)'] = degerlendir(filtrele(son, M, **secim), v_gts)

# ---- 4) Yeni modeller (R13 / R14): tek başına ve topluluğa eklenince ----
for m in EK:
    sonuc[f'tek_{m} ({ONI[m]})'] = degerlendir({p: nms(v_ham[m][p]) for p in v_imgs}, v_gts)
if EK:
    DORT_ESKI = list(DORT); DORT[:] = DORT_ESKI + EK
    sonuc[f'SON + {"+".join(EK)} (he/ex/se)'] = degerlendir(yonlendir(v_ham, v_imgs, v_boyut), v_gts)
    if 'R14' in EK:                                                      # top-hat modeli ma kaynağına da eklensin
        MA_ESKI = list(MA_K); MA_K[:] = MA_ESKI + ['R14']
        sonuc[f'SON + {"+".join(EK)} (+R14 ma da)'] = degerlendir(yonlendir(v_ham, v_imgs, v_boyut), v_gts)
        MA_K[:] = MA_ESKI
    DORT[:] = DORT_ESKI

json.dump({'sonuc': sonuc, 'secim': secim}, open(f'{OUT}/sonisleme_dogrulama.json', 'w'), indent=1)
print(f"\nDOĞRULAMA (149 tam görüntü, AP50) — {OUT}/sonisleme_dogrulama.json")
print(f"{'yapılandırma':34s} {'mAP50':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES) + '   fark')
for k, v in sonuc.items():
    print(f"{k:34s} {v['mAP50']:6.3f} " + ' '.join(f"{v[n]['AP50']:6.3f}" for n in NAMES) + f"   {v['mAP50']-taban:+.3f}")
print('Seçilen maskeler (doğrulamada SON\'dan iyi olanlar):', secim)

# ---- 5) Rapor görseli: bir doğrulama görüntüsünde üç maske ----
p = v_imgs[0]; bgr = cv2.imread(p); m = maskeler(p); H, W = bgr.shape[:2]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
axs[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); axs[0].set_title('Orijinal')
axs[1].imshow((m['uzak'] >= 0.04 * m['r']), cmap='gray'); axs[1].set_title('F1: FOV (kenardan 0,04r içeri)')
o = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy(); cv2.circle(o, (int(m['od'][1]), int(m['od'][0])), int(0.15 * m['r']), (255, 255, 0), max(3, W // 300))
axs[2].imshow(o); axs[2].set_title('F2: optik disk (0,15r)')
axs[3].imshow(m['damar'], cmap='gray'); axs[3].set_title('F3: damar maskesi (top-hat + Otsu)')
for a in axs: a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/maske_ornek.png', dpi=120); plt.close()
for k, yon in [('hist_esle', 'R13'), ('tophat_b', 'R14')]:
    o = onisle(bgr, k); fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); axs[0].set_title('Orijinal'); axs[1].imshow(cv2.cvtColor(o, cv2.COLOR_BGR2RGB))
    axs[1].set_title(f'{yon}: {k}'); [a.axis('off') for a in axs]; plt.tight_layout(); plt.savefig(f'{OUT}/onisleme_{k}.png', dpi=120); plt.close()
print('Kaydedildi:', sorted(os.listdir(OUT)))
