# ===== KAGGLE sürümü: Model topluluğu (EĞİTİMSİZ) — tek hücre =====
# Üç parçalı modelin (C30, R3, R4) tahminlerini birleştirir ve 149 TAM doğrulama görüntüsünde ölçer.
# Neden: Farklı tohumla eğitilmiş modeller farklı hatalar yapar; tahminleri birleştirmek gürültüyü azaltabilir.
# Test kümesi KULLANILMAZ.
# Hazırlık (sağ panel → Add Input):
#   (R5–R10 not defteri çıktılarını da ekle; R8 artık topluluklarda kullanılmıyor, eklemesen de olur)
#   1) Veri: "tinnkanjananuwat/ddr-dataset"
#   2) R3 ve R4: "Your Work" → R3 ve R4 not defterlerinin çıktıları (Notebook Output)
#   3) C30: ana hesap Drive'daki ddr_runs/tiling_v8s/weights/best.pt'yi indir, adını C30.pt yap,
#      Kaggle'a küçük bir veri kümesi olarak yükle (22 MB) ve ekle. Yüklenemezse sorun değil:
#      hücre C30'suz (R3 + R4) devam eder.
# Ayarlar: Accelerator = GPU, Internet = On.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, zipfile, time
import cv2, numpy as np
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
TOP = '/kaggle/working/topluluk'; os.makedirs(TOP, exist_ok=True)
T, OVERLAP = 1024, 128; S = T - OVERLAP
NAMES = ['ma', 'he', 'ex', 'se']
trapz = getattr(np, 'trapezoid', None) or np.trapz

# ---- Ağırlıkları bul (Add Input ile eklenenler /kaggle/input altında görünür) ----
def bul(*desenler):
    for d in desenler:
        h = sorted(glob.glob(f'/kaggle/input/**/{d}', recursive=True))
        if h: return h[0]
    return None
yollar = {'C30': bul('C30.pt', 'tiling_v8s/weights/best.pt'),
          'R3':  bul('tiling_R3/weights/best.pt', 'R3.pt'),
          'R4':  bul('tiling_R4/weights/best.pt', 'R4.pt'),
          'R5':  bul('tiling_R5/weights/best.pt', 'R5.pt'),
          'R6':  bul('tiling_R6/weights/best.pt', 'R6.pt'),       # R6 = yolov8m
          'R7':  bul('tiling_R7/weights/best.pt', 'R7.pt'),       # R7 = P2 başlığı
          'R8':  bul('tiling_R8/weights/best.pt', 'R8.pt'),       # R8 = 640 px parçalar
          'R9':  bul('tiling_R9/weights/best.pt', 'R9.pt'),       # R9 = P2, seed 1
          'R10': bul('tiling_R10/weights/best.pt', 'R10.pt'),     # R10 = yalnızca ma (uzman); çıktısındaki 0 sınıfı = ma
          'R11': bul('tiling_R11/weights/best.pt', 'R11.pt')}     # R11 = ma uzmanı, 2. tohum
ONI = {m: 'yok' for m in yollar}; ONI['R3'] = 'lab_clahe'; ONI['R13'] = 'hist_esle'; ONI['R14'] = 'tophat_b'
PARCA = {'R8': 640}                                              # diğerleri 1024       # her modelin eğitildiği ön işleme
for m, y in yollar.items(): print(f'{m}: {y or "BULUNAMADI"}')
MODELLER = {m: ONI[m] for m, y in yollar.items() if y}
assert 'R3' in MODELLER and 'R4' in MODELLER, 'R3/R4 ağırlıkları yok: not defteri çıktılarını Add Input ile ekledin mi?'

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

def starts(L, T=1024):                         # parça başlangıçları; örtüşme parça boyunun 1/8'i
    S = T - T // 8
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

def degerlendir(preds, gts, conf_eval=0.25):
    res = {}
    for c, ad in enumerate(NAMES):
        ent, n_gt = [], 0
        for s in preds:
            n_gt += int((gts[s][:, 0] == c).sum())
            for row in preds[s][preds[s][:, 5] == c]: ent.append((row[4], s, row[:4]))
        ent.sort(key=lambda e: -e[0])
        if not ent or n_gt == 0:
            res[ad] = {'AP50': 0.0, 'kacirilan@0.25': 1.0, 'n_gt': n_gt}; continue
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
        k = int((np.array([e[0] for e in ent]) >= conf_eval).sum())
        r_at = float(ctp[k-1] / max(n_gt, 1)) if k else 0.0
        res[ad] = {'AP50': round(float(ap), 4), 'kacirilan@0.25': round(1 - r_at, 3), 'n_gt': n_gt}
    res['mAP50'] = round(float(np.mean([res[n]['AP50'] for n in NAMES])), 4)
    return res

# ---- 1) Her model için parçalı tahmin (bir kez hesaplanır, diske önbelleğe alınır) ----
val_imgs = sorted(glob.glob(f'{SRC}/images/val/*.jpg'))
boyut = {p: cv2.imread(p).shape[:2] for p in val_imgs}
gts = {p: kutular(p, *boyut[p]) for p in val_imgs}
ham = {}                                                  # model → {görüntü: parça tahminleri (NMS öncesi)}
for m, oni in MODELLER.items():
    onbellek = f'{TOP}/tahmin_val_{m}.npz'
    if os.path.exists(onbellek):
        z = np.load(onbellek); ham[m] = {p: z[os.path.basename(p)] for p in val_imgs}; continue
    t0 = time.time(); model = YOLO(yollar[m]); ham[m] = {}
    T = PARCA.get(m, 1024)                                # modelin eğitildiği parça boyu
    for p in val_imgs:
        im = onisle(cv2.imread(p), oni); H, W = im.shape[:2]; bs = []
        for y0 in starts(H, T):
            for x0 in starts(W, T):
                r = model.predict(im[y0:min(y0+T, H), x0:min(x0+T, W)], imgsz=1024, conf=0.001, iou=0.6,
                                  max_det=1000, verbose=False, device=0)[0]
                b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; bs.append(b)
        ham[m][p] = np.concatenate(bs) if bs else np.zeros((0, 6))
    np.savez_compressed(onbellek, **{os.path.basename(p): v for p, v in ham[m].items()})
    print(f'{m}: tahmin {(time.time()-t0)/60:.1f} dk')

# ---- 2) Birleştirme yöntemleri ----
def tek(m):                                   # tek model: parçalar sınıf bazlı NMS ile birleşir (eski yöntem)
    return {p: nms(ham[m][p]) for p in val_imgs}

def topluluk_nms(ms):                         # tüm modellerin kutularını havuzla, NMS ile çakışanları ele
    return {p: nms(np.concatenate([ham[m][p] for m in ms])) for p in val_imgs}

def topluluk_wbf(ms, iou=0.55, esik=0.01):    # WBF: çakışan kutuların konumunu ve güvenini ORTALAR
    out = {}
    for p in val_imgs:
        H, W = boyut[p]; n = np.array([W, H, W, H], np.float32)
        bl, sl, ll = [], [], []
        for m in ms:
            b = nms(ham[m][p]); b = b[b[:, 4] >= esik]   # önce her modelin kendi parça birleşimi
            bl.append(np.clip(b[:, :4] / n, 0, 1)); sl.append(b[:, 4]); ll.append(b[:, 5])
        bb, ss, cc = weighted_boxes_fusion(bl, sl, ll, iou_thr=iou, skip_box_thr=esik, conf_type='avg')
        out[p] = np.c_[bb * n, ss, cc] if len(bb) else np.zeros((0, 6))
    return out

# ---- 3) Değerlendir ----
sonuc = {}
for m in MODELLER: sonuc[f'tek_{m}'] = degerlendir(tek(m), gts)
# Karşılaştırılacak topluluklar (yalnızca dosyası bulunan modellerle)
BES = ['C30', 'R3', 'R4', 'R5', 'R6']                          # önceki en iyi (0,401)
# Önceki sonuçlar (10 Aralık): 5li 0,401 · 5li+R7 0,404 · 5li+R7+R9 0,404 · 5li+R7+R10 0,406 → hepsi yeniden hesaplanmasın diye
# yalnızca karşılaştırma için gereken ikisi tutuldu.
DORT = BES + ['R7', 'R9']                                     # 4 sınıflı modellerin topluluğu (he/ex/se kaynağı)
aday = [('5li+R7+R9', DORT)]
gruplar = [(ad, ms) for ad, ms in aday if all(m in MODELLER for m in ms)]
_wbf_onbellek = {}
def wbf_c(ms):                                                # aynı üye listesi için WBF'yi bir kez hesapla
    k = tuple(ms)
    if k not in _wbf_onbellek: _wbf_onbellek[k] = topluluk_wbf(ms)
    return _wbf_onbellek[k]
for ad, ms in gruplar:
    sonuc[f'WBF_{ad}'] = degerlendir(wbf_c(ms), gts)

# ---- 4) SINIFA GÖRE YÖNLENDİRME: her sınıfın kutuları, o sınıfta güçlü olan kaynaktan alınır ----
# Neden: R10 tek başına ma'da 0,246; 4 sınıflı modellerle aynı WBF'ye girince 0,243'e iniyor (güvenler ortalanıyor).
def sinif_bazli(kaynak):                                      # kaynak: {sınıf no: üye listesi}
    out = {}
    for p in val_imgs:
        parcalar = []
        for c, ms in kaynak.items():
            b = wbf_c(ms)[p]; parcalar.append(b[b[:, 5] == c])
        out[p] = np.concatenate(parcalar) if parcalar else np.zeros((0, 6))
    return out

yonlendirme = [('ma:R10 | diğer:4sınıflı', ['R10']),
               ('ma:R10+R11 | diğer:4sınıflı', ['R10', 'R11']),          # iki ma uzmanı (R11 varsa)
               ('ma:R10+R11+R7 | diğer:4sınıflı', ['R10', 'R11', 'R7'])]  # + ma'da en iyi 4 sınıflı model
for ad, ma_uyeleri in yonlendirme:
    if not all(m in MODELLER for m in ma_uyeleri + DORT): continue
    t0 = time.time()
    sonuc[ad] = degerlendir(sinif_bazli({0: ma_uyeleri, 1: DORT, 2: DORT, 3: DORT}), gts)
    print(f'{ad}: {(time.time()-t0)/60:.1f} dk')
for m in ['R10', 'R11']:                                      # uzmanların tek başına ma'sı (karşılaştırma için)
    if m in MODELLER: sonuc[f'tek_{m} (yalnız ma)'] = sonuc.pop(f'tek_{m}')

json.dump(sonuc, open(f'{TOP}/topluluk_dogrulama.json', 'w'), indent=1)
print(f"\nDOĞRULAMA (149 tam görüntü, AP50) — {TOP}/topluluk_dogrulama.json")
print(f"{'yapılandırma':34s} {'mAP50':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES) + '   kaçırılan% (ma/he/ex/se)')
for k, v in sonuc.items():
    print(f"{k:34s} {v['mAP50']:6.3f} " + ' '.join(f"{v[n]['AP50']:6.3f}" for n in NAMES) +
          '   ' + '/'.join(f"{100*v[n]['kacirilan@0.25']:.0f}" for n in NAMES))
