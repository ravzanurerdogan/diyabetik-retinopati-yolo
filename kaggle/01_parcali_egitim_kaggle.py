# ===== KAGGLE sürümü: Parçalı eğitim + DOĞRULAMADA değerlendirme — tek hücre =====
# Veri: Kaggle'daki hazır DDR kopyası (sağ panel → Add Input → "tinnkanjananuwat/ddr-dataset").
# Ayarlar: Accelerator = GPU (T4 x2 veya P100), Internet = On (telefon doğrulaması gerekir).
# UZUN EĞİTİM İÇİN: "Save Version" → "Save & Run All (Commit)". Arka planda çalışır, tarayıcıyı kapatabilirsin;
# çıktılar (/kaggle/working) sürümle birlikte kaydedilir. Etkileşimli oturumda bırakırsan kapanınca kaybolur.
# Colab sürümüyle aynı kurallar; tek fark veri kaynağı ve kayıt yeri.
# Test kümesi KULLANILMAZ. Seçim, 149 tam doğrulama görüntüsünde kendi değerlendiricimizle yapılır.

# ---------------- DENEY ----------------
DENEY = None            # ÇALIŞTIRMADAN ÖNCE YAZ: örn. 'R11' (aşağıdaki tabloya bak)
DENEYLER = {
    # ad: (ön işleme, model, epoch, augmentation ayarları)
    'R1': ('yok',       'yolov8s.pt', 100, {}),                                                  # sadece eşit bütçe (100 epoch)
    'R2': ('yok',       'yolov8s.pt', 100, dict(scale=0.25, flipud=0.5, degrees=10, mosaic=0.5)),  # küçük lezyon dostu aug.
    'R3': ('lab_clahe', 'yolov8s.pt', 30, {}),                                                   # C30 + renkli CLAHE (tek fark)
    'R4': ('yok',       'yolov8s.pt', 30, dict(seed=1)),                                         # C30 tekrar, farklı tohum (gürültü ölçümü)
    'R5': ('yok',       'yolov8s.pt', 30, dict(seed=2)),                                         # 4. topluluk üyesi
    'R6': ('yok',       'yolov8m.pt', 30, {}),                                                   # daha büyük model
    # --- Küçük lezyon (özellikle ma) için iki yeni yön, 10 Aralık ---
    'R7': ('yok',       'yolov8s-p2.yaml', 30, {}),        # P2 başlığı: 4 piksel adımlı ek çıkış katmanı (gövde ağırlıkları yolov8s.pt'den)
    'R8': ('yok',       'yolov8s.pt', 30, dict(tile=640)), # 640 px parçalar → ağa 1024'e büyütülerek verilir (lezyonlar 1,6 kat büyük görünür)
    'R9': ('yok',       'yolov8s-p2.yaml', 30, dict(seed=1)),   # P2 tekrarı, farklı tohum
    'R10': ('yok',      'yolov8s.pt', 30, dict(sinif=0)),  # MİKROANEVRİZMA UZMANI: yalnızca ma etiketleriyle tek sınıflı model
    'R11': ('yok',      'yolov8s.pt', 30, dict(sinif=0, seed=1)),  # ma uzmanı, 2. tohum
    # --- Yarı denetimli öğrenme (12 Aralık): gerçek etiketler + sozde_etiket_kaggle.py'nin ürettiği sözde etiketler ---
    'R12': ('yok',      'yolov8s.pt', 30, dict(sozde=True)),       # C30 ile aynı ayar; tek fark eğitime eklenen sözde etiketli görüntüler
    # --- Ders yöntemleri (13 Aralık): C30 ile aynı ayar, tek fark ön işleme ---
    'R13': ('hist_esle', 'yolov8s.pt', 30, {}),        # histogram eşleme: renk/aydınlatma farklarını ortak referansa çeker
    'R14': ('tophat_b',  'yolov8s.pt', 30, {}),        # mavi kanal yerine yeşilin siyah top-hat'i (ma/he'yi belirginleştirir)
    'R15': ('tophat_b',  'yolov8s.pt', 30, dict(seed=1)),  # R14 tekrarı, farklı tohum (ex artışı gerçek mi?)
    # --- Dış veri (13 Aralık): IDRiD'nin 81 piksel etiketli görüntüsü maskeden kutuya çevrilip EĞİTİME eklenir ---
    'R16': ('yok',       'yolov8s.pt', 30, dict(idrid=True)),     # C30 ile aynı ayar; tek fark +81 IDRiD görüntüsü
}
# Özel anahtarlar (augmentation değil): tile = parça boyu (varsayılan 1024), batch = toplu boyut (varsayılan 8; bellek hatasında 4 yap)
# ---------------------------------------

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy'], check=True)
import os, glob, json, random, zipfile, time
import cv2, numpy as np
from ultralytics import YOLO
import xml.etree.ElementTree as ET, shutil

RUNS  = '/kaggle/working/ddr_runs'
SRC   = '/kaggle/working/ddr_yolo'
assert DENEY in DENEYLER, f'DENEY satırına bir deney adı yaz (örn. R11). Seçenekler: {list(DENEYLER)}'
print('>>> ÇALIŞAN DENEY:', DENEY, DENEYLER[DENEY])
ONI, MODEL, EPOCH, AUG = DENEYLER[DENEY]
AUG = dict(AUG); T = AUG.pop('tile', 1024); BATCH = AUG.pop('batch', 8)
SINIF = AUG.pop('sinif', None)
IDRID = AUG.pop('idrid', False)   # True: eğitim kümesine IDRiD görüntüleri (maskeden kutu) eklenir
SOZDE = AUG.pop('sozde', False)   # True: eğitim kümesine sözde etiketli görüntüler eklenir        # uzman model: yalnızca bu sınıfın etiketleri (model içinde 0 numaralı sınıf olur)
NAME  = f'tiling_{DENEY}'
OVERLAP, KEEP_NEG = T // 8, 0.15; S = T - OVERLAP          # örtüşme parça boyunun 1/8'i (1024 → 128, 640 → 80)
NAMES = ['ma', 'he', 'ex', 'se']
trapz = getattr(np, 'trapezoid', None) or np.trapz

# ---- 0) GİRDİ KONTROLÜ (en başta; eksik varsa hemen ve adıyla söyler) ----
import re
_eksik = []
if not [d for d in glob.glob('/kaggle/input/**/lesion_detection', recursive=True) if os.path.isdir(d)]:
    _eksik.append('DDR veri kümesi (Add Input → ara: "ddr-dataset", sahibi tinnkanjananuwat)')
IDRID_MASKE = {}
if IDRID:
    for f in glob.glob('/kaggle/input/**/*', recursive=True):
        m = re.match(r'(IDRiD_\d+)_(MA|HE|EX|SE)\.(tif|tiff|png|jpg|bmp)$', os.path.basename(f), re.I)
        if m: IDRID_MASKE.setdefault(m.group(1), {})[m.group(2).upper()] = f
    if len(IDRID_MASKE) < 70:
        _eksik.append(f'IDRiD segmentasyon veri kümesi (Add Input → ara: "IDRiD"; içinde IDRiD_01_MA.tif gibi maske dosyaları olmalı). Bulunan maskeli görüntü: {len(IDRID_MASKE)}')
assert not _eksik, 'EKSİK GİRDİ:\n- ' + '\n- '.join(_eksik)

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

# ---- 2) Ön işleme (renkli CLAHE: renk korunur, sadece parlaklık kanalı LAB-L'de CLAHE) ----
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

# ---- 3) Parçalama (src/make_tiles.py ile aynı kurallar) ----
def starts(L):
    xs = list(range(0, max(L - T, 0) + 1, S))
    if xs[-1] + T < L: xs.append(max(L - T, 0))
    return xs

def kutular(p, H, W, etiket=None):                  # etiket: ayrı bir etiket dosyası yolu (sözde etiketler için)
    rows = []
    etiket = etiket or p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    for l in open(etiket).read().split('\n'):
        if not l.strip(): continue
        c, cx, cy, w, h = l.split(); cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append([int(c), (cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H])
    return np.array(rows).reshape(-1, 5)

TILES = f'/kaggle/working/ddr_tiles_{ONI}' + ('' if T == 1024 else f'_{T}') + ('' if SINIF is None else f'_sinif{SINIF}') + ('_sozde' if SOZDE else '') + ('_idrid' if IDRID else '')
SOZDE_LISTE = []                                       # (görüntü yolu, etiket yolu, ad)
if SOZDE:
    man = sorted(glob.glob('/kaggle/input/**/sozde/manifest.json', recursive=True))
    assert man, 'Sözde etiket çıktısı bulunamadı: sozde_etiket not defterinin çıktısını Add Input ile ekle.'
    M = json.load(open(man[0])); ld = os.path.join(os.path.dirname(man[0]), 'labels')
    SOZDE_LISTE = [(g['kaynak'], f"{ld}/{g['ad']}.txt", g['ad']) for g in M['goruntuler'] if os.path.exists(g['kaynak'])]
    print(f"Sözde etiketli görüntü: {len(SOZDE_LISTE)} | eşikler: {M['esik']}")
IDR = '/kaggle/working/idrid_yolo'
if IDRID and not os.path.exists(f'{IDR}/ok'):
    os.makedirs(RUNS, exist_ok=True)
    # (a) Maskeden kutuya dönüşüm: bağlı bileşen analizi (+ isteğe bağlı morfolojik genişletmeyle yakın parçaları birleştirme).
    #     Ayar, DDR'nin KENDİ maskeleri ile KENDİ XML kutuları karşılaştırılarak seçilir (DDR kutularını en iyi taklit eden ayar).
    def maske_oku(f):
        m = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if m is None: return None
        if m.ndim == 3: m = m.max(axis=2)
        return (m > (127 if f.lower().endswith('.jpg') else 0)).astype(np.uint8)
    def maske_kutu(m, baglanti, birlestir):
        etk = m if birlestir == 0 else cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*birlestir+1,)*2))
        n, lbl = cv2.connectedComponents(etk, connectivity=baglanti); out = []
        for i in range(1, n):
            ys, xs = np.where((lbl == i) & (m > 0))                 # kutu ORİJİNAL lezyon piksellerinden
            if len(xs): out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        return np.array(out, float).reshape(-1, 4)
    def esles(a, b):                                               # IoU ≥ 0,5 ile açgözlü eşleşme sayısı
        if not len(a) or not len(b): return 0
        kul = np.zeros(len(b), bool); k = 0
        for x in a:
            ix1, iy1 = np.maximum(x[0], b[:, 0]), np.maximum(x[1], b[:, 1]); ix2, iy2 = np.minimum(x[2], b[:, 2]), np.minimum(x[3], b[:, 3])
            i = np.clip(ix2-ix1, 0, None) * np.clip(iy2-iy1, 0, None)
            u = (x[2]-x[0])*(x[3]-x[1]) + (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]) - i
            iou = np.where(kul, -1, i / (u + 1e-9)); j = int(iou.argmax())
            if iou[j] >= 0.5: kul[j] = True; k += 1
        return k
    KOD = ['MA', 'HE', 'EX', 'SE']; ADAY = [(8, 0), (4, 0), (8, 2), (8, 5), (8, 9)]
    seg = [d for d in glob.glob('/kaggle/input/**/lesion_segmentation', recursive=True) if os.path.isdir(d)][0]
    ddr_m = {}
    for f in glob.glob(f'{seg}/**/*', recursive=True):
        ust = os.path.basename(os.path.dirname(f)).upper()
        if ust in KOD and '/train/' in f.replace('\\', '/'): ddr_m.setdefault(os.path.splitext(os.path.basename(f))[0], {})[ust] = f
    ornek = [st for st in sorted(ddr_m) if os.path.exists(f'{SRC}/labels/train/{st}.txt')][:80]
    print(f'Kalibrasyon: DDR maskeli eğitim görüntüsü {len(ddr_m)}, kullanılan {len(ornek)}')
    skor = {k: {a: [0, 0, 0] for a in ADAY} for k in KOD}           # [eşleşen, maske kutusu, XML kutusu]
    for st in ornek:
        H, W = cv2.imread(f'{SRC}/images/train/{st}.jpg').shape[:2]; g = kutular(f'{SRC}/images/train/{st}.jpg', H, W)
        for ci, k in enumerate(KOD):
            gt = g[g[:, 0] == ci, 1:]
            m = maske_oku(ddr_m[st][k]) if k in ddr_m[st] else None
            for a in ADAY:
                mk = maske_kutu(m, *a) if m is not None and m.shape[:2] == (H, W) else np.zeros((0, 4))
                s_ = skor[k][a]; s_[0] += esles(mk, gt); s_[1] += len(mk); s_[2] += len(gt)
    AYAR = {}
    for k in KOD:
        f1 = {a: 2*v[0] / max(v[1] + v[2], 1) for a, v in skor[k].items()}
        AYAR[k] = max(f1, key=f1.get) if len(ornek) else (8, 0)
        print(f'  {k}: ' + ' | '.join(f'bağ{a[0]} birleştir{a[1]}px F1={f1[a]:.2f}' for a in ADAY) + f'  → seçilen {AYAR[k]}')
    # (b) Ölçek: IDRiD görüntüsü, görüş alanı ÇAPI DDR eğitim medyanına eşit olacak şekilde küçültülür (lezyonlar aynı piksel boyunda görünsün)
    def fov_cap(bgr):
        xs = np.where(fov_maske(bgr).any(axis=0))[0]; return (xs.max() - xs.min()) if len(xs) else bgr.shape[1]
    ddr_cap = float(np.median([fov_cap(cv2.imread(p)) for p in sorted(glob.glob(f'{SRC}/images/train/*.jpg'))[::4]]))
    os.makedirs(f'{IDR}/images/train', exist_ok=True); os.makedirs(f'{IDR}/labels/train', exist_ok=True)
    resimler = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob('/kaggle/input/**/IDRiD_*', recursive=True)
                if os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png') and not re.search(r'_(MA|HE|EX|SE|OD)$', os.path.splitext(f)[0], re.I)}
    sayac = np.zeros(4, int); kayit = []
    for st, mk in sorted(IDRID_MASKE.items()):
        if st not in resimler: continue
        bgr = cv2.imread(resimler[st]); H0, W0 = bgr.shape[:2]; olc = min(1.0, ddr_cap / fov_cap(bgr))
        H, W = int(round(H0 * olc)), int(round(W0 * olc)); bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        lines = []
        for ci, k in enumerate(KOD):
            if k not in mk: continue                                  # IDRiD: maske yoksa o lezyon o görüntüde yok
            m = maske_oku(mk[k])
            if m is None or m.shape[:2] != (H0, W0): continue
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            for x1, y1, x2, y2 in maske_kutu(m, *AYAR[k]):
                lines.append(f'{ci} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}'); sayac[ci] += 1
        ad = f'idrid_{st}'; cv2.imwrite(f'{IDR}/images/train/{ad}.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        open(f'{IDR}/labels/train/{ad}.txt', 'w').write('\n'.join(lines)); kayit.append(ad)
    print(f'IDRiD eklenen görüntü: {len(kayit)} | kutu ma/he/ex/se: {sayac.tolist()} | DDR görüş alanı çapı medyanı: {ddr_cap:.0f} px')
    assert len(kayit) >= 70, 'IDRiD görüntüleri maskelerle eşleşmedi: DURDUR ve bana yaz'
    json.dump({'ayar': {k: list(v) for k, v in AYAR.items()}, 'kalibrasyon_f1': {k: {str(a): round(2*v[0]/max(v[1]+v[2], 1), 3) for a, v in skor[k].items()} for k in KOD},
               'kutu': sayac.tolist(), 'goruntu': len(kayit), 'ddr_cap': ddr_cap}, open(f'{IDR}/idrid_donusum.json', 'w'), indent=1)
    # Rapor görseli: bir IDRiD görüntüsü + üretilen kutular
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    p = f'{IDR}/images/train/{kayit[0]}.jpg'; b = cv2.imread(p); H, W = b.shape[:2]; renk = [(0, 255, 255), (0, 0, 255), (255, 255, 0), (0, 255, 0)]
    for c, x1, y1, x2, y2 in kutular(p, H, W): cv2.rectangle(b, (int(x1), int(y1)), (int(x2), int(y2)), renk[int(c)], max(2, W // 800))
    plt.figure(figsize=(10, 7)); plt.imshow(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)); plt.axis('off')
    plt.title('IDRiD maskesinden üretilen kutular (sarı ma, kırmızı he, camgöbeği ex, yeşil se)'); plt.tight_layout()
    plt.savefig(f'{RUNS}/idrid_ornek.png', dpi=110); shutil.copy(f'{IDR}/idrid_donusum.json', RUNS); plt.close()
    open(f'{IDR}/ok', 'w').write('ok')
IDRID_LISTE = [(p, None, os.path.basename(p)[:-4]) for p in sorted(glob.glob(f'{IDR}/images/train/*.jpg'))] if IDRID else []
if not os.path.exists(f'{TILES}/data.yaml'):
    random.seed(0)
    for split in ['train', 'val']:
        os.makedirs(f'{TILES}/images/{split}', exist_ok=True); os.makedirs(f'{TILES}/labels/{split}', exist_ok=True)
        liste = [(p, None, os.path.basename(p)[:-4]) for p in sorted(glob.glob(f'{SRC}/images/{split}/*.jpg'))]
        if split == 'train': liste += SOZDE_LISTE                # sözde etiketler YALNIZCA eğitime eklenir
        if split == 'train': liste += IDRID_LISTE                # IDRiD (tam etiketli) YALNIZCA eğitime; boş parça kuralı DDR ile aynı
        for p, etiket, stem in liste:
            img = onisle(cv2.imread(p), ONI); H, W = img.shape[:2]
            g = kutular(p, H, W, etiket)
            for y0 in starts(H):
                for x0 in starts(W):
                    x1t, y1t = min(x0+T, W), min(y0+T, H); tw, th = x1t-x0, y1t-y0; lines = []
                    for c, bx1, by1, bx2, by2 in g:
                        if SINIF is not None:                       # uzman: diğer sınıfları at, bu sınıfı 0 yap
                            if int(c) != SINIF: continue
                            c = 0
                        ix1, iy1, ix2, iy2 = max(bx1, x0), max(by1, y0), min(bx2, x1t), min(by2, y1t)
                        if ix2 <= ix1 or iy2 <= iy1: continue
                        if (ix2-ix1)*(iy2-iy1) < 0.5*(bx2-bx1)*(by2-by1): continue
                        lines.append(f'{int(c)} {((ix1+ix2)/2-x0)/tw:.6f} {((iy1+iy2)/2-y0)/th:.6f} {(ix2-ix1)/tw:.6f} {(iy2-iy1)/th:.6f}')
                    if not lines and etiket is not None: continue     # sözde etiketli görüntü: boş parça ALINMAZ (etiketsiz lezyon içerebilir)
                    if not lines and random.random() > KEEP_NEG: continue
                    cv2.imwrite(f'{TILES}/images/{split}/{stem}_x{x0}_y{y0}.jpg', img[y0:y1t, x0:x1t], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f'{TILES}/labels/{split}/{stem}_x{x0}_y{y0}.txt', 'w').write('\n'.join(lines))
        print(split, 'parça:', len(os.listdir(f'{TILES}/images/{split}')))
    adlar = ['ma', 'he', 'ex', 'se'] if SINIF is None else [['ma', 'he', 'ex', 'se'][SINIF]]
    open(f'{TILES}/data.yaml', 'w').write(f'path: {TILES}\ntrain: images/train\nval: images/val\nnames:\n' +
                                          ''.join(f'  {i}: {a}\n' for i, a in enumerate(adlar)))

os.makedirs(RUNS, exist_ok=True)
# ---- 4) Eğitim (sabit ayarlar + deneye özgü augmentation) ----
run = f'{RUNS}/{NAME}'; last, best, csv = f'{run}/weights/last.pt', f'{run}/weights/best.pt', f'{run}/results.csv'
bitti = os.path.exists(csv) and os.path.exists(best) and sum(1 for _ in open(csv)) - 1 >= EPOCH
t0 = time.time()
if bitti: print('Eğitim zaten bitmiş')
elif os.path.exists(last): YOLO(last).train(resume=True)
else:
    model = YOLO(MODEL).load('yolov8s.pt') if MODEL.endswith('.yaml') else YOLO(MODEL)   # .yaml: yeni mimari, eşleşen ağırlıklar aktarılır
    model.train(data=f'{TILES}/data.yaml', imgsz=1024, epochs=EPOCH, batch=BATCH, deterministic=True,
                      optimizer='AdamW', lr0=0.001, patience=EPOCH, workers=2, device=0, plots=False, save_period=10,
                      project=RUNS, name=NAME, exist_ok=True, **{'seed': 0, **AUG})
print(f'Eğitim süresi: {(time.time()-t0)/60:.0f} dk')

# ---- 5) Kendi değerlendiricimiz (src/eval_ablation.py ile aynı) — 149 TAM doğrulama görüntüsü ----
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

def tahmin(model, imgs, tiled, oni):
    out = {}
    for p in imgs:
        im = onisle(cv2.imread(p), oni); H, W = im.shape[:2]; bs = []
        crops = [(0, 0, im)] if not tiled else [(x0, y0, im[y0:min(y0+T, H), x0:min(x0+T, W)]) for y0 in starts(H) for x0 in starts(W)]
        for x0, y0, t in crops:
            r = model.predict(t, imgsz=1024, conf=0.001, iou=0.6, max_det=1000, verbose=False, device=0)[0]
            b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; bs.append(b)
        b = np.concatenate(bs) if bs else np.zeros((0, 6))
        out[p] = nms(b) if (tiled and len(b)) else b
    return out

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
        k = int((np.array([e[0] for e in ent]) >= conf_eval).sum()) if ent else 0
        r_at = float(ctp[k-1] / max(n_gt, 1)) if k else 0.0
        res[ad] = {'AP50': round(float(ap), 4), 'kacirilan@0.25': round(1 - r_at, 3), 'n_gt': n_gt}
    res['mAP50'] = round(float(np.mean([res[n]['AP50'] for n in NAMES])), 4)
    return res

val_imgs = sorted(glob.glob(f'{SRC}/images/val/*.jpg'))
gts = {p: kutular(p, *cv2.imread(p).shape[:2]) for p in val_imgs}
TABLO = f'{RUNS}/dogrulama_tablosu.json'                 # tüm deneylerin doğrulama sonuçları burada birikir
tablo = json.load(open(TABLO)) if os.path.exists(TABLO) else {}

# Referanslar (bir kez hesaplanır): baseline tam görüntü ve eski 30 epoch parçalı model
refs = {'A_baseline_tam': (f'{RUNS}/baseline_v8s/weights/best.pt', False, 'yok'),
        'C30_parcali_30ep': (f'{RUNS}/tiling_v8s/weights/best.pt', True, 'yok')}
for k, (w, tiled, oni) in refs.items():
    if k not in tablo and os.path.exists(w):
        tablo[k] = degerlendir(tahmin(YOLO(w), val_imgs, tiled, oni), gts); json.dump(tablo, open(TABLO, 'w'), indent=1)
    elif not os.path.exists(w): print('Referans bulunamadı (yolu kontrol et):', w)

ana = tahmin(YOLO(best), val_imgs, True, ONI)
if SINIF is not None:                                      # uzman modelin 0 sınıfını gerçek sınıf numarasına çevir
    for p in ana: ana[p][:, 5] = SINIF
tablo[NAME] = degerlendir(ana, gts)
tablo[NAME]['ayar'] = {'onisleme': ONI, 'model': MODEL, 'epoch': EPOCH, 'aug': AUG}
json.dump(tablo, open(TABLO, 'w'), indent=1)

print(f"\nDOĞRULAMA (149 tam görüntü, AP50) — {TABLO}")
print(f"{'yapılandırma':22s} {'mAP50':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES) + '   kaçırılan% (ma/he/ex/se)')
for k, v in tablo.items():
    print(f"{k:22s} {v['mAP50']:6.3f} " + ' '.join(f"{v[n]['AP50']:6.3f}" for n in NAMES) +
          '   ' + '/'.join(f"{100*v[n]['kacirilan@0.25']:.0f}" for n in NAMES))
