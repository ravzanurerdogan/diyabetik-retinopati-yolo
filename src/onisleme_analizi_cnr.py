# ===== Ön işleme analizi (EĞİTİMSİZ) — tek Colab hücresi =====
# Amaç: Her ön işleme yönteminin lezyonları arka plandan ne kadar ayırdığını ölçmek.
# Ölçüt: CNR (kontrast/gürültü oranı) = |lezyon içi ort. - çevre halka ort.| / çevre halka std.
# Yalnızca DOĞRULAMA kümesi kullanılır (test kümesine dokunulmaz).
import os, glob, zipfile, json, time
import numpy as np, cv2, pandas as pd
import matplotlib.pyplot as plt

DRIVE = '/content/drive/MyDrive'
try:
    from google.colab import drive
    if not os.path.isdir(DRIVE): drive.mount('/content/drive')
except ImportError:
    pass                                                  # Colab dışında çalışıyorsa
ZIP  = os.environ.get('DDR_ZIP', f'{DRIVE}/ddr_yolo.zip')
ROOT = os.environ.get('DDR_ROOT', '/content/ddr_yolo')
OUT  = os.environ.get('DDR_OUT', f'{DRIVE}/ddr_runs/onisleme_analizi')
SPLIT = 'val'
MAX_BOX_PER_IMG = 300          # hız için her görüntüden en fazla bu kadar kutu
SINIF = {0: 'ma', 1: 'he', 2: 'ex', 3: 'se'}
os.makedirs(OUT, exist_ok=True)

# --- 1) Veriyi aç ve doğrulama görüntülerini bul ---
if not glob.glob(f'{ROOT}/**/*.txt', recursive=True):
    with zipfile.ZipFile(ZIP) as z: z.extractall(os.path.dirname(ROOT))
imgs = [p for p in glob.glob(f'{ROOT}/**/*', recursive=True)
        if p.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))
        and f'/{SPLIT}/' in p.replace('\\', '/') and '/images' in p]
def etiket_yolu(p):
    return os.path.splitext(p.replace('/images/', '/labels/'))[0] + '.txt'
imgs = sorted(p for p in imgs if os.path.exists(etiket_yolu(p)))
print(f'{SPLIT}: {len(imgs)} görüntü bulundu')
assert imgs, 'Görüntü bulunamadı: ROOT yolunu ve klasör yapısını kontrol et'

# --- 2) Ön işleme yöntemleri: her biri BGR görüntü alır, analiz için tek kanal döndürür ---
# Renkli çıktılarda yeşil kanal ölçülür (lezyon kontrastı en çok yeşil kanalda).
def fov_maskesi(bgr):
    return (bgr[:, :, 2] > 15).astype(np.uint8)          # kırmızı kanal > 15: retina alanı

def clahe(g, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)

def arka_plan_norm(bgr):
    # Ben Graham yöntemi: görüntüden büyük ölçekli bulanık hâlini çıkar (aydınlatma farkını siler)
    s = max(bgr.shape[:2]) / 30
    blur = cv2.GaussianBlur(bgr, (0, 0), s)
    return cv2.addWeighted(bgr, 4, blur, -4, 128)

def yontemler(bgr):
    g = bgr[:, :, 1]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe(lab[:, :, 0])
    lab_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    return {
        'RGB (baseline)':      cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        'Yeşil kanal':         g,
        'Yeşil + CLAHE':       clahe(g),                       # 1. denemede kullanılan
        'Renkli CLAHE (LAB)':  lab_clahe[:, :, 1],
        'Arka plan norm.':     arka_plan_norm(bgr)[:, :, 1],
        'Black top-hat':       cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k),  # koyu lezyon: ma, he
        'White top-hat':       cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k),    # parlak lezyon: ex, se
    }

# --- 3) Kutu başına CNR ---
def cnr(img, fov, x1, y1, x2, y2):
    H, W = img.shape
    m = max(3, int(max(x2 - x1, y2 - y1)))                  # çevre halkası kutu boyu kadar
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    bolge = img[Y1:Y2, X1:X2].astype(np.float32)
    halka = fov[Y1:Y2, X1:X2].astype(bool).copy()
    halka[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    ic = img[y1:y2, x1:x2].astype(np.float32)
    if ic.size == 0 or halka.sum() < 20: return np.nan
    h = bolge[halka]
    return abs(ic.mean() - h.mean()) / (h.std() + 1e-6)

# --- 4) Tüm doğrulama görüntülerinde hesapla ---
rng = np.random.default_rng(0)
kayit, ornekler = [], {c: [] for c in SINIF.values()}
t0 = time.time()
for i, p in enumerate(imgs):
    bgr = cv2.imread(p)
    H, W = bgr.shape[:2]
    fov = fov_maskesi(bgr)
    lab = np.loadtxt(etiket_yolu(p), ndmin=2)
    if lab.size == 0: continue
    if len(lab) > MAX_BOX_PER_IMG: lab = lab[rng.choice(len(lab), MAX_BOX_PER_IMG, replace=False)]
    out = yontemler(bgr)
    for c, cx, cy, w, h in lab:
        x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
        x2, y2 = max(x1 + 1, int((cx + w / 2) * W)), max(y1 + 1, int((cy + h / 2) * H))
        ad = SINIF[int(c)]
        for yn, im in out.items():
            kayit.append((ad, yn, cnr(im, fov, x1, y1, x2, y2)))
        if len(ornekler[ad]) < 4 and rng.random() < 0.05:          # görsel için örnek kırp
            m = max(24, 2 * max(x2 - x1, y2 - y1))
            sl = (slice(max(0, y1 - m), y2 + m), slice(max(0, x1 - m), x2 + m))
            ornekler[ad].append({'RGB renkli': cv2.cvtColor(bgr[sl], cv2.COLOR_BGR2RGB),
                                 **{yn: im[sl] for yn, im in out.items()}})
    if (i + 1) % 25 == 0: print(f'{i+1}/{len(imgs)}  {time.time()-t0:.0f} sn')

df = pd.DataFrame(kayit, columns=['sinif', 'yontem', 'cnr']).dropna()

# --- 5) Özet tablo: sınıf bazlı medyan CNR ve baseline'a oran ---
ozet = df.pivot_table(index='yontem', columns='sinif', values='cnr', aggfunc='median')[list(SINIF.values())]
sira = list(yontemler(np.zeros((64, 64, 3), np.uint8)).keys())
ozet = ozet.loc[sira]
oran = (ozet / ozet.loc['RGB (baseline)']).round(2)
oran['ort. oran'] = oran.mean(axis=1).round(2)
n_kutu = df[df.yontem == 'RGB (baseline)'].groupby('sinif').size()
print('\nKutu sayısı:', n_kutu.to_dict())
print('\nMedyan CNR (yüksek = lezyon arka plandan daha ayrık):'); print(ozet.round(3))
print('\nBaseline\'a oran (>1 iyi):'); print(oran)
ozet.round(4).to_csv(f'{OUT}/cnr_medyan.csv'); oran.to_csv(f'{OUT}/cnr_oran.csv')

# Belirsizlik: oranlar için 1000 tekrarlı bootstrap %95 güven aralığı (kutular yeniden örneklenir)
gi = []
for ad in SINIF.values():
    base = df[(df.sinif == ad) & (df.yontem == 'RGB (baseline)')].cnr.values
    for yn in sira[1:]:
        v = df[(df.sinif == ad) & (df.yontem == yn)].cnr.values
        bs = [np.median(rng.choice(v, len(v))) / np.median(rng.choice(base, len(base))) for _ in range(1000)]
        gi.append((ad, yn, *np.percentile(bs, [2.5, 97.5]).round(2)))
gi = pd.DataFrame(gi, columns=['sinif', 'yontem', 'alt', 'ust'])
gi.to_csv(f'{OUT}/cnr_oran_guven_araligi.csv', index=False)
print('\nOran %95 güven aralığı (aralık 1\'i içeriyorsa fark belirsiz):')
kol_s = list(SINIF.values())
print((gi.pivot(index='yontem', columns='sinif', values='alt').astype(str) + '–' +
       gi.pivot(index='yontem', columns='sinif', values='ust').astype(str)).loc[sira[1:], kol_s])

# --- 6) Görseller: oran grafiği + örnek lezyon kırpıntıları ---
ax = oran.drop(columns='ort. oran').drop(index='RGB (baseline)').plot.barh(figsize=(8, 5))
ax.axvline(1, color='k', lw=1); ax.set_xlabel('Medyan CNR / baseline'); ax.set_title('Ön işleme: lezyon kontrastı (doğrulama)')
plt.tight_layout(); plt.savefig(f'{OUT}/cnr_oran.png', dpi=150); plt.show()

kol = ['RGB renkli'] + sira[1:]
for ad, lst in ornekler.items():
    if not lst: continue
    fig, axs = plt.subplots(len(lst), len(kol), figsize=(2 * len(kol), 2 * len(lst)), squeeze=False)
    for r, o in enumerate(lst):
        for cc, yn in enumerate(kol):
            axs[r, cc].imshow(o[yn], cmap=None if yn == 'RGB renkli' else 'gray'); axs[r, cc].axis('off')
            if r == 0: axs[r, cc].set_title(yn, fontsize=7)
    fig.suptitle(f'Örnek lezyonlar: {ad}'); plt.tight_layout()
    plt.savefig(f'{OUT}/ornek_{ad}.png', dpi=150); plt.show()
print('Kaydedildi:', OUT)
