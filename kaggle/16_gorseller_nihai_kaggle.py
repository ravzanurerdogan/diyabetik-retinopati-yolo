# ===== KAGGLE: NİHAİ MODELLE RAPOR GÖRSELLERİ + HATA ANALİZİ + DEMO DOSYALARI (GPU GEREKMEZ) — tek hücre =====
# Girdi: 3. testin kaydedilmiş tahminleri (test_tahmin_SON3.npz, test_sonuc_3.json). Model ÇALIŞTIRILMAZ,
#   test kümesinde hiçbir ayar değiştirilmez; yalnızca mevcut tahminler görselleştirilir ve hatalar sınıflandırılır.
# Girdiler (Add Input), 2 adet: 1) ddr-dataset (tinnkanjananuwat)  2) test_kaggle_3 not defteri (14 Aralık). Accelerator: None (CPU yeter). Internet gerekmez.
# Çıktılar: /kaggle/working/gorseller_nihai/ (+ demo/ klasörü: web sayfası için 8 örnek görüntü + kutular.json) (PNG + CSV + özet.txt) — sağdaki Output panelinden indir.
import os, glob, json, random
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
OUT = '/kaggle/working/gorseller_nihai'; os.makedirs(OUT, exist_ok=True)
T, OVERLAP = 1024, 128; S = T - OVERLAP
NAMES = ['ma', 'he', 'ex', 'se']
AD_TR = {'ma': 'Mikroanevrizma', 'he': 'Kanama', 'ex': 'Sert eksuda', 'se': 'Yumuşak eksuda'}

def bul(*desenler):
    for d in desenler:
        h = sorted(glob.glob(f'/kaggle/input/**/{d}', recursive=True))
        if h: return h[0]
    return None
P_NPZ, P_JSON = bul('test_tahmin_SON3.npz'), bul('test_sonuc_3.json')
print('Tahmin dosyası:', P_NPZ, '\nSonuç dosyası:', P_JSON)
assert P_NPZ and P_JSON, 'EKSİK GİRDİ: test_kaggle_3 not defteri (içinde test_tahmin_SON3.npz ve test_sonuc_3.json)'
ESIK = json.load(open(P_JSON))['esikler']['SON+R14+yatay ayna (x+5)']          # doğrulamada seçilmiş eşikler
print('Kullanılan eşikler (doğrulamada seçildi):', ESIK)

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


# ---- Test görüntüleri, gerçek kutular, tahminler ----
t_imgs = sorted(glob.glob(f'{SRC}/images/test/*.jpg'))
boyut = {p: tuple(int(v) for v in cv2.imread(p).shape[:2]) for p in t_imgs}
gts = {p: kutular(p, *boyut[p]) for p in t_imgs}
z = np.load(P_NPZ); pred = {p: z[os.path.basename(p)] for p in t_imgs}

# ---- Eşleştirme (seçilen eşikte): her kutu DOĞRU / KAÇIRILAN / YANLIŞ ALARM ----
kayit = []                                                                # her satır bir kutu
for p in t_imgs:
    g, b = gts[p], pred[p]
    for c, n in enumerate(NAMES):
        gc = g[g[:, 0] == c][:, 1:]; bc = b[(b[:, 5] == c) & (b[:, 4] >= ESIK[n])]
        bc = bc[np.argsort(-bc[:, 4])]; used = np.zeros(len(gc), bool)
        for x1, y1, x2, y2, cf, _ in bc:
            io = iou_1n(np.array([x1, y1, x2, y2]), gc) if len(gc) else np.zeros(0)
            io_serbest = io.copy(); io_serbest[used] = 0
            if len(gc) and io_serbest.max() >= 0.5:
                j = io_serbest.argmax(); used[j] = True
                kayit.append((p, n, 'doğru', x1, y1, x2, y2, cf, float(io_serbest[j]))); continue
            # Yanlış alarmın türü: konum hatası (aynı sınıf kutuyla az örtüşme), sınıf karışıklığı, arka plan
            en_iyi_ayni = io.max() if len(io) else 0.0
            diger = g[g[:, 0] != c][:, 1:]
            en_iyi_diger = iou_1n(np.array([x1, y1, x2, y2]), diger).max() if len(diger) else 0.0
            tur = ('konum hatası' if en_iyi_ayni >= 0.1 else
                   'sınıf karışıklığı' if en_iyi_diger >= 0.3 else 'arka plan (etiketsiz lezyon olabilir)')
            kayit.append((p, n, 'yanlış alarm', x1, y1, x2, y2, cf, float(en_iyi_ayni)))
            kayit[-1] = kayit[-1] + (tur,)
        for j in np.where(~used)[0]:
            x1, y1, x2, y2 = gc[j]; kayit.append((p, n, 'kaçırılan', x1, y1, x2, y2, np.nan, np.nan))
df = pd.DataFrame([k + (None,) * (10 - len(k)) for k in kayit],
                  columns=['goruntu', 'sinif', 'durum', 'x1', 'y1', 'x2', 'y2', 'guven', 'iou', 'fp_turu'])
df['boyut_px'] = np.sqrt((df.x2 - df.x1) * (df.y2 - df.y1))
df.drop(columns='goruntu').to_csv(f'{OUT}/kutu_durumlari.csv', index=False)

# ---- 1) Özet: sınıf başına doğru / kaçırılan / yanlış alarm ----
oz = df.pivot_table(index='sinif', columns='durum', values='x1', aggfunc='count').reindex(NAMES).fillna(0).astype(int)
oz['yakalama %'] = (100 * oz['doğru'] / (oz['doğru'] + oz['kaçırılan'])).round(0)
oz['kesinlik %'] = (100 * oz['doğru'] / (oz['doğru'] + oz['yanlış alarm'])).round(0)
print('\n1) Seçilen eşikte kutu sayıları (test):'); print(oz)

# ---- 2) Yanlış alarm türleri ----
fp = df[df.durum == 'yanlış alarm']
ft = fp.pivot_table(index='sinif', columns='fp_turu', values='x1', aggfunc='count').reindex(NAMES).fillna(0).astype(int)
ft_yuzde = (100 * ft.div(ft.sum(axis=1), axis=0)).round(0)
print('\n2) Yanlış alarm türleri (%):'); print(ft_yuzde)
ft.to_csv(f'{OUT}/yanlis_alarm_turleri.csv')
ax = ft_yuzde.rename(index=AD_TR).plot.barh(stacked=True, figsize=(8, 3.5), colormap='Set2')
ax.set_xlabel('Yanlış alarmların yüzdesi'); ax.set_ylabel(''); ax.legend(fontsize=8, loc='lower right')
ax.set_title('Yanlış alarmlar nereden geliyor? (test, seçilen eşik)'); plt.tight_layout()
plt.savefig(f'{OUT}/yanlis_alarm_turleri.png', dpi=150); plt.close()

# ---- 3) Lezyon boyutuna göre yakalama oranı ----
araliklar = [0, 8, 16, 32, 64, 1e9]; etiket = ['<8', '8–16', '16–32', '32–64', '>64']
gt_df = df[df.durum.isin(['doğru', 'kaçırılan'])].copy()
gt_df['aralik'] = pd.cut(gt_df.boyut_px, araliklar, labels=etiket, right=False)
by = gt_df.groupby(['sinif', 'aralik'], observed=False).apply(
    lambda d: pd.Series({'n': len(d), 'yakalama': (d.durum == 'doğru').mean() * 100 if len(d) else np.nan}), include_groups=False)
tablo = by['yakalama'].unstack().reindex(NAMES).round(0); sayi = by['n'].unstack().reindex(NAMES).fillna(0).astype(int)
print('\n3) Boyuta göre yakalama % (lezyon kenarı ≈ √alan, piksel):'); print(tablo); print('Lezyon sayısı:'); print(sayi)
tablo.to_csv(f'{OUT}/boyuta_gore_yakalama.csv'); sayi.to_csv(f'{OUT}/boyuta_gore_sayi.csv')
fig, ax = plt.subplots(figsize=(8, 4))
for n in NAMES:
    m = sayi.loc[n] >= 20                                                  # 20'den az lezyonlu aralığı çizme (güvenilmez)
    ax.plot(np.array(etiket)[m.values], tablo.loc[n][m], marker='o', label=AD_TR[n])
ax.set_xlabel('Lezyon boyutu (≈ kenar uzunluğu, piksel)'); ax.set_ylabel('Yakalanan lezyon %')
ax.set_title('Küçük lezyonlar daha çok kaçırılıyor mu? (test, seçilen eşik)'); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(f'{OUT}/boyuta_gore_yakalama.png', dpi=150); plt.close()

# ---- 4) Örnek kırpıntılar: her sınıf için doğru / kaçırılan / yanlış alarm ----
KISA = {'konum hatası': 'konum', 'sınıf karışıklığı': 'sınıf', 'arka plan (etiketsiz lezyon olabilir)': 'arka plan'}
RENK = {'doğru': (0, 200, 0), 'kaçırılan': (255, 140, 0), 'yanlış alarm': (230, 0, 0)}
_onbellek = {}
def goruntu(p):
    if p not in _onbellek: _onbellek.clear(); _onbellek[p] = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    return _onbellek[p]
def kirp(r, cikti=160):
    im = goruntu(r.goruntu); H, W = im.shape[:2]
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2; k = max(64, 5 * max(r.x2 - r.x1, r.y2 - r.y1))
    X1, Y1 = int(max(0, cx - k / 2)), int(max(0, cy - k / 2)); X2, Y2 = int(min(W, X1 + k)), int(min(H, Y1 + k))
    c = im[Y1:Y2, X1:X2].copy(); s = cikti / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((r.x1 - X1) * s), int((r.y1 - Y1) * s)), (int((r.x2 - X1) * s), int((r.y2 - Y1) * s)), RENK[r.durum], 2)
    return c
rng = np.random.default_rng(0)
for n in NAMES:
    satirlar = []
    for durum in ['doğru', 'kaçırılan', 'yanlış alarm']:
        d = df[(df.sinif == n) & (df.durum == durum)]
        if durum == 'yanlış alarm': d = d.sort_values('guven', ascending=False).head(6)   # en emin yanlış alarmlar
        elif len(d): d = d.iloc[rng.choice(len(d), min(6, len(d)), replace=False)]
        satirlar.append((durum, d.sort_values('goruntu')))
    fig, axs = plt.subplots(3, 6, figsize=(12, 6.6))
    for i, (durum, d) in enumerate(satirlar):
        for j in range(6):
            ax = axs[i, j]; ax.axis('off')
            if j < len(d):
                r = d.iloc[j]; ax.imshow(kirp(r))
                if durum != 'kaçırılan': ax.set_title(f'güven {r.guven:.2f}', fontsize=8)
                if durum == 'yanlış alarm': ax.set_title(f'güven {r.guven:.2f} · {KISA[r.fp_turu]}', fontsize=8)
        axs[i, 0].text(-0.08, 0.5, durum.upper(), transform=axs[i, 0].transAxes, rotation=90, va='center', ha='right',
                       fontsize=10, color=np.array(RENK[durum]) / 255)
    fig.suptitle(f'{AD_TR[n]} — yeşil: doğru tespit, turuncu: kaçırılan (gerçek etiket), kırmızı: yanlış alarm (en emin 6)', fontsize=10)
    plt.tight_layout(); plt.savefig(f'{OUT}/ornek_{n}.png', dpi=150); plt.close()

# ---- 4b) "Etiketsiz lezyon mu?" kontrolü: her sınıfın en emin 12 ARKA PLAN yanlış alarmı (yakınında hiç etiket yok) ----
for n in NAMES:
    d = df[(df.sinif == n) & (df.durum == 'yanlış alarm') & (df.fp_turu.str.startswith('arka plan'))]
    d = d.sort_values('guven', ascending=False).head(12)
    fig, axs = plt.subplots(2, 6, figsize=(12, 4.6))
    for j, ax in enumerate(axs.flat):
        ax.axis('off')
        if j < len(d): r = d.iloc[j]; ax.imshow(kirp(r, 200)); ax.set_title(f'güven {r.guven:.2f}', fontsize=8)
    fig.suptitle(f'{AD_TR[n]} — yakınında HİÇ etiket olmayan en emin 12 tespit (gerçek ama etiketsiz lezyon olabilir mi?)', fontsize=10)
    plt.tight_layout(); plt.savefig(f'{OUT}/arka_plan_{n}.png', dpi=150); plt.close()

# ---- 5) Tam görüntü örneği (en çok lezyonlu 2 test görüntüsü) ----
yogun = df[df.durum.isin(['doğru', 'kaçırılan'])].groupby('goruntu').size().sort_values(ascending=False).index[:2]
for k, p in enumerate(yogun):
    im = goruntu(p).copy(); kal = max(2, im.shape[1] // 600)
    for r in df[df.goruntu == p].itertuples():
        cv2.rectangle(im, (int(r.x1) - kal, int(r.y1) - kal), (int(r.x2) + kal, int(r.y2) + kal), RENK[r.durum], kal)
    s = 1600 / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    plt.figure(figsize=(10, 10 * im.shape[0] / im.shape[1])); plt.imshow(im); plt.axis('off')
    plt.title('Tüm sınıflar — yeşil: doğru, turuncu: kaçırılan, kırmızı: yanlış alarm', fontsize=10)
    plt.tight_layout(); plt.savefig(f'{OUT}/tam_goruntu_{k + 1}.png', dpi=150); plt.close()

# ---- 6) Veri istatistiği: kutu sayıları ve boyut dağılımı (eğitim/doğrulama/test) ----
satir = []
for split in ['train', 'val', 'test']:
    for p in sorted(glob.glob(f'{SRC}/images/{split}/*.jpg')):
        for l in open(p.replace('/images/', '/labels/')[:-4] + '.txt').read().split('\n'):
            if l.strip():
                c, cx, cy, w, h = l.split(); satir.append((split, NAMES[int(c)], float(w) * float(h)))
st = pd.DataFrame(satir, columns=['bolum', 'sinif', 'alan_orani'])
sayim = st.pivot_table(index='sinif', columns='bolum', values='alan_orani', aggfunc='count').reindex(NAMES).fillna(0).astype(int)[['train', 'val', 'test']]
print('\n6) Kutu sayıları:'); print(sayim); sayim.to_csv(f'{OUT}/kutu_sayilari.csv')
fig, ax = plt.subplots(figsize=(8, 4))
for n in NAMES:
    v = st[(st.bolum == 'train') & (st.sinif == n)].alan_orani
    ax.hist(np.log10(v), bins=40, histtype='step', linewidth=1.5, label=f'{AD_TR[n]} (medyan {v.median():.0e})')
ax.set_xlabel('log10(kutu alanı / görüntü alanı)'); ax.set_ylabel('Kutu sayısı'); ax.legend(fontsize=8)
ax.set_title('Lezyonlar görüntüye göre çok küçük (eğitim kümesi)'); plt.tight_layout()
plt.savefig(f'{OUT}/kutu_boyut_dagilimi.png', dpi=150); plt.close()

# ---- 7) Etiket kontrol görseli: rastgele 6 eğitim lezyonu her sınıftan, etiket kutusuyla ----
tr = []
for p in sorted(glob.glob(f'{SRC}/images/train/*.jpg'))[:120]:
    H, W = cv2.imread(p).shape[:2]
    for c, x1, y1, x2, y2 in kutular(p, H, W): tr.append((p, NAMES[int(c)], 'doğru', x1, y1, x2, y2))
tr = pd.DataFrame(tr, columns=['goruntu', 'sinif', 'durum', 'x1', 'y1', 'x2', 'y2'])
fig, axs = plt.subplots(4, 6, figsize=(12, 8.6))
for i, n in enumerate(NAMES):
    d = tr[tr.sinif == n]; d = d.iloc[rng.choice(len(d), min(6, len(d)), replace=False)].sort_values('goruntu')
    for j in range(6):
        axs[i, j].axis('off')
        if j < len(d): axs[i, j].imshow(kirp(d.iloc[j]))
    axs[i, 0].text(-0.08, 0.5, AD_TR[n], transform=axs[i, 0].transAxes, rotation=90, va='center', ha='right', fontsize=10)
fig.suptitle('Etiket kontrolü: eğitim kümesinden rastgele lezyonlar ve uzman kutuları', fontsize=11)
plt.tight_layout(); plt.savefig(f'{OUT}/etiket_kontrol.png', dpi=150); plt.close()

with open(f'{OUT}/ozet.txt', 'w') as fo:
    fo.write('Eşikler: ' + json.dumps(ESIK) + '\n\n1) Kutu durumları\n' + oz.to_string() +
             '\n\n2) Yanlış alarm türleri (%)\n' + ft_yuzde.to_string() + '\n\n3) Boyuta göre yakalama %\n' +
             tablo.to_string() + '\n\nLezyon sayısı\n' + sayi.to_string() + '\n\n6) Kutu sayıları\n' + sayim.to_string())
print('\nKaydedildi:', sorted(os.listdir(OUT)))


# ---- 8) DEMO DOSYALARI: web sayfası için 8 test görüntüsü (küçültülmüş) + kutular (JSON) ----
# Seçim: lezyon sayısına göre sıralanmış test görüntülerinden eşit aralıklı 8 tane (az/orta/çok lezyonlu karışık); sonuçtan BAĞIMSIZ.
DEMO = f'{OUT}/demo'; os.makedirs(DEMO, exist_ok=True)
sayi = sorted(t_imgs, key=lambda p: len(gts[p]))
secilen = [sayi[int(i)] for i in np.linspace(len(sayi) * 0.15, len(sayi) - 1, 8)]
kayit = []
for k, p in enumerate(secilen):
    im = cv2.imread(p); H, W = im.shape[:2]; s_ = 1400 / max(H, W)
    im = cv2.resize(im, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
    ad = f'ornek_{k + 1}.jpg'; cv2.imwrite(f'{DEMO}/{ad}', im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b = pred[p]; tut = np.array([b_[4] >= ESIK[NAMES[int(b_[5])]] for b_ in b], bool) if len(b) else np.zeros(0, bool)
    b = b[tut]
    kayit.append({'dosya': ad, 'kaynak': os.path.basename(p), 'genislik': im.shape[1], 'yukseklik': im.shape[0],
                  'tahmin': [[NAMES[int(r[5])], round(float(r[4]), 3)] + [round(float(v) * s_, 1) for v in r[:4]] for r in b],
                  'gercek': [[NAMES[int(r[0])]] + [round(float(v) * s_, 1) for v in r[1:5]] for r in gts[p]]})
json.dump({'esikler': ESIK, 'ornekler': kayit}, open(f'{DEMO}/kutular.json', 'w'))
print('Demo:', [(r['dosya'], len(r['gercek']), len(r['tahmin'])) for r in kayit])
