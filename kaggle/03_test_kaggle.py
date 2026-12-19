# ===== KAGGLE: TEST DEĞERLENDİRMESİ (tek sefer) — tek hücre =====
# Yapılandırma DONDURULDU (9 Aralık, doğrulamaya göre): 5 modelin WBF topluluğu (C30, R3, R4, R5, R6).
# Bu hücre:
#   1) Doğrulamada her sınıf için F1'i en yüksek yapan güven eşiğini SEÇER (kaçırılan oran tablosu için).
#   2) Test kümesinde (225 görüntü) A baseline, C30 tek model ve 5'li topluluğu AYNI değerlendiriciyle ölçer.
#      Eşikler testte yeniden seçilmez, doğrulamadan alınır.
# Bu hücreyi sonuçlara bakıp ayar değiştirerek TEKRAR ÇALIŞTIRMA: test kümesinin değeri tek kullanımda.
# Hazırlık (Add Input): veri + C30.pt + R3, R4, R5, R6 not defteri çıktıları
#   + (isteğe bağlı) baseline.pt: ana Drive ddr_runs/baseline_v8s/weights/best.pt → adını baseline.pt yap, küçük veri kümesi olarak yükle.
#     Yoksa A baseline satırı atlanır; önceki ölçüm (0,149) raporda kullanılır.
# Ayarlar: GPU, Internet = On.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'ultralytics', 'sympy', 'ensemble-boxes'], check=True)
import os, glob, json, time
import cv2, numpy as np
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import xml.etree.ElementTree as ET, shutil
SRC = '/kaggle/working/ddr_yolo'
OUT = '/kaggle/working/test_sonuc'; os.makedirs(OUT, exist_ok=True)
T, OVERLAP = 1024, 128; S = T - OVERLAP
NAMES = ['ma', 'he', 'ex', 'se']
trapz = getattr(np, 'trapezoid', None) or np.trapz

def bul(*desenler):
    for d in desenler:
        h = sorted(glob.glob(f'/kaggle/input/**/{d}', recursive=True))
        if h: return h[0]
    return None
UYELER = ['C30', 'R3', 'R4', 'R5', 'R6']                          # DONDURULMUŞ topluluk
ONI = {'C30': 'yok', 'R3': 'lab_clahe', 'R4': 'yok', 'R5': 'yok', 'R6': 'yok'}
yollar = {'C30': bul('C30.pt', 'tiling_v8s/weights/best.pt'),
          'R3': bul('tiling_R3/weights/best.pt'), 'R4': bul('tiling_R4/weights/best.pt'),
          'R5': bul('tiling_R5/weights/best.pt'), 'R6': bul('tiling_R6/weights/best.pt')}
BASE = bul('baseline.pt', 'baseline_v8s/weights/best.pt')
for m, y in {**yollar, 'baseline': BASE}.items(): print(f'{m}: {y or "BULUNAMADI"}')
assert all(yollar.values()), 'Topluluk üyelerinden biri eksik: Add Input ile ekle (yapılandırma 5 modelle donduruldu).'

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

def hazirla(split):
    imgs = sorted(glob.glob(f'{SRC}/images/{split}/*.jpg'))
    boyut = {p: cv2.imread(p).shape[:2] for p in imgs}
    return imgs, boyut, {p: kutular(p, *boyut[p]) for p in imgs}

# ---- 1) DOĞRULAMA: eşik seçimi ----
v_imgs, v_boyut, v_gts = hazirla('val')
t0 = time.time(); v_ham = {m: tahmin_ham(yollar[m], v_imgs, ONI[m]) for m in UYELER}
v_top = degerlendir(wbf(v_ham, UYELER, v_imgs, v_boyut), v_gts)
v_c30 = degerlendir({p: nms(v_ham['C30'][p]) for p in v_imgs}, v_gts)
ESIK_TOP = {n: v_top[n]['f1_esik'] for n in NAMES}; ESIK_C30 = {n: v_c30[n]['f1_esik'] for n in NAMES}
print(f'Doğrulama: topluluk mAP50 = {v_top["mAP50"]} (beklenen ~0,401), C30 = {v_c30["mAP50"]} (beklenen 0,362) | {(time.time()-t0)/60:.1f} dk')
print('Seçilen eşikler (topluluk):', ESIK_TOP, '| (C30):', ESIK_C30)

# ---- 2) TEST: tek sefer ----
t_imgs, t_boyut, t_gts = hazirla('test')
print('Test görüntü sayısı:', len(t_imgs))
t0 = time.time(); t_ham = {m: tahmin_ham(yollar[m], t_imgs, ONI[m]) for m in UYELER}
sonuc = {}
if BASE:
    b_ham = tahmin_ham(BASE, t_imgs, 'yok', parcali=False)
    sonuc['A_baseline_tam'] = degerlendir(b_ham, t_gts, esikler={n: 0.25 for n in NAMES})
sonuc['C30_tek_parcali'] = degerlendir({p: nms(t_ham['C30'][p]) for p in t_imgs}, t_gts, esikler=ESIK_C30)
t_top = wbf(t_ham, UYELER, t_imgs, t_boyut)
sonuc['WBF_5model'] = degerlendir(t_top, t_gts, esikler=ESIK_TOP)
print(f'Test tahmin + değerlendirme: {(time.time()-t0)/60:.1f} dk')

json.dump({'dogrulama': {'WBF_5model': v_top, 'C30': v_c30}, 'test': sonuc,
           'esikler': {'WBF_5model': ESIK_TOP, 'C30': ESIK_C30}}, open(f'{OUT}/test_sonuc.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/test_tahmin_WBF_5model.npz', **{os.path.basename(p): v for p, v in t_top.items()})  # görseller/hata analizi için

print(f"\nTEST (225 tam görüntü, AP50) — {OUT}/test_sonuc.json")
print(f"{'yapılandırma':18s} {'mAP50':>6s} " + ' '.join(f'{n:>6s}' for n in NAMES) + '   kaçırılan% @0,25 | @seçilen eşik (ma/he/ex/se)')
for k, v in sonuc.items():
    print(f"{k:18s} {v['mAP50']:6.3f} " + ' '.join(f"{v[n]['AP50']:6.3f}" for n in NAMES) + '   ' +
          '/'.join(f"{100*v[n]['kacirilan@0.25']:.0f}" for n in NAMES) + ' | ' +
          '/'.join(f"{100*v[n]['kacirilan@esik']:.0f}" for n in NAMES))
print('\nSeçilen eşikte kesinlik (precision) %:')
for k, v in sonuc.items():
    print(f"{k:18s} " + '/'.join(f"{100*v[n]['precision@esik']:.0f}" for n in NAMES))
