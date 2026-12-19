# ---- Ön işleme (eğitimde ve çıkarımda AYNI fonksiyon kullanılmalı) ----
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
