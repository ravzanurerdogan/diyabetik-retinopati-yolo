# Fundus Görüntülerinde YOLO ile Diyabetik Retinopati Lezyon Tespitinde Ön İşleme ve Parçalara Bölme Yaklaşımlarının Etkisi

**Ders:** MYAZ351 Sayısal Görüntü İşleme · **Öğrenci:** Ravzanur Erdoğan (211118085) · Samsun Üniversitesi, Yazılım Mühendisliği

Bu çalışma bir **karar destek ve eğitim deneyidir**; tanı koymaz. Yalnızca halka açık veri kullanılır.

## Sonuç özeti

DDR test kümesinde (225 görüntü, AP50):

| Yapılandırma | mAP50 | Mikroanevrizma | Kanama | Sert eksuda | Yumuşak eksuda |
|---|---|---|---|---|---|
| Baseline (tam görüntü) | 0,149 | 0,045 | 0,173 | 0,191 | 0,185 |
| Parçalarla eğitilmiş tek model | 0,192 | 0,126 | 0,161 | 0,239 | 0,242 |
| Model topluluğu + sınıfa göre yönlendirme | 0,224 | 0,146 | 0,203 | 0,288 | 0,258 |
| **Nihai: + koordinat düzeltmeli ayna TTA** | **0,245** | **0,186** | 0,207 | **0,332** | 0,255 |

- Baseline'a göre **+%64**; mikroanevrizmada yaklaşık **4 kat**.
- Nihai modelin seçilen eşikte kesinliği: mikroanevrizma %35, kanama %51, sert eksuda %58, yumuşak eksuda %31.
- Literatürde aynı DDR test kümesinde bildirilen değerler: YOLOv5 0,154; YOLO tabanlı segmentasyon 0,174 (ayarlar farklı olduğundan karşılaştırma sınırlıdır).
- Küçük DR lezyonları için önerilen **merkez odaklı ölçütle** (tahmin, gerçek kutunun merkezini içermeli ve IoU > 0,1; arXiv 1911.08588) nihai model 0,328 alır. Ana sonuç resmî ölçüttür (IoU ≥ 0,5).

Tüm sayılar: [`results/sonuclar.json`](results/sonuclar.json).

## Veri
[DDR veri kümesi](https://github.com/nkicsl/DDR-dataset), lezyon tespiti bölmesi, resmî ayrım: **383 eğitim / 149 doğrulama / 225 test**. Sınıflar: mikroanevrizma (ma), kanama (he), sert eksuda (ex), yumuşak eksuda (se). Lezyonların çoğu 16 pikselden küçüktür. Veri kümesi depoda **yer almaz** (CC BY-NC-SA 4.0).

Ek deneyde [IDRiD](https://idrid.grand-challenge.org/) segmentasyon bölümünün 81 görüntüsü eğitime eklendi (CC BY 4.0).

Atıflar: Li T. ve ark., *Information Sciences* 501, 511–522, 2019 (DDR). Porwal P. ve ark., *Data* 3(3), 25, 2018 (IDRiD).

## Yöntem

- **Model:** YOLOv8s, 1024 px, AdamW (lr 0,001), batch 8, 30 epoch.
- **Parçalama:** Görüntü orijinal çözünürlükte 1024×1024 parçalara bölünür (128 px örtüşme); lezyonsuz parçaların %15'i tutulur; parça tahminleri sınıf bazlı NMS ile birleştirilir.
- **Topluluk:** 10 modelin tahminleri ağırlıklı kutu birleştirme (WBF) ile toplanır. Mikroanevrizma kutuları mikroanevrizma uzmanı modellerden, diğerleri dört sınıflı modellerden alınır (sınıfa göre yönlendirme).
- **Koordinat düzeltmeli ayna TTA:** Her model görüntünün yatay aynasına da bakar; aynalı kutular geri çevrilip x yönünde 5 piksel düzeltilir (değer doğrulamada seçildi).
- **Değerlendirme:** Kendi değerlendiricimiz, tam görüntü, AP50 (101 nokta). Tüm seçimler (model, eşik, düzeltme) yalnızca **doğrulama** kümesinde yapıldı. Test kümesi üç kez kullanıldı (9, 12 ve 14 Aralık 2026); her kullanım önceden belirlenmiş kurala bağlandı (doğrulamada en az +0,01 artış).

## Deney günlüğü (doğrulama, 149 görüntü, mAP50)

| Deney | Değişen | Sonuç | Karar |
|---|---|---|---|
| Baseline | tam görüntü | 0,307 | – |
| C30, R4, R5 | parçalama, 3 tohum | 0,362 / 0,347 / 0,359 | parçalama ≥ +0,04; tohum farkı ~0,015 |
| R1 | 100 epoch | 0,344–0,355 | ~55. epochtan sonra ezber |
| R3 | renkli CLAHE | 0,354 | etkisiz |
| R6 | YOLOv8m | 0,353 | etkisiz |
| R7, R9 | P2 başlığı | 0,366 / 0,353 | gürültü düzeyi |
| R8 | 640 px parça | 0,330 | zararlı |
| R10, R11 | mikroanevrizma uzmanı | ma 0,246 / 0,201 | yönlendirmede kullanıldı |
| R12 | +1000 sözde etiketli görüntü | 0,344 | zararlı |
| R13 | histogram eşleme | 0,282 | zararlı |
| R14, R15 | top-hat kanalı | 0,360 / 0,349 | etkisiz |
| R16 | +81 IDRiD görüntüsü | 0,350 | etkisiz |
| Topluluk (WBF) + yönlendirme | 7+3 model | 0,409 | NMS'ten (0,37) belirgin iyi |
| Görüş alanı / optik disk / damar maskeleri | son işleme | ≤ 0,409 | etkisiz |
| Ayna TTA, düzeltmesiz | geometrik dönüşüm | 0,392 | zararlı |
| **Ayna TTA, x+5 px düzeltmeli** | geometrik dönüşüm | **0,445** | **nihai** |

## Etiket analizi: neden düzeltme gerekti?

DDR'de aynı görüntülerin hem piksel maskesi hem XML kutusu vardır. Maskeden bağlı bileşen analiziyle üretilen kutular XML kutularıyla karşılaştırıldı ([`results/etiket_analizi.json`](results/etiket_analizi.json)):

- XML kutuları maskelere göre eğitim, doğrulama ve testte **sistematik olarak +1 piksel sağa ve aşağı kaymış**; boyutları aynı.
- **Eğitim** XML'lerinde her kutu iki kez yazılmış (sert eksudada bazen üç kez); doğrulama ve testte kopya yok.

Model bu kaymayı öğrendiği için görüntü aynalandığında kayma ters yöne döner; birkaç piksellik lezyonlarda bu, eşleşmeyi bozar. Düzeltme taraması (doğrulama): 0 px 0,392 → **5 px 0,445**. Testte ayna TTA'nın katkısı +0,018 (0,227 → 0,245).

## Hata analizi (nihai model, test)

[`results/hata_analizi_nihai.txt`](results/hata_analizi_nihai.txt): sınıf başına doğru / kaçırılan / yanlış alarm, yanlış alarm türleri (arka plan, konum hatası, sınıf karışıklığı), lezyon boyutuna göre yakalama oranı. Model bulduğu lezyonlarda çoğunlukla haklı, ama en küçük lezyonları kaçırıyor (8 pikselden küçük mikroanevrizmaların %12'si yakalanıyor). Mikroanevrizma yanlış alarmlarının %65'i kanamayla karışıklıktan geliyor.

## Klasörler

- `kaggle/`: Deneylerin Kaggle'da çalıştırılan tek hücrelik sürümleri, çalıştırılma sırasıyla. Her dosyanın başında amacı, gerekli girdiler ve çıktılar yazar. `01_parcali_egitim_kaggle.py` tüm eğitim deneylerini (R1–R16) içerir; `DENEY` değişkeniyle seçilir. `onisle_ortak.py` eğitim ve çıkarımda ortak ön işleme kodudur.
- `src/`: İlk aşamanın (Colab) betikleri: veri hazırlama, ön işleme, parçalama, eğitim, değerlendirme ve eğitimsiz kontrast analizi (CNR).
- `results/`: Sonuç dosyaları.
- `figures/`: Ön işleme, maske ve IDRiD dönüşüm görselleri.

## Sınırlılıklar

- Etiketli veri az (383 eğitim görüntüsü) ve etiketler tutarsız (kayma, kopyalar, etiketlenmemiş olası lezyonlar).
- Test kümesi üç kez kullanıldı; doğrulamada seçilen 5 piksellik düzeltme testte daha küçük artış verdi (+0,036 yerine +0,021).
- Doğrulama kümesi testten “hafif” (görüntü başına daha az lezyon); doğrulama sonuçları test sonuçlarından yüksektir.
- Tek eğitimler arasında ~0,015 değişkenlik var; bu düzeyin altındaki farklar yorumlanmadı.
- Hasta kimliği bilgisi olmadığından resmî bölme kullanıldı.
