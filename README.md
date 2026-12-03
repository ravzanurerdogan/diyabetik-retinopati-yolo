# Fundus Görüntülerinde YOLO ile Diyabetik Retinopati Lezyon Tespitinde Ön İşleme ve Parçalara Bölme Yaklaşımlarının Etkisi

**Ders:** MYAZ351 Sayısal Görüntü İşleme · **Öğrenci:** Ravzanur Erdoğan (211118085) · Samsun Üniversitesi, Yazılım Mühendisliği

Bu çalışma bir **karar destek ve eğitim deneyidir**; tanı koymaz. Yalnızca halka açık veri kullanılır.

## Amaç
YOLO ile fundus görüntülerinde lezyon tespiti zordur (düşük kontrast, çok küçük lezyonlar, az örnek). Bu projede iki iyileştirme baseline'a göre **tek tek ve kontrollü** ölçülür:
1. Yeşil kanal + görüş alanı maskesi + CLAHE ön işlemesi
2. Görüntüyü orijinal çözünürlükte parçalara bölerek eğitim ve çıkarım

## Veri
[DDR veri kümesi](https://github.com/nkicsl/DDR-dataset) (lezyon tespiti bölmesi, resmî ayrım): **383 eğitim / 149 doğrulama / 225 test** görüntüsü. Sınıflar: mikroanevrizma (ma), kanama (he), sert eksuda (ex), yumuşak eksuda (se). Veri kümesi bu depoda **yer almaz** (lisansı CC BY-NC-SA 4.0); indirme bağlantısı yukarıdadır.
Lezyon kutuları görüntü alanının yaklaşık on binde biri kadardır; bu nedenle varsayılan giriş boyutunda çok küçük kalırlar.

Atıf: Li T., Gao Y., Wang K., Guo S., Liu H., Kang H., "Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening", *Information Sciences*, 501, 511–522, 2019.

## Yöntem (tüm deneylerde aynı)
YOLOv8s, 1024 px, AdamW (lr 0,001), batch 8, tek tohum (0). Parçalama: 1024×1024 parça, 128 px örtüşme, lezyonsuz parçaların %15'i tutulur; parça tahminleri sınıf bazlı NMS (IoU 0,5) ile birleştirilir.

## Sonuçlar
**Ultralytics değerlendirmesi (tam görüntü, mAP50):**

| Yapılandırma | test | doğrulama |
|---|---|---|
| Baseline (100 epoch) | 0,144 | 0,293 |
| Yeşil kanal + CLAHE (100 epoch) | 0,136 | 0,270 |

**Aynı değerlendiriciyle, 225 tam test görüntüsünde (AP50):**

| Yapılandırma | mAP50 | ma | he | ex | se |
|---|---|---|---|---|---|
| A: baseline, tam görüntü | 0,149 | 0,045 | 0,173 | 0,191 | 0,185 |
| B: baseline, yalnızca çıkarımda parçalama | 0,084 | 0,023 | 0,113 | 0,141 | 0,060 |
| C: parçalarla eğitim (30 epoch) + parçalı çıkarım | **0,192** | **0,126** | 0,161 | 0,239 | 0,242 |

Ayrıntılar `results/` klasöründedir (sınıf bazlı AP50, recall, kaçırılan lezyon oranı).

## Sınırlılıklar
- Tek tohum ve küçük test kümesi (225 görüntü; yumuşak eksuda için 214 kutu): küçük farklar yorumlanamaz.
- Parçalama aynı zamanda ağa daha yüksek etkin çözünürlük verir; kazancın nedeni (parçalama / çözünürlük) ayrıştırılmamıştır.
- Eğitim bütçeleri eşit değil (baseline 100, parçalama 30 epoch).
- Yeşil kanal tek kanala indirgendiği için renk bilgisi kaybolmuştur (CLAHE sonucunu etkilemiş olabilir).
- Hasta kimliği bilgisi olmadığından resmî bölme kullanılmıştır.

## Yeniden üretim
```bash
pip install -r requirements.txt
python src/prepare_data.py --parts_dir <DDR_zip_parcalari> --out ddr_yolo
python src/train.py --data ddr_yolo/data.yaml --name baseline_v8s --epochs 100
python src/preprocess_green_clahe.py --src ddr_yolo --dst ddr_yolo_clahe
python src/train.py --data ddr_yolo_clahe/data.yaml --name green_clahe_v8s --epochs 100
python src/make_tiles.py --src ddr_yolo --dst ddr_yolo_tiles
python src/train.py --data ddr_yolo_tiles/data.yaml --name tiling_v8s --epochs 30 --no_eval
python src/eval_ablation.py --data ddr_yolo --base runs/baseline_v8s/weights/best.pt --tile runs/tiling_v8s/weights/best.pt
```
Çalışmalar Google Colab (T4 GPU) üzerinde yapılmıştır; kodlar bu betiklerin notebook hücresi hâlleriyle çalıştırılmıştır.

## Klasörler
`src/` kod · `results/` sonuç dosyaları · `figures/` örnek görseller · `models/` eğitilmiş ağırlıklar (varsa)
