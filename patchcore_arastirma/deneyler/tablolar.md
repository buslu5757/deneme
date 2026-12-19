# Deney tabloları (otomatik üretildi)

Tüm değerler 4 VisA kategorisinin (candle, capsules, pcb1, macaroni2) ortalamasıdır, %. Varsayılan: WRN50 (timm), layer2+3, p=3, 1024-d, greedy coreset %10, k=1, 256→224 crop, 200 eğitim görüntüsü.

**Coreset oranı ve örnekleyici**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy %25 (n=3) | 89.9 | 99.0 | 59.3 | 87.2 | +0.2 | -0.5 | 98.0 | 76.7 | 95.0 | – | 39200 | 274.2 |
| greedy %10 (baseline) (n=3) | 89.7 | 99.0 | 59.3 | 87.8 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | – | 15680 | 106.8 |
| greedy %5 (n=3) | 90.0 | 99.0 | 59.5 | 87.6 | +0.3 | -0.2 | 97.8 | 77.2 | 95.0 | – | 7840 | 21.7 |
| greedy %1 (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.1 | -0.7 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |
| greedy %0.1 (n=3) | 83.7 | 96.9 | 52.6 | 68.7 | -6.1 | -19.1 | 92.0 | 71.0 | 88.1 | – | 156 | 1.1 |
| random %25 (n=3) | 88.6 | 98.7 | 57.9 | 85.5 | -1.2 | -2.3 | 97.9 | 74.8 | 93.0 | – | 39200 | 264.8 |
| random %10 (n=3) | 87.3 | 98.6 | 56.9 | 84.2 | -2.4 | -3.6 | 96.8 | 73.1 | 92.1 | – | 15680 | 105.2 |
| random %1 (n=3) | 85.0 | 98.1 | 49.9 | 80.0 | -4.7 | -7.8 | 95.0 | 69.8 | 90.3 | – | 1568 | 4.7 |
| random %0.1 (n=3) | 76.2 | 96.1 | 31.5 | 71.4 | -13.5 | -16.4 | 88.8 | 54.8 | 85.0 | – | 156 | 1.0 |

**Skorlama: k (komşu ortalaması), Eq.7 yeniden ağırlıklandırma, görüntü skoru birleştirme (greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 |
|---|---|---|---|---|---|---|---|---|---|---|
| k=1, max (baseline) (n=3) | 89.7 | 99.0 | 59.3 | 87.8 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | – |
| k=3 (n=3) | 90.1 | 99.1 | 59.2 | 88.2 | +0.4 | +0.4 | 97.8 | 77.3 | 95.2 | – |
| k=5 (n=3) | 89.9 | 99.1 | 58.9 | 88.0 | +0.1 | +0.3 | 97.7 | 77.0 | 95.0 | – |
| k=9 (n=3) | 89.3 | 99.1 | 58.3 | 87.8 | -0.4 | +0.0 | 97.2 | 76.1 | 94.5 | – |
| k=5, sqrt uzaklık (n=3) | 89.9 | 99.1 | 58.9 | 88.0 | +0.2 | +0.3 | 97.7 | 76.9 | 95.0 | – |
| Eq.7 reweight b=3 (n=3) | 88.8 | 99.0 | 59.3 | 87.8 | -0.9 | +0.0 | 98.1 | 75.4 | 92.8 | – |
| Eq.7 reweight b=9 (anomalib varsayılanı) (n=3) | 89.7 | 99.0 | 59.3 | 87.8 | +0.0 | +0.0 | 97.9 | 76.9 | 94.4 | – |
| görüntü skoru = top-10 yama ort. (n=3) | 89.3 | – | – | – | -0.5 | – | 98.3 | 74.3 | 95.2 | – |
| top-50 yama ort. (n=3) | 89.0 | – | – | – | -0.7 | – | 98.0 | 72.6 | 96.3 | – |
| tüm yamaların ortalaması (n=3) | 88.7 | – | – | – | -1.0 | – | 96.3 | 74.6 | 95.2 | – |

**Katman seçimi (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| layer1 (n=1) | 88.1 | 99.0 | 29.1 | 96.3 | -9.2 | +1.3 | 88.1 | – | – | – | 6272 | 70.6 |
| layer2 (n=3) | 87.9 | 98.8 | 58.9 | 85.9 | -2.0 | -1.2 | 96.1 | 72.2 | 95.4 | – | 1568 | 4.9 |
| layer3 (n=3) | 81.9 | 95.3 | 36.7 | 65.3 | -8.0 | -21.8 | 93.4 | 66.5 | 85.7 | – | 392 | 0.4 |
| layer1+2 (n=1) | 96.5 | 99.2 | 30.9 | 96.0 | -0.9 | +1.0 | 96.5 | – | – | – | 6272 | 72.2 |
| layer2+3 (varsayılan) (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |
| layer1+2+3 (n=2) | 91.4 | 99.5 | 54.7 | 94.5 | +3.9 | +7.8 | 95.5 | 87.3 | – | – | 6272 | 74.0 |

**Komşuluk (patch) boyutu p (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 (n=2) | 85.0 | 98.5 | 47.9 | 90.1 | -2.5 | +3.4 | 94.0 | 75.9 | – | – | 1568 | 4.6 |
| p=3 (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |
| p=5 (n=2) | 82.5 | 97.1 | 34.7 | 76.2 | -5.0 | -10.5 | 97.6 | 67.5 | – | – | 1568 | 4.7 |
| p=7 (n=1) | 96.0 | 97.7 | 16.4 | 91.9 | -1.3 | -3.0 | 96.0 | – | – | – | 1568 | 4.8 |

**Öznitelik boyutu (target_embed_dimension, greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 (n=2) | 85.1 | 97.9 | 41.7 | 83.4 | -2.4 | -3.3 | 96.3 | 73.9 | – | – | 1568 | 1.1 |
| 256 (n=2) | 87.3 | 98.1 | 45.9 | 81.7 | -0.2 | -5.0 | 96.6 | 78.0 | – | – | 1568 | 1.5 |
| 512 (n=2) | 84.2 | 98.5 | 47.3 | 83.6 | -3.3 | -3.1 | 97.0 | 71.4 | – | – | 1568 | 2.7 |
| 1024 (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |

**Backbone ve çözünürlük (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WRN50, 256→224 crop (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |
| ResNet18, 256→224 crop (n=2) | 82.4 | 97.3 | 38.9 | 76.4 | -5.1 | -10.3 | 95.1 | 69.7 | – | – | 1568 | 4.6 |
| WRN50, 256 (crop yok) (n=2) | 86.6 | 98.8 | 47.2 | 87.2 | -0.9 | +0.5 | 96.1 | 77.0 | – | – | 2048 | 7.3 |
| WRN50, 366→320 crop (n=2) | 93.5 | 99.3 | 55.4 | 94.6 | +6.1 | +7.8 | 97.5 | 89.6 | – | – | 3200 | 20.1 |

**Coreset projeksiyon boyutu ve tohum (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proj 16 (n=1) | 97.3 | 98.9 | 28.0 | 94.7 | +0.0 | -0.3 | 97.3 | – | – | – | 1568 | 4.7 |
| proj 32 (n=3) | 87.1 | 98.6 | 57.8 | 82.1 | -2.7 | -5.0 | 96.9 | 72.8 | 91.7 | – | 1568 | 4.6 |
| proj 128 (varsayılan) (n=3) | 89.8 | 98.7 | 59.0 | 87.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | – | 1568 | 4.7 |
| projeksiyon yok (1024) (n=3) | 89.3 | 98.7 | 59.0 | 85.4 | -0.6 | -1.7 | 97.8 | 76.0 | 94.0 | – | 1568 | 4.6 |
| seed 1 (n=3) | 89.6 | 98.7 | 58.9 | 84.8 | -0.2 | -2.3 | 97.1 | 77.3 | 94.6 | – | 1568 | 4.7 |
| seed 2 (n=3) | 89.6 | 98.8 | 58.8 | 85.6 | -0.3 | -1.5 | 97.4 | 76.2 | 95.1 | – | 1568 | 4.6 |

**Eğitim görüntü sayısı (n<5: coreset yok, n≥5: greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n=1 (n=2) | 79.0 | 95.9 | 29.5 | 75.3 | -8.3 | -11.1 | 90.3 | 67.7 | – | – | 784 | 2.5 |
| n=2 (n=2) | 81.9 | 97.2 | 35.9 | 76.3 | -5.4 | -10.0 | 91.2 | 72.5 | – | – | 1568 | 4.8 |
| n=5 (n=2) | 81.6 | 97.2 | 33.5 | 77.0 | -5.8 | -9.4 | 92.7 | 70.4 | – | – | 392 | 1.5 |
| n=10 (n=2) | 80.3 | 97.8 | 38.5 | 81.7 | -7.0 | -4.7 | 94.8 | 65.9 | – | – | 784 | 2.5 |
| n=25 (n=2) | 83.0 | 98.3 | 40.9 | 84.3 | -4.3 | -2.1 | 95.0 | 71.1 | – | – | 1960 | 5.7 |
| n=50 (n=2) | 83.9 | 98.6 | 45.3 | 86.0 | -3.4 | -0.4 | 97.3 | 70.5 | – | – | 3920 | 11.0 |
| n=100 (n=2) | 85.5 | 98.7 | 46.9 | 86.2 | -1.8 | -0.1 | 97.8 | 73.1 | – | – | 7840 | 21.8 |
| n=200 (tümü) (n=3) | 89.7 | 99.0 | 59.3 | 87.8 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | – | 15680 | 106.8 |

**Gauss yumuşatma σ (greedy %10 haritası üzerinde, post-hoc)**

| σ | pix AUROC | pix AP | AUPRO |
|---|---|---|---|
| 0 | 98.86 | 58.71 | 87.73 |
| 1 | 98.88 | 58.81 | 87.79 |
| 2 | 98.93 | 59.01 | 87.88 |
| 4 | 99.03 | 59.32 | 87.77 |
| 6 | 99.08 | 59.20 | 87.25 |
| 8 | 99.08 | 58.59 | 86.52 |
| 12 | 98.95 | 55.82 | 84.65 |

**Eğitim setine anomali karışması (kontaminasyon)** — img AUROC, kategoriler: candle (ortalama). "overlap": eğitime karıştırılan anomali görüntüleri test setinde de duruyor (aynı görüntü — en kötü durum); "no-overlap": karıştırılanlar test setinden çıkarıldı (benzer ama farklı anomaliler). %5 = eğitim setinin %5'i kadar anomali görüntüsü eklendi.

| örnekleyici | %0 | %5 overlap | %10 overlap | %5 no-overlap | %10 no-overlap | pix AUROC %10 overlap |
|---|---|---|---|---|---|---|
| greedy %10 | 97.8 | 88.4 | – | 98.1 | – | – |
| greedy %1 | 97.3 | 91.5 | – | 97.5 | – | – |
| random %10 | 96.8 | 96.2 | – | 96.6 | – | – |
