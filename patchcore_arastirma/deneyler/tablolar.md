# Deney tabloları (otomatik üretildi)

Tüm değerler 4 VisA kategorisinin (candle, capsules, pcb1, macaroni2) ortalamasıdır, %. Varsayılan: WRN50 (timm), layer2+3, p=3, 1024-d, greedy coreset %10, k=1, 256→224 crop, 200 eğitim görüntüsü.

**Coreset oranı ve örnekleyici**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy %25 | 85.0 | 98.2 | 45.4 | 85.9 | -0.2 | -0.7 | 98.0 | 76.7 | 95.0 | 70.2 | 39200 | 272.9 |
| greedy %10 (baseline) | 85.2 | 98.4 | 45.5 | 86.6 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | 71.5 | 15680 | 108.6 |
| greedy %5 | 85.4 | 98.3 | 45.8 | 86.6 | +0.2 | -0.1 | 97.8 | 77.2 | 95.0 | 71.5 | 7840 | 21.7 |
| greedy %1 | 85.9 | 97.4 | 45.3 | 83.1 | +0.7 | -3.5 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| greedy %0.1 | 80.6 | 93.0 | 39.9 | 63.8 | -4.6 | -22.8 | 92.0 | 71.0 | 88.1 | 71.3 | 156 | 1.0 |
| random %25 | 84.1 | 98.2 | 44.3 | 84.2 | -1.0 | -2.4 | 97.9 | 74.8 | 93.0 | 70.9 | 39200 | 265.0 |
| random %10 | 82.1 | 98.2 | 43.5 | 83.0 | -3.1 | -3.7 | 96.8 | 73.1 | 92.1 | 66.3 | 15680 | 106.3 |
| random %1 | 81.6 | 97.6 | 38.1 | 78.9 | -3.6 | -7.7 | 95.0 | 69.8 | 90.3 | 71.3 | 1568 | 4.7 |
| random %0.1 | 68.1 | 95.0 | 23.7 | 68.2 | -17.1 | -18.4 | 88.8 | 54.8 | 85.0 | 43.8 | 156 | 1.0 |

**Skorlama: k (komşu ortalaması), Eq.7 yeniden ağırlıklandırma, görüntü skoru birleştirme (greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 |
|---|---|---|---|---|---|---|---|---|---|---|
| k=1, max (baseline) | 85.2 | 98.4 | 45.5 | 86.6 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | 71.5 |
| k=3 | 85.5 | 98.7 | 45.5 | 87.5 | +0.4 | +0.9 | 97.8 | 77.3 | 95.2 | 71.9 |
| k=5 | 85.6 | 98.7 | 45.3 | 87.7 | +0.4 | +1.1 | 97.7 | 77.0 | 95.0 | 72.9 |
| k=9 | 85.4 | 98.7 | 44.9 | 87.7 | +0.2 | +1.1 | 97.2 | 76.1 | 94.5 | 73.7 |
| k=5, sqrt uzaklık | 85.6 | 98.7 | 45.3 | 87.7 | +0.4 | +1.0 | 97.7 | 76.9 | 95.0 | 72.7 |
| Eq.7 reweight b=3 | 84.1 | 98.4 | 45.5 | 86.6 | -1.0 | +0.0 | 98.1 | 75.4 | 92.8 | 70.2 |
| Eq.7 reweight b=9 (anomalib varsayılanı) | 85.2 | 98.4 | 45.5 | 86.6 | -0.0 | +0.0 | 97.9 | 76.9 | 94.4 | 71.5 |
| görüntü skoru = top-10 yama ort. | 84.3 | – | – | – | -0.8 | – | 98.3 | 74.3 | 95.2 | 69.5 |
| top-50 yama ort. | 83.5 | – | – | – | -1.7 | – | 98.0 | 72.6 | 96.3 | 67.0 |
| tüm yamaların ortalaması | 82.3 | – | – | – | -2.9 | – | 96.3 | 74.6 | 95.2 | 62.9 |

**Katman seçimi (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| layer1 (n=1) | 88.1 | 99.0 | 29.1 | 96.3 | -9.2 | +1.3 | 88.1 | – | – | – | 6272 | 70.6 |
| layer2 | 83.9 | 97.6 | 45.4 | 83.1 | -2.0 | +0.0 | 96.1 | 72.2 | 95.4 | 71.9 | 1568 | 4.8 |
| layer3 | 77.8 | 93.2 | 27.8 | 66.4 | -8.1 | -16.7 | 93.4 | 66.5 | 85.7 | 65.6 | 392 | 0.4 |
| layer1+2 (n=1) | 96.5 | 99.2 | 30.9 | 96.0 | -0.9 | +1.0 | 96.5 | – | – | – | 6272 | 72.2 |
| layer2+3 (varsayılan) | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| layer1+2+3 | 91.5 | 99.4 | 51.4 | 93.9 | +5.6 | +10.8 | 95.5 | 87.3 | 97.2 | 86.0 | 6272 | 75.7 |

**Komşuluk (patch) boyutu p (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 | 85.9 | 98.1 | 41.6 | 85.5 | +0.0 | +2.4 | 94.0 | 75.9 | 95.3 | 78.3 | 1568 | 4.8 |
| p=3 | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| p=5 | 78.1 | 94.3 | 38.3 | 73.2 | -7.8 | -9.9 | 97.6 | 67.5 | 89.6 | 57.7 | 1568 | 4.8 |
| p=7 (n=1) | 96.0 | 97.7 | 16.4 | 91.9 | -1.3 | -3.0 | 96.0 | – | – | – | 1568 | 4.8 |

**Öznitelik boyutu (target_embed_dimension, greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 84.6 | 97.0 | 40.8 | 80.3 | -1.2 | -2.8 | 96.3 | 73.9 | 94.2 | 74.1 | 1568 | 1.0 |
| 256 | 85.1 | 97.3 | 43.3 | 79.9 | -0.8 | -3.2 | 96.6 | 78.0 | 92.2 | 73.5 | 1568 | 1.6 |
| 512 | 84.3 | 97.2 | 45.0 | 81.2 | -1.5 | -1.9 | 97.0 | 71.4 | 92.8 | 76.0 | 1568 | 2.7 |
| 1024 | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |

**Backbone ve çözünürlük (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WRN50, 256→224 crop | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| ResNet18, 256→224 crop | 80.3 | 96.5 | 40.5 | 77.4 | -5.6 | -5.7 | 95.1 | 69.7 | 87.5 | 69.0 | 1568 | 4.6 |
| WRN50, 256 (crop yok) | 83.7 | 97.9 | 45.3 | 85.5 | -2.2 | +2.4 | 96.1 | 77.0 | 93.5 | 68.1 | 2048 | 7.4 |
| WRN50, 366→320 crop | 92.0 | 98.9 | 51.5 | 90.7 | +6.2 | +7.6 | 97.5 | 89.6 | 97.9 | 83.1 | 3200 | 19.5 |

**Coreset projeksiyon boyutu ve tohum (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proj 16 (n=1) | 97.3 | 98.9 | 28.0 | 94.7 | +0.0 | -0.3 | 97.3 | – | – | – | 1568 | 4.7 |
| proj 32 | 83.5 | 97.5 | 44.5 | 80.3 | -2.4 | -2.8 | 96.9 | 72.8 | 91.7 | 72.5 | 1568 | 4.7 |
| proj 128 (varsayılan) | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| projeksiyon yok (1024) | 85.0 | 97.3 | 45.4 | 82.1 | -0.9 | -1.0 | 97.8 | 76.0 | 94.0 | 72.2 | 1568 | 4.5 |
| seed 1 | 86.5 | 97.1 | 45.2 | 81.6 | +0.6 | -1.5 | 97.1 | 77.3 | 94.6 | 77.1 | 1568 | 4.7 |
| seed 2 | 85.7 | 97.7 | 45.3 | 83.3 | -0.1 | +0.2 | 97.4 | 76.2 | 95.1 | 74.3 | 1568 | 4.6 |

**Eğitim görüntü sayısı (n<5: coreset yok, n≥5: greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n=1 | 77.9 | 94.1 | 22.5 | 70.7 | -7.3 | -16.0 | 90.3 | 67.7 | 89.3 | 64.2 | 784 | 2.5 |
| n=2 | 74.3 | 94.7 | 30.2 | 70.1 | -10.8 | -16.5 | 91.2 | 72.5 | 88.5 | 45.1 | 1568 | 5.9 |
| n=5 | 79.3 | 96.5 | 36.9 | 77.0 | -5.9 | -9.6 | 92.7 | 70.4 | 88.5 | 65.4 | 392 | 1.6 |
| n=10 | 77.7 | 96.4 | 30.6 | 77.2 | -7.4 | -9.5 | 94.8 | 65.9 | 90.8 | 59.5 | 784 | 2.5 |
| n=25 | 80.6 | 97.7 | 41.3 | 82.0 | -4.5 | -4.6 | 95.0 | 71.1 | 92.4 | 64.1 | 1960 | 5.8 |
| n=50 | 83.2 | 98.3 | 44.1 | 85.0 | -1.9 | -1.7 | 97.3 | 70.5 | 93.1 | 72.0 | 3920 | 11.4 |
| n=100 | 83.6 | 98.1 | 44.8 | 85.3 | -1.6 | -1.4 | 97.8 | 73.1 | 94.3 | 69.1 | 7840 | 22.0 |
| n=200 (tümü) | 85.2 | 98.4 | 45.5 | 86.6 | +0.0 | +0.0 | 97.8 | 76.8 | 94.5 | 71.5 | 15680 | 108.6 |

**Gauss yumuşatma σ (greedy %10 haritası üzerinde, post-hoc)**

| σ | pix AUROC | pix AP | AUPRO |
|---|---|---|---|
| 0 | 98.23 | 45.33 | 86.50 |
| 1 | 98.26 | 45.40 | 86.57 |
| 2 | 98.31 | 45.49 | 86.68 |
| 4 | 98.38 | 45.50 | 86.63 |
| 6 | 98.35 | 45.15 | 86.05 |
| 8 | 98.24 | 44.47 | 85.16 |
| 12 | 97.82 | 42.10 | 82.82 |

**Tüm 12 VisA kategorisi — baseline (greedy %10) ve greedy %1**

| kategori | img AUROC %10 | pix AUROC %10 | pix AP %10 | AUPRO %10 | img AUROC %1 | pix AP %1 |
|---|---|---|---|---|---|---|
| candle | 97.8 | 99.0 | 26.8 | 95.2 | 97.3 | 26.3 |
| capsules | 76.8 | 98.5 | 69.0 | 77.5 | 77.7 | 68.2 |
| cashew | 95.7 | 98.3 | 57.6 | 92.1 | 96.0 | 57.4 |
| chewinggum | 99.1 | 99.0 | 64.5 | 85.9 | 98.7 | 64.5 |
| fryum | 95.1 | 93.2 | 34.2 | 81.5 | 92.9 | 33.6 |
| macaroni1 | 88.9 | 98.2 | 9.8 | 88.5 | 89.0 | 10.9 |
| macaroni2 | 71.5 | 96.4 | 4.0 | 83.2 | 73.9 | 4.3 |
| pcb1 | 94.5 | 99.6 | 82.1 | 90.6 | 94.6 | 82.3 |
| pcb2 | 92.8 | 98.0 | 18.5 | 84.8 | 92.6 | 18.0 |
| pcb3 | 92.8 | 98.5 | 33.6 | 82.4 | 94.4 | 32.5 |
| pcb4 | 99.0 | 97.9 | 42.3 | 85.2 | 99.0 | 39.7 |
| pipe_fryum | 99.3 | 98.8 | 56.1 | 94.8 | 99.2 | 55.9 |
| **ortalama** | **92.0** | **97.9** | **41.5** | **86.8** | **92.1** | **41.1** |

**Eğitim setine anomali karışması (kontaminasyon)** — img AUROC, kategoriler: candle, capsules, macaroni2, pcb1 (ortalama). "overlap": eğitime karıştırılan anomali görüntüleri test setinde de duruyor (aynı görüntü — en kötü durum); "no-overlap": karıştırılanlar test setinden çıkarıldı (benzer ama farklı anomaliler). %5 = eğitim setinin %5'i kadar anomali görüntüsü eklendi.

| örnekleyici | %0 | %5 overlap | %10 overlap | %5 no-overlap | %10 no-overlap | pix AUROC %10 overlap |
|---|---|---|---|---|---|---|
| greedy %10 | 85.2 | 76.0 | 67.2 | 84.3 | 83.4 | 75.9 |
| greedy %1 | 85.9 | 78.6 | 72.6 | 83.4 | 81.4 | 78.0 |
| random %10 | 82.1 | 81.4 | 80.1 | 82.2 | 81.4 | 94.1 |

**Test-zamanı kayma (drift) — banka temiz eğitimden (greedy %1), test görüntüleri bozuldu.** Kategoriler: ['candle', 'capsules', 'pcb1']. "Sadece normaller kaydı": bozulmuş normal vs temiz anomali. "FP oranı": temiz normal skorların 95. yüzdeliği eşik alınınca bozulmuş normallerin eşiği aşma oranı (temizde ~%5).

| bozulma | img AUROC | pix AUROC | img AUROC (sadece normaller kaydı) | FP oranı @temiz-95p |
|---|---|---|---|---|
| temiz | 89.8 | 98.3 | 89.8 | 5% |
| parlaklık ×0.8 | 90.0 | 98.1 | 90.3 | 5% |
| parlaklık ×1.2 | 88.9 | 98.0 | 79.7 | 27% |
| Gauss blur σ=1.5 | 65.1 | 93.6 | 29.7 | 100% |
| Gauss gürültü σ=10 | 77.1 | 93.5 | 53.0 | 65% |
| JPEG kalite 30 | 66.8 | 86.4 | 19.1 | 100% |
| rotasyon 5° | 88.2 | 97.1 | 81.3 | 14% |
| rotasyon 15° | 70.5 | 83.2 | 43.7 | 83% |
| öteleme 8 px | 88.1 | 93.1 | 83.1 | 26% |

**Eşik seçimi — sadece normal doğrulama görüntüleriyle (gerçek hayat) vs test etiketleriyle (makale).** Kategoriler: candle, capsules, macaroni2, pcb1; 160 eğitim + 40 normal doğrulama görüntüsü, greedy %1, 3 farklı bölme ortalaması. FPR: normal test görüntülerinin hatalı alarm oranı; kaçırma: anomalilerin kaçırılma oranı.

| eşik yöntemi | FPR | kaçırma | F1 |
|---|---|---|---|
| doğrulama maks. | 4.9% | 52.3% | 60.2 |
| doğrulama 99. yüzdelik | 5.1% | 49.9% | 62.6 |
| doğrulama 95. yüzdelik | 9.0% | 36.9% | 71.6 |
| doğrulama 90. yüzdelik | 12.6% | 32.8% | 73.6 |
| ortalama + 3·std | 3.6% | 52.9% | 60.1 |
| modifiye z-skor > 3.5 (medyan/MAD) | 3.8% | 49.4% | 62.0 |
| F1-optimal (test etiketleriyle — makalelerdeki "hile") | 45.0% | 7.9% | 81.7 |

Kategori bazında (doğrulama 95. yüzdelik / F1-optimal): candle: kaçırma 22% / 7%; capsules: kaçırma 48% / 3%; macaroni2: kaçırma 63% / 10%; pcb1: kaçırma 15% / 12%
