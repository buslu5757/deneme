# Deney tabloları (otomatik üretildi)

Tüm değerler 4 VisA kategorisinin (candle, capsules, pcb1, macaroni2) ortalamasıdır, %. Varsayılan: WRN50 (timm), layer2+3, p=3, 1024-d, greedy coreset %10, k=1, 256→224 crop, 200 eğitim görüntüsü.

**Coreset oranı ve örnekleyici**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy %25 (n=1) | 98.0 | 99.0 | 26.9 | 95.4 | 98.0 | – | – | – | 39200 | 287.5 |
| greedy %10 (baseline) (n=1) | 97.8 | 99.0 | 26.8 | 95.2 | 97.8 | – | – | – | 15680 | 107.4 |
| greedy %5 (n=1) | 97.8 | 99.0 | 26.7 | 95.3 | 97.8 | – | – | – | 7840 | 22.1 |
| greedy %1 (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |
| greedy %0.1 (n=1) | 92.0 | 97.6 | 25.9 | 91.7 | 92.0 | – | – | – | 156 | 1.1 |
| random %25 (n=1) | 97.9 | 98.9 | 26.8 | 95.1 | 97.9 | – | – | – | 39200 | 267.4 |
| random %10 (n=1) | 96.8 | 98.8 | 26.1 | 94.9 | 96.8 | – | – | – | 15680 | 106.7 |
| random %1 (n=1) | 95.0 | 98.6 | 25.8 | 94.8 | 95.0 | – | – | – | 1568 | 4.8 |
| random %0.1 (n=1) | 88.8 | 97.6 | 23.3 | 91.6 | 88.8 | – | – | – | 156 | 1.0 |

**Skorlama: k (komşu ortalaması), Eq.7 yeniden ağırlıklandırma, görüntü skoru birleştirme (greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 |
|---|---|---|---|---|---|---|---|---|
| k=1, max (baseline) (n=1) | 97.8 | 99.0 | 26.8 | 95.2 | 97.8 | – | – | – |
| k=3 (n=1) | 97.8 | 99.1 | 26.9 | 95.3 | 97.8 | – | – | – |
| k=5 (n=1) | 97.7 | 99.1 | 27.0 | 95.5 | 97.7 | – | – | – |
| k=9 (n=1) | 97.2 | 99.1 | 26.9 | 95.6 | 97.2 | – | – | – |
| k=5, sqrt uzaklık (n=1) | 97.7 | 99.1 | 27.2 | 95.5 | 97.7 | – | – | – |
| Eq.7 reweight b=3 (n=1) | 98.1 | 99.0 | 26.8 | 95.2 | 98.1 | – | – | – |
| Eq.7 reweight b=9 (anomalib varsayılanı) (n=1) | 97.9 | 99.0 | 26.8 | 95.2 | 97.9 | – | – | – |
| görüntü skoru = top-10 yama ort. (n=1) | 98.3 | – | – | – | 98.3 | – | – | – |
| top-50 yama ort. (n=1) | 98.0 | – | – | – | 98.0 | – | – | – |
| tüm yamaların ortalaması (n=1) | 96.3 | – | – | – | 96.3 | – | – | – |

**Katman seçimi (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| layer2+3 (varsayılan) (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |

**Komşuluk (patch) boyutu p (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| p=3 (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |

**Öznitelik boyutu (target_embed_dimension, greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |

**Backbone ve çözünürlük (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| WRN50, 256→224 crop (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |

**Coreset projeksiyon boyutu ve tohum (greedy %1)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| proj 16 (n=1) | 97.3 | 98.9 | 28.0 | 94.7 | 97.3 | – | – | – | 1568 | 4.7 |
| proj 32 (n=1) | 96.9 | 98.8 | 26.5 | 94.9 | 96.9 | – | – | – | 1568 | 4.8 |
| proj 128 (varsayılan) (n=1) | 97.3 | 98.9 | 26.3 | 95.0 | 97.3 | – | – | – | 1568 | 5.1 |
| projeksiyon yok (1024) (n=1) | 97.8 | 99.0 | 26.8 | 94.7 | 97.8 | – | – | – | 1568 | 4.7 |
| seed 1 (n=1) | 97.1 | 98.8 | 26.8 | 94.3 | 97.1 | – | – | – | 1568 | 4.8 |

**Eğitim görüntü sayısı (n<5: coreset yok, n≥5: greedy %10)**

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|
| n=200 (tümü) (n=1) | 97.8 | 99.0 | 26.8 | 95.2 | 97.8 | – | – | – | 15680 | 107.4 |

**Gauss yumuşatma σ (greedy %10 haritası üzerinde, post-hoc)**

| σ | pix AUROC | pix AP | AUPRO |
|---|---|---|---|
| 0 | 98.92 | 27.20 | 95.23 |
| 1 | 98.93 | 27.20 | 95.23 |
| 2 | 98.96 | 27.14 | 95.23 |
| 4 | 99.03 | 26.81 | 95.21 |
| 6 | 99.08 | 26.16 | 95.16 |
| 8 | 99.09 | 25.39 | 95.18 |
| 12 | 99.03 | 23.33 | 95.15 |
