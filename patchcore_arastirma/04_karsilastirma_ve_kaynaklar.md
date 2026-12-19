# PatchCore'un yeri: diğer yöntemlerle karşılaştırma + faydalı kaynaklar

## 1. Benchmark karşılaştırması (yayınlanmış sayılar)

> Sayılar farklı makalelerden geliyor. Çözünürlük, crop ve backbone ağırlığı her makalede farklı; aynı yöntem için ±1–3 puan oynama normal (bkz. `01_literatur...md` §2.1).

### 1.1 Klasik ayar: her sınıfa ayrı model (Dinomaly, CVPR 2025, Tablo 2)

| Yöntem | MVTec I-AUROC | MVTec P-AUROC | MVTec AUPRO | VisA I-AUROC | VisA P-AUROC | VisA AUPRO | Real-IAD I-AUROC | Real-IAD AUPRO |
|---|---|---|---|---|---|---|---|---|
| **PatchCore** | 99.1 | 98.1 | 93.5 | 94.7 | 98.5 | 91.8 | 89.4 | 91.5 |
| RD4AD | 98.5 | 97.8 | 93.9 | 96.0 | 90.1 | 70.9 | 87.1 | 93.8 |
| SimpleNet | 99.6 | 98.1 | 90.0 | 97.1 | 98.2 | 90.7 | 88.5 | 84.6 |
| Dinomaly (sınıf başına) | 99.7 | 99.9 | 95.0 | 98.9 | 98.9 | 95.1 | 92.0 | 95.1 |
| Dinomaly (tek model, tüm sınıflar) | 99.6 | 98.4 | 94.8 | 98.7 | 98.7 | 94.5 | 89.3 | 93.9 |

Yorum:
- MVTec AD'de herkes ~99. Bu veri seti artık ayırt etmiyor.
- VisA'da PatchCore'un görüntü AUROC'u (94.7) SimpleNet ve Dinomaly'nin 2–4 puan gerisinde.
- PatchCore'un piksel AUROC ve AUPRO değerleri hâlâ rekabetçi.
- Bizim deneylerimizde de aynı tablo var (`02_kendi_deneylerim.md`): görüntü seviyesinde zorlanan kategoriler (capsules, macaroni2) var, piksel AUROC ise her yerde ~98–99.

### 1.2 Tek model ile çok sınıf (ADer benchmark'ı, Zhang vd. 2024, arXiv 2406.03262)

ADer, 15+ yöntemi aynı kodla ve aynı metriklerle ölçen bir kütüphane. PatchCore burada bütün sınıfların öznitelikleri tek bir bellek bankasına konarak çalıştırılmış.

| Veri seti | PatchCore I-AUROC | PatchCore P-AUROC | PatchCore AUPRO | Not |
|---|---|---|---|---|
| MVTec AD | 98.8 | 98.3 | 94.2 | en iyi gruptan |
| BTAD | 94.4 | 97.5 | 76.0 | RD ile berabere en iyi |
| MPDD | 94.6 | 98.9 | 95.7 | en iyi |
| MVTec 3D (sadece RGB) | 84.1 | 76.5 | 63.8 | |
| MVTec LOCO | 80.5 | – | – | mantıksal anomalilerde zayıf |
| MAD-Real | 59.7 | 95.4 | 85.5 | poz değişen nesneler, hepsi zayıf |
| Real-IAD (150k görüntü) | **OOM** | | | bellek bankası sığmadı |

ADer'in kendi yorumu: "PatchCore küçük veri setlerinde istisnai derecede iyi. Büyük veri setlerinde bellek ve test süresi yüzünden kısıtlı."

Önemli: bu tabloda PatchCore'un test süresi, eğitilen yöntemlerden yaklaşık 1000 kat uzun raporlanmış. Sebep büyük ve birleşik bir banka üzerinde tam (exact) kNN araması.
→ **Pratik çıkarım:** çok sınıflı ya da büyük veride sınıf başına ayrı banka tut ve oranı küçült (%1). Hatta ivf/hnsw gibi yaklaşık bir faiss indeksi kullan.

### 1.3 Hız / gecikme (EfficientAD makalesi, aynı GPU)

| Yöntem | MVTec AD I-AUROC | VisA I-AUROC | LOCO I-AUROC | Gecikme (ms) | Throughput (img/s) |
|---|---|---|---|---|---|
| PatchCore (WRN101, %1, 224px) | 98.7 | 94.3 | 80.3 | 32 | 76 |
| PatchCore Ensemble (320px) | 99.3 | 97.7 | 79.4 | 148 | – |
| SimpleNet | 98.2 | 87.9 | 77.6 | – | – |
| EfficientAD-S | 98.8 | 97.5 | 90.0 | 2.2 | 614 |
| EfficientAD-M | 99.1 | 98.1 | 90.7 | 4.5 | 269 |

(Ayrıntı: `01_literatur...md` §5.4. Not: EfficientAD'de PatchCore center-crop *kapalı* koşturulmuş.)

⚠️ **Tekrarlanabilirlik uyarısı:** SimpleNet'in VisA görüntü AUROC'u Dinomaly tablosunda 97.1, EfficientAD tablosunda 87.9. Aynı yöntem, aynı veri, 9 puan fark. PatchCore'un VisA değeri de makaleden makaleye 91–95 arası değişiyor. Sebepler: crop, çözünürlük, ağırlıklar, eşik ve ön işleme. Yöntem seçerken başkasının tablosuna değil, **kendi verinde aynı protokolle** yaptığın ölçüme güven.

### 1.4 Hangi durumda hangisi? (kısa karar tablosu)

| Durum | Öneri | Neden |
|---|---|---|
| Az veri (10–200 iyi görüntü), hızlı prototip, eğitim istemiyorsun | **PatchCore** | Eğitim yok. Birkaç dakikada sonuç verir. Hiperparametreye duyarlılığı düşük. |
| 1–10 görüntü | AnomalyDINO (DINOv2 + kNN) veya PatchCore (coreset yok) | DINOv2 öznitelikleri few-shot'ta belirgin üstün (1-shot MVTec 96.5 vs ~83). |
| Sıfır görüntü (zero-shot) | WinCLIP / AdaCLIP / MuSc | Bellek bankası gerektirmezler. |
| Gerçek zamanlı, gömülü (<5 ms) | EfficientAD | 10–50× daha hızlı, VisA'da daha iyi. |
| Çok sınıf, tek model, büyük veri | Dinomaly (ya da MambaAD, ViTAD) | Bellek bankası büyümez. Çok-sınıflı ayarda SOTA. |
| Mantıksal anomali (eksik parça, yanlış sayı/konum) | EfficientAD (global dal), GCAD, ComAD | Yerel yama kNN'i global bağlamı göremez. |
| Eğitim verisi kirli (etiketsiz anomali var) | SoftPatch, ya da veri temizleme + PatchCore | Greedy coreset aykırı değerleri *seçer*, kirlenmeye hassastır (bkz. kontaminasyon deneyi). |

## 2. Faydalı kaynaklar (kod, veri, okuma listesi)

### Kod
- **Resmi PatchCore** — https://github.com/amazon-science/patchcore-inspection
  - Makaledeki sayılar bu kodla üretildi. `run_patchcore.py` + `sample_training.sh` içinde makaledeki tüm konfigürasyonlar var.
  - Hazır eğitilmiş modelleri releases'ta.
- **anomalib** (Intel / Open Edge Platform) — https://github.com/open-edge-platform/anomalib (eski adres: openvinotoolkit/anomalib)
  - PatchCore'un da içinde olduğu 20+ yöntem. OpenVINO/ONNX export, Folder dataset ile kendi verine kolay uyarlama.
  - Varsayılanları resmi koddan farklı, bkz. `01_literatur...md` §2.1.
- **EfficientAD (gayriresmi ama makaleye en sadık)** — https://github.com/nelson1425/EfficientAD
- **Dinomaly** — https://github.com/guojiajeremy/Dinomaly
- **AnomalyDINO** — https://github.com/dammsi/AnomalyDINO
- **SimpleNet** — https://github.com/DonaldRR/SimpleNet
- **RD4AD** — https://github.com/hq-deng/RD4AD
- **MuSc (zero-shot, test görüntülerinin birbirine göre skorlanması)** — https://github.com/xrli-U/MuSc
- **AdaCLIP (zero-shot)** — https://github.com/caoyunkang/AdaCLIP
- **Beyond Academic Benchmarks benchmark kodu** (gürültü, drift, çözünürlük deneyleri) — https://github.com/abc-125/viad-benchmark
- **ADer** (çok-sınıflı benchmark kütüphanesi) — arXiv 2406.03262, kod linki makalede.

### Okuma listeleri
- **awesome-industrial-anomaly-detection** — https://github.com/M-3LAB/awesome-industrial-anomaly-detection
  - Konu konu (few-shot, zero-shot, 3D, mantıksal, gürültülü veri...) güncel makale listesi. Yeni bir varyant ararken ilk bakılacak yer.

### Veri setleri
| Veri seti | İçerik | Ne zaman kullan |
|---|---|---|
| MVTec AD | 15 sınıf, ~5k görüntü | Standart ama doygun (~99). Sadece sanity check. |
| VisA | 12 sınıf, ~10k görüntü, çoklu nesne/hizasız | MVTec'ten zor. Bizim deneylerimiz bunda. Amazon S3'ten indirilebiliyor. |
| MVTec LOCO | Mantıksal + yapısal anomaliler | PatchCore'un zayıf yanını görmek için. |
| MVTec AD 2 (2025) | Daha zor, ışık değişimi, saydam nesneler | PatchCore'un AUPRO'su burada çok düşüyor (bkz. `01_literatur...md` §5.8). |
| Real-IAD | 30 sınıf, 150k görüntü, çok görüş | Ölçek testi. Burada PatchCore'da bellek sorunu çıkıyor. |
| MPDD, BTAD | Metal parça, endüstriyel | Gerçek üretim hattına yakın. |
| MAD (Real/Sim) | LEGO, pozu değişen nesneler | Poz değişimine dayanıklılığı ölçer. |

### Makaleler (bu klasörde sayıları kullanılanlar)
- Roth vd., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022 — arXiv 2106.08265
- Guo vd., *Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection*, CVPR 2025 — arXiv 2405.14325
- Zhang vd., *A Comprehensive Library for Benchmarking Multi-class Visual Anomaly Detection* (ADer), 2024 — arXiv 2406.03262
- Batzner vd., *EfficientAD*, WACV 2024 — arXiv 2303.14535
- Diğerleri: `01_literatur_ve_parametreler.md` → Kaynaklar.
