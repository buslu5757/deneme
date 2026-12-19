# PatchCore — Literatür, Yöntem Detayları ve Parametre Etkileri

> Bu dosya "PatchCore nedir, nasıl çalışır, hangi parametre neyi değiştirir, literatürde hangi deneyler yapılmış" sorularına cevap verir.
> Kendi koştuğum VisA deneylerinin sonuçları `02_kendi_deneylerim.md` dosyasında.
> Sayıların hepsi kaynaklarından birebir alındı (makale PDF'leri tam metin olarak okundu). Kaynak linkleri en altta.

---

## 1. PatchCore tek paragrafta

PatchCore (Roth vd., CVPR 2022, "Towards Total Recall in Industrial Anomaly Detection") **hiç eğitim yapmayan** bir anomali tespit yöntemidir:
ImageNet'te önceden eğitilmiş bir CNN'den (varsayılan WideResNet-50) **orta seviye** (layer2 + layer3) yama (patch) özniteliklerini çıkarır,
bunları **3×3 komşulukla yerel olarak ortalar**, tüm normal eğitim görüntülerinin yama özniteliklerini bir **hafıza bankasına (memory bank)** koyar,
bankayı **greedy coreset** ile %1–%25'e küçültür. Test sırasında her test yamasının bankadaki **en yakın komşusuna uzaklığı** o yamanın anomali skorudur;
**görüntü skoru = yama skorlarının maksimumu**, segmentasyon haritası = yama skorlarının büyütülüp Gauss (σ=4) ile yumuşatılmış hâli.

## 2. Algoritma — adım adım (makale + resmi kod)

| Adım | Makaledeki tanım | Resmi kod (`amazon-science/patchcore-inspection`) | Not |
|---|---|---|---|
| 1. Ön işleme | 256×256'ya resize, 224×224 center-crop, augmentasyon yok | `--resize 256 --imagesize 224` | Center-crop kenardaki defektleri kesebilir (bkz. §6) |
| 2. Öznitelik | WRN-50, hiyerarşi j ve j+1 (layer2, layer3) | `-le layer2 -le layer3` | 224 girişte layer2 = 512×28×28, layer3 = 1024×14×14 |
| 3. Yerel komşuluk | p×p komşulukta adaptive average pooling (p=3) | `torch.nn.Unfold(kernel=p, padding=(p-1)/2)` sonra `adaptive_avg_pool1d` ile her katman **1024** boyuta (`pretrain_embed_dimension`) | Uzamsal çözünürlük korunur (stride 1) |
| 4. Katman birleştirme | layer3 bilinear olarak layer2 ızgarasına büyütülür | layer3 yamaları 28×28'e `F.interpolate`, iki katman yığılıp tekrar `adaptive_avg_pool1d` ile **1024**'e (`target_embed_dimension`) | Sonuç: görüntü başına 28×28 = 784 yama, her biri 1024-boyutlu |
| 5. Hafıza bankası | Tüm eğitim yamaları M | `np.concatenate` | 200 görüntü → 156.800 vektör |
| 6. Coreset | Minimax facility location, greedy yaklaşık; Johnson–Lindenstrauss rastgele projeksiyon | `ApproximateGreedyCoresetSampler`: 128 boyuta rastgele lineer projeksiyon, 10 rastgele başlangıç noktası, her adımda "bankaya en uzak noktayı ekle" | k-center greedy. Aykırı değerleri (outlier) **tercih eder** — gürültüye hassasiyetin sebebi (bkz. §5.6) |
| 7. Yama skoru | Bankadaki en yakın komşuya L2 uzaklığı | `faiss.IndexFlatL2` → **kare** L2 uzaklık; `anomaly_scorer_num_nn` (k) komşunun ortalaması | Resmi kodda skor kare uzaklık! (AUROC'yi k=1'de değiştirmez) |
| 8. Görüntü skoru | max yama skoru s*, sonra Eq. 7 ile yeniden ağırlıklandırma (b komşu) | **Sadece max** (Eq. 7 resmi kodda YOK) | anomalib Eq. 7'yi uyguluyor, resmi kod uygulamıyor |
| 9. Segmentasyon | Bilinear upsample + Gauss σ=4 ("bu parametreyi optimize etmedik") | `RescaleSegmentor`, `ndimage.gaussian_filter(sigma=4)` | |

**Eq. 7 (yeniden ağırlıklandırma):** `s = (1 − exp‖m_test* − m*‖ / Σ_{m∈N_b(m*)} exp‖m_test* − m‖) · s*`. Fikir: en yakın komşu m* kendisi de bankada "yalnız" (seyrek) bir noktaysa skoru artır. Makale "bunu max'tan daha sağlam bulduk" diyor ama resmi repoda yok; Optimizing-PatchCore makalesi (anomalib tabanlı) ise **k=1 / ağırlıklandırmasız** hâlini "küçük bir iyileşme" ile daha iyi buldu.

### 2.1 Resmi kod vs anomalib — kafa karıştıran farklar (ÇOK ÖNEMLİ)

| Konu | Resmi repo | anomalib (`Patchcore`) |
|---|---|---|
| `num_neighbors` / `anomaly_scorer_num_nn` anlamı | **k**: yama skoru = k en yakın komşu uzaklığının ortalaması (varsayılan önerilen 1; segmentasyon için 3–5) | **b**: Eq. 7'deki yeniden ağırlıklandırma komşu sayısı (varsayılan **9**). Yama skoru her zaman 1-NN |
| Öznitelik boyutu | adaptive avg pool ile 1024 → 1024 (ensemble'da 384) | Boyut indirgeme **yok**: layer2+layer3 concat = 512+1024 = **1536** boyut |
| Yerel komşuluk | Unfold p×p + pool | `AvgPool2d(3, stride=1, padding=1)` (p sabit 3) |
| Coreset projeksiyonu | 128 boyuta rastgele lineer | `SparseRandomProjection(eps=0.9)` (JL boyutu n'ye göre otomatik) |
| Varsayılan çözünürlük | 256 → crop 224 | 256×256, **crop yok** (center_crop_size verilmezse) |
| Varsayılan coreset | örnek komutta `-p 0.1`, en iyi modeller 0.01 | 0.1 |
| Uzaklık | kare L2 (faiss) | L2 (sqrt) |
| Segmentasyon | bilinear + Gauss σ=4 | nearest/bilinear interpolate + GaussianBlur2d σ=4 |
| Backbone ağırlığı | torchvision ImageNet (V1) | `"wide_resnet50_2"` timm üzerinden → **`racm_in1k`** (timm'in kendi eğitimi, farklı ağırlık!). Makale ağırlığı için `"wide_resnet50_2.tv_in1k"`. anomalib'in SuperSimpleNet kodunda bile "IMPORTANT: use .tv weights, not tv2" notu var |

Yani "anomalib'de num_neighbors=9" ile "resmi kodda anomaly_scorer_num_nn=1" **aynı parametre değil**.

## 3. Parametreler — ne işe yarar, değiştirince ne olur?

Aşağıdaki tablo literatür + resmi kodun sonuçları + benim VisA deneylerimin (bkz. `02_kendi_deneylerim.md`) özetidir.

| Parametre | Varsayılan | Artırınca / değiştirince | Kanıt |
|---|---|---|---|
| **Backbone** | WRN-50 (ImageNet) | Makalede ResNet50/WRN50/ResNet101/WRN101/ResNeXt101 hepsi 98.6–99.1 img-AUROC: "büyük ölçüde stabil". ImageNet doğruluğu ↑ ≠ AD performansı ↑ (ConvNeXt, EfficientNet-B4, WRN50'yi geçemedi). Anti-aliased WRN50 en iyi (few-shot). DINOv2 ViT-S yama kNN (AnomalyDINO) few-shot'ta çok daha iyi | Roth Tab. S6; Santos Tab. 2; Damm (AnomalyDINO) Tab. 2 |
| **Katmanlar** | layer2+layer3 | Sadece layer1: çok lokal, ImageNet'e az yanlı ama bağlamsız; layer3/4: global ama ImageNet'e yanlı ve düşük çözünürlük. Makale Fig. 4: 2+3 en iyi denge. 1+2+3 (280px) → pixel AUROC/PRO ↑ (98.4/95.0), img AUROC ↓ (99.2). Tek bir doğru seçilmiş katman ensemble'ları geçebilir, en iyi katman kategoriye ve defekt boyutuna bağlı | Roth §4.4.1, Tab. S4; Heckler CVPRW'23 |
| **Patch (komşuluk) boyutu p** | 3 | p=1: bağlam yok, gürültülü; p=3 optimum (img); büyük p (5–9) daha yüksek çözünürlükte segmentasyonu iyileştirir. Resmi "segmentasyon" konfigürasyonu: 320px, p=5, k=3 → pixel AUROC 98.4 ama img AUROC 99.3→99.0 | Roth Fig. 4, Fig. S4; resmi `sample_training.sh` |
| **Stride s** | 1 | s=2 → img AUROC 97.6, s=3 → 96.8 (bankayı küçültmenin kötü yolu) | Roth §4.4.2 |
| **Coreset oranı** | 10% (anomalib), 1% (resmi en iyi modeller) | 100% → 10% → 1% neredeyse aynı (MVTec: 99.1/99.0/99.0 img; 98.0/98.1/98.0 pix). Coreset %50–%10 aralığında performans hatta biraz artıyor. Kullanılan banka oranı %30 → %95'e çıkıyor (gereksizlik gidiyor). Çok agresif (%0.1) → belirgin düşüş | Roth Tab. 1, 5, §4.4.2 |
| **Örnekleyici** | approx greedy | Greedy > öğrenilmiş proxy > random. Random özellikle küçük oranda bilgi kaybeder. AMA greedy aykırı değerleri seçer → kontamine eğitim setinde random daha sağlam | Roth Fig. 5; SoftPatch Tab. 1 |
| **Hedef boyut (embed dim)** | 1024 | 1024→512→256→128→64: 99.1 / 98.66 / 98.45 / 98.54 / 97.75 img AUROC (MVTec). Ensemble'da 384 kullanılmış | ReConPatch Tab. 2 |
| **k (resmi `anomaly_scorer_num_nn`)** | 1 | Tespit için 1 iyi; k=3–5 haritayı yumuşatır, segmentasyonu biraz iyileştirir | Resmi örnek konfigürasyonlar |
| **b (anomalib `num_neighbors`)** | 9 | Sadece görüntü skorunu değiştirir, haritaya etkisi yok | anomalib kodu |
| **Çözünürlük** | 224 (256 resize) | En tutarlı ve en büyük kazanç kaynağı. MVTec: 224→280/320 img 99.0→99.4–99.6. VisA (anomalib, crop yok): 256→512 img AUROC 92.0→97.2, AUPRO 87.7→94.0. Gerçek veri (RIADs/BTAD/VAD): 128/256/512 → img AUROC 88.3/91.6/94.1, PG2 33.4/40.9/60.0. Few-shot'ta 1x→2x WRN50 AUHPROC +8.3 | Roth Tab. 4, S4; Rolih Tab. 2; Baitieva Tab. 5; Santos Tab. 2 |
| **Gauss σ** | 4 ("optimize edilmedi") | Pixel AUROC için büyük σ iyi, pixel AP / küçük defekt için küçük σ iyi (benim deneyim) | Roth §3.3; kendi deneyim |
| **Eğitim görüntü sayısı** | tümü | MVTec PatchCore-10: 1/2/5/10/16/20/50 shot → 83.4/86.4/90.8/93.6/95.4/95.8/97.5 img AUROC. 50 shot (%21 veri) ≈ PaDiM'in tam veri performansı | Roth Tab. S5 |
| **Augmentasyon** | yok | Few-shot'ta dikkatle seçilirse +3.5 AUHPROC (VisA), MVTec'te çoğu kombinasyon zarar. Flip VisA'da önemli, MVTec'te (transistor vb.) flip = anomali | Santos Tab. 3 |
| **ANN (IVFPQ)** | exact | %100 bankada IVFPQ: 0.6s→0.2s ama img AUROC 99.1→98.0. Coreset %1 hem daha hızlı hem daha iyi | Roth Tab. 5 |
| **Ensemble** | yok | WRN101+ResNeXt101+DenseNet201, 320px: 99.6 / 98.2 / 94.9 (img/pix/PRO). Ama gecikme 5× (EfficientAD ölçümü: 32 ms → 148 ms) | Roth Tab. 4; Batzner Tab. 1 |

## 4. Orijinal makaledeki deneylerin tamamı (sayılarla)

**MVTec AD, WRN-50, 224px (Tab. 1–3):**

| | PatchCore-25% | PatchCore-10% | PatchCore-1% | PaDiM | SPADE |
|---|---|---|---|---|---|
| Img AUROC | 99.1 | 99.0 | 99.0 | 95.3 (97.9*) | 85.5 |
| Pixel AUROC | 98.1 | 98.1 | 98.0 | 97.5 | 96.0 |
| PRO | 93.4 | 93.5 | 93.1 | 92.1 | 91.7 |
| Yanlış sınıflanan (F1-opt eşik, 1725 test) | 42 | 47 | 49 | – | – |

**Çıkarım süresi (Tab. 5, V100 sınıfı GPU, backbone dahil):** PatchCore-100%: 0.6 s, -10%: 0.22 s, -1%: 0.17 s, -100%+IVFPQ: 0.2 s (img AUROC 98.0); SPADE 0.66 s; PaDiM 0.19 s.

**Büyük konfigürasyonlar (Tab. 4, PatchCore-1%):**
- DenseNet201 & ResNeXt101 & WRN101 (2+3), 320px: **99.6 / 98.2 / 94.9**
- WRN101 (2+3), 280px: 99.4 / 98.2 / 94.4
- WRN101 (1+2+3), 280px: 99.2 / **98.4** / **95.0** → layer1 eklemek segmentasyona yarıyor, tespite zarar.

**Backbone (Tab. S6):** ResNet50 99.0/98.1/93.3 (10%); WRN50 98.9/98.1/93.5; ResNet101 98.6/97.9/92.5; WRN101 99.1/98.2/93.4; ResNeXt101 98.9/98.0/92.8.

**Low-shot (Tab. S5, img AUROC):**

| shot | 1 | 2 | 5 | 10 | 16 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| SPADE | 71.6 | 73.4 | 75.2 | 77.5 | 78.9 | 79.6 | 81.1 |
| PaDiM | 76.1 | 78.9 | 81.0 | 83.2 | 85.5 | 86.5 | 90.1 |
| PatchCore-10 | 83.4 | 86.4 | 90.8 | 93.6 | 95.4 | 95.8 | 97.5 |
| PatchCore-25 | 84.1 | 87.2 | 91.0 | 93.8 | 95.5 | 95.9 | 97.7 |

Pixel AUROC aynı aralık: PatchCore-10 92.0 → 97.8; PRO 82.4 → 93.0.

**Diğer veri setleri:** MTD (manyetik karo) img AUROC 97.9 (DifferNet 97.7); mSTC (ShanghaiTech, layer 3+4 ile) pixel AUROC 91.8.

**Kalan hatalar (Supp. C.4):** F1-optimal eşikte 19 FP + 23 FN. FP'ler: etiket belirsizliği ve yüksek normal varyans. FN'ler: defekt doğru yerde ama skor düşük (post-processing ile çözülebilir), ince defektler (daha yüksek çözünürlük gerekir), 1 tane center-crop yüzünden kırpılmış defekt.

**Resmi repodaki hazır modellerin per-class sonuçları** (`deneyler/resmi_patchcore_sonuclari.csv`'ye koydum):

| Model | img AUROC | pixel AUROC | PRO (anomali görüntülerde) |
|---|---|---|---|
| IM224 WR50 L2-3 P10% D1024 PS3 k1 | 99.16 | 98.11 | 94.37 |
| IM224 Ensemble P1% D384 PS3 k1 | 99.34 | 98.13 | 94.33 |
| IM320 WR50 P1% PS3 k1 | 99.30 | 97.80 | 94.32 |
| IM320 WR50 P1% **PS5 k3** | 98.92 | **98.33** | 94.20 |
| IM320 Ensemble P1% PS3 k1 | **99.55** | 98.23 | **94.93** |
| IM320 Ensemble P1% **PS5 k5** | 99.03 | **98.44** | 94.11 |

→ **p ve k'yı büyütmek pixel AUROC'yi artırıp image AUROC'yi düşürüyor** (tespit/segmentasyon ödünleşimi). En zor sınıf **transistor** (PRO 77–86): "eksik/yer değiştirmiş parça" tipi lojik anomaliler.

## 5. Diğer çalışmalardaki önemli deneyler

### 5.1 Optimizing PatchCore for Few/many-shot (Santos vd., 2023, VAND'23 few-shot birincisi)
- Ayarlar: anomalib PatchCore, k=1 (yeniden ağırlıklandırmayı kapatmak küçük iyileşme verdi).
- **En önemli iki hiperparametre: backbone ve giriş çözünürlüğü.** Augmentasyon ikincil ve riskli.
- AUHPROC (img AUROC ve pixel AP'nin harmonik ortalamasının k-shot eğrisi altı alanı) — ölçek 0.5x/1x/1.5x/2x:
  - Anti-aliased WRN50: 44.1 / 57.9 / 63.1 / **66.2**
  - WRN50: 43.5 / 56.6 / 62.0 / 64.9
  - ConvNeXt-B: 46.6 / 56.1 / 59.5 / 60.5; ConvNeXt-S: 46.3 / 54.9 / 57.4 / 58.3; EfficientNet-B4: 40.9 / 51.5 / 55.3 / 57.6
- ImageNet doğruluğu yüksek modeller (ConvNeXt, EfficientNet) AD'de **daha iyi değil**. Translation-equivariance (anti-aliasing) yardımcı.
- Augmentasyon (8 aug/görüntü): VisA'da tüm kombinasyonlar baseline'ı geçti (52.5 → 56.0), MVTec'te çoğu zarar verdi (67.6 → 66.8–68.2). Sharpen MVTec'te zararlı; Flip VisA'da kritik.
- Coreset augmentasyonla birlikte: 4 görüntülük banka boyutu (12.544 nokta) tam performansı koruyor; 16 aug/görüntü 8'den kötü.
- Few-shot img AUROC (1/2/4 shot): MVTec opt 85.3/88.9/91.9 (default 81.8/86.4/89.5); VisA opt 83.6/86.3/88.8 (default 76.7/80.0/83.2). Optimal: AA-WRN50, 448px, 8 aug, coreset 12.544.

### 5.2 Beyond Academic Benchmarks (Baitieva vd., CVPRW 2025, Valeo + Intel)
- anomalib PatchCore, 256×256, **center-crop kapalı** (crop FP'leri gizliyor ve kenardaki defektleri kaçırtıyor).
- 8 veri setinde PatchCore en tutarlı yöntemlerden: img AUROC BTAD 95.5, SSODF 93.2, RIADs 91.4, VIADUCTs 86.5, MPDD 94.9, **VisA 90.3**, LOCO 84.2, VAD 88.0.
- **Çözünürlük** (RIADs+BTAD+VAD ortalaması): 128 → 256 → 512: img AUROC 88.3 → 91.6 → 94.1; pixel F1max 30.3 → 44.2 → 57.3; PG2 33.4 → 40.9 → 60.0. PatchCore çözünürlükten en çok fayda gören yöntem (RD4AD/MMR 512'de kötüleşti).
- **Veri kayması (drift):** 91.6/84.5 → 74.4/29.9 (img AUROC/AUPRO, sentetik pertürbasyon). AeBAD doğal kayma: 71.9/83.2 → 70.3/82.1. Yine de diğer yöntemlerden daha dayanıklı — sebep olarak layer1'i kullanmaması gösteriliyor.
- **Gürültülü etiket (eğitime anomali karışması):** 0% / 4% / 8% / 16%: img AUROC 89.2 / 87.3 / 86.3 / 84.7; **AUPRO 91.4 / 81.9 / 81.1 / 79.7** → %4 kontaminasyon bile lokalizasyonu ~10 puan düşürüyor.
- "Endüstride önemli" metrik: PG2 = %2 kaçan hatalı parça izin verilirken doğru ayrılan iyi parça yüzdesi.

### 5.3 Divide and Conquer: Tiled Ensemble (Rolih vd., CVPRW 2024)
VisA, anomalib (img AUROC / AUPRO): PatchCore SM256 **92.0/87.7**, SM512 **97.2/94.0**, 4 karo (ST4) 95.2/93.6, 9 karo 96.7/93.7, ENS4 93.1/93.0, ENS9 95.4/93.7.
→ PatchCore için **tek modelle yüksek çözünürlük, karolamadan (tiling) daha iyi**: karolamada kNN sadece aynı karo konumundaki bankaya bakıyor. Karolama asıl bellek için faydalı.

### 5.4 EfficientAD makalesindeki PatchCore (Batzner vd., WACV 2024)
Center-crop **kapalı**, WRN101, %1 coreset, 224px; ensemble 320px:
| | MVTec AD | MVTec LOCO | VisA | Ortalama | LOCO lojik | LOCO yapısal | Gecikme |
|---|---|---|---|---|---|---|---|
| PatchCore | 98.7 | 80.3 | 94.3 | 91.1 | 75.8 | 84.8 | 32 ms |
| PatchCore Ens | 99.3 | 79.4 | 97.7 | 92.1 | 71.0 | 87.7 | 148 ms |
| EfficientAD-S | 98.8 | 90.0 | 97.5 | 95.4 | 85.8 | 94.1 | 2.2 ms |
→ PatchCore lojik anomalilerde (eksik parça, yanlış sayı/konum) zayıf; ensemble lojikte daha da kötü.

### 5.5 ReConPatch (Hyun vd., WACV 2024)
- PatchCore hedef boyut ablasyonu (MVTec img AUROC): 1024: 99.1, 512: 98.66, 256: 98.45, 128: 98.54, 64: 97.75.
- Test görüntülerine rotasyon/öteleme/renk/blur uygulanınca PatchCore 99.10 → 95.48 (nesnelerde 99.17 → 94.86): **hizalama ve aydınlatma değişimine hassas**. ReConPatch (yamalara kontrastif öğrenilmiş lineer dönüşüm) 99.56 → 98.56.

### 5.6 SoftPatch (Jiang vd., NeurIPS 2022) — eğitim verisinde gürültü
- MVTec-noise-0.1 (eğitime %10 anomali), "overlap" (aynı defektler testte): PatchCore img AUROC **0.740** (gap −0.151); PatchCore-%1-random **0.896**; SoftPatch-LOF 0.982.
- Sebep: **greedy coreset aykırı değerleri sever** → anomali yamaları bankaya girer → benzer defektler testte "normal" görünür. Gürültü arttıkça "overlap"ta %40'a varan düşüş.
- Çözüm: coreset öncesi LOF/Gauss ile gürültülü yamaları ayıklamak (SoftPatch), veya InReaCh / SoftPatch+.

### 5.7 AnomalyDINO (Damm vd., 2024)
PatchCore mantığı (yama kNN + max), ama DINOv2 ViT-S öznitelik + arka plan maskeleme. MVTec 1-shot img AUROC: PatchCore 83.4 vs AnomalyDINO-S(448) **96.5**; 4-shot 88.8 vs 97.6. → Few-shot'ta backbone her şey.

### 5.8 Diğer kayda değer varyantlar
- **PNI** (2023): komşuluk + konum bilgisiyle yama dağılımı; 99.6 img AUROC.
- **CFA**: yamaları bankadaki en yakın komşu etrafında hiperküreye öğrenerek eşler.
- **AnomalousPatchCore** (2024): varsa anomali örnekleriyle backbone'u fine-tune edip sonra PatchCore.
- **Mahalanobis PatchCore** (2026): öznitelikleri beyazlatıp (whitening) Mahalanobis kNN; streaming banka, tepe RAM 5.41 → 2.78 GB; endüstriyel img AUROC 0.981 → 0.986.
- **Sequential PatchCore** (2025): yüksek çözünürlükte coreset'i parça parça kurma; σ=4 aşırı pozlanmış alanlarda FP üretti.
- **Training-free HITL memory bank correction** (2026): operatör FP işaretledikçe o görüntünün normal yamalarını bankaya ekleme. 10 altın örnek + düzeltmeler, düzeltilmemiş tam bankayla arasındaki farkın medyan %66'sını kapatıyor.
- **"How Low Can You Go?"** (2024): Çok az ama "prototipik" eğitim örneği seçmek tam veriyi yakalayabiliyor (25 örnekle 67 kategorinin 25'inde tam eğitimi geçmiş).
- **MVTec AD 2**: PatchCore AU-PRO@0.05 ≈ %53.8 — yeni nesil zor benchmark'ta hâlâ çözülmekten uzak.
- **AUPIMO** (2024): görüntü başına metrik. PatchCore VisA/Macaroni2'de üst çeyrek AUPIMO < %5 → ortalama AUROC'nin gizlediği başarısızlıklar.
- **Backbone olarak ViT (UniFormaly, 2023):**
  - Resmi kodda ResNet yerine ViT-B/16 konunca PatchCore düştü: tek sınıflı defekt img AUROC 93.0, çok sınıflı 88.9 (WRN50 ile ~99).
  - WinCLIP ekinde de CLIP ViT-B/16+ ile PatchCore WRN50'yi geçemedi. ViT'de en iyi katman *son* katman çıktı, CNN'deki gibi orta katmanlar değil.
  - → PatchCore'un 3×3 komşuluk + orta katman tasarımı CNN'e göre ayarlanmış. ViT/DINOv2 kullanacaksan AnomalyDINO tarzı (son katman, yama tokenları, komşuluk yok) daha doğru.
- **Ön eğitim verisinin önemi — fraktallar vs ImageNet (Ugwu vd., 2024, anomalib ile):**
  - Aynı WRN50, ImageNet yerine yapay fraktal görüntülerle önceden eğitilmiş.
  - PatchCore img AUROC: MVTec 98.7 → 75.1, VisA 91.1 → 80.4.
  - Fraktal ağırlıkla en iyi katmanlar düşük seviye (1–2). Katman 3–4 ile MVTec'te ~%50'ye (rastgele tahmin) iniyor.
  - ImageNet ağırlıklarıyla 2 ya da 3 katman birleştirmek arasında fark küçük. Ama 3 katman bellek kullanımını artırıyor.
  - → PatchCore'un gücünün büyük kısmı ImageNet özniteliklerinden geliyor. Lisans veya gizlilik yüzünden ImageNet ağırlığı kullanamıyorsan büyük kayıp bekle.
  - Heckler vd. (CVPRW 2023, MVTec ekibi) aynı soruyu sistematik inceliyor. Bulgu: backbone ve katman seçimine **ciddi bağımlılık** var, iyi seçilmiş tek katman pahalı ensemble'ları geçebiliyor. Makale arXiv'de yok, CVF open access'te.
- **Sürekli öğrenme (continual) — hatta yeni ürün/varyant geldikçe:** PatchCore'da "öğrenen" tek şey bellek bankası. Bu da onu unutmaya (catastrophic forgetting) karşı doğal olarak dayanıklı yapıyor.
  - **Yanlış yol:** Tüm görevlerin bankalarını tek bankada birleştirmek. Normal dağılımlar karışır, eski görevler belleği domine eder, banka sınırsız büyür.
  - **PatchCoreCL:** Her görev için ayrı banka tutulur, toplam bütçe sabittir (10k/30k yama). Yeni görev gelince eski bankalar coreset ile küçültülür.
    - Testte görüntü bütün bankalara sorulur. En düşük skoru veren banka seçilir, yani görev kimliği de otomatik bulunur.
    - Unutma çok düşük.
  - **PatchCoreCL++ (Continual VAD on the Edge, 2026):** Banka seçimini prototiplerle yapıyor. Çıkarım maliyetini 49.2'den 4.15 GFLOP'a (12×) düşürüyor, img F1 0.932'den biraz daha yükseliyor.
  - **ContCore (2026):** Sabit bellekte "greedy'nin greedy'si". Yeni görev öznitelikleriyle bankayı genişlet, sonra tekrar greedy ile bütçeye indir.
    - Teorik olarak oracle coreset'e sınırlı bir fark garanti ediliyor. MVTec ve VisA'da 11 görev sıralamasında SOTA.
    - Kod: https://github.com/jungyg/ContCore
  - → Pratikte: ürün başına ayrı banka + skoru kendi normal doğrulama setine göre normalize et. Bellek sınırlıysa bankaları birlikte yeniden coreset'le.
- **PatchCore-Lite / PatchCore-Edge (Stropeni vd., 2026; Barusco vd. "PaSTe", CVPRW 2025) — gömülü cihaz:**

  | | Backbone | Toplam bellek | Çıkarım | MVTec / VisA img AUROC | MVTec / VisA pix AUROC |
  |---|---|---|---|---|---|
  | PatchCore (WRN50) | 95 MB | 163 MB | 345 ms | 0.98 / 0.92 | 0.97 / 0.98 |
  | PatchCore-Edge (MobileNetV2) | 0.95 MB | 7.05 MB | 30 ms | 0.95 / 0.86 | 0.96 / 0.91 |
  | PatchCore-Lite (+ product quantization banka) | 0.95 MB | 1.49 MB | 130 ms | 0.86 / 0.68 | 0.94 / 0.90 |

  - Gömülü cihazda ölçülmüş sayılar. MobileNetV2'ye geçmek 23× bellek kazandırıp img AUROC'yi 3–6 puan düşürüyor.
  - Bankayı PQ ile sıkıştırmak (m=8, b=8 → 9.77 MB → 334 KB) img AUROC'yi ciddi düşürüyor, ama pixel AUROC'yi korumuş.
  - → Bellek darsa önce coreset oranını düşür (bizim deneyde %1'de kayıp ~0). PQ son çare.
- **Büyük ölçekte PatchCore (ADer benchmark'ı, 2024):** Tüm sınıflar tek bankada.
  - Real-IAD'de (150k görüntü) bellek yetmedi (OOM).
  - MVTec'te test süresi eğitilen yöntemlerden ~1000× uzun ölçüldü.
  - Ayrıntı: `04_karsilastirma_ve_kaynaklar.md`.

### 5.9 Farklı modaliteler / alanlar
- **3D (MVTec 3D-AD) — Back to the Feature (Horwitz & Hoshen, CVPRW 2023):** Sadece renkli görüntüyle PatchCore, o zamanki tüm 3D yöntemleri geride bıraktı. PatchCore bankasına klasik FPFH nokta bulutu tanımlayıcısı eklenince (BTF): pixel AUROC 99.3, PRO 96.4. Rotasyon değişmezliği 3D'de kilit.
- **Video — VideoPatchCore (2024):** Bellek bankası fikrini video anomali tespitine taşıyor.
- **mSTC (yaya videosu):** Doğal görüntülere yakın alanda daha derin katmanlar (3+4) kullanılmış → katman seçimi alana göre değişir.
- **PB-IAD (2025):** Çok modlu foundation-model yaklaşımıyla kıyasta PatchCore'un en basit PB-IAD konfigürasyonuna ulaşması için ~190 eğitim örneği gerekmiş (dinamik üretim ortamı).
- **FR-PatchCore (2024):** Farklı açı/konumdan çekilmiş endüstriyel görüntülere genelleme odaklı varyant, MVTec 98.81 img AUROC.

## 6. Literatürden pratik dersler

1. **Önce çözünürlüğü büyüt** (224 → 320/448/512). Hemen her çalışmada en büyük, en tutarlı kazanç. Bellek sorun olursa coreset oranını düşür (%1), banka küçülür.
2. **Coreset %1–%10 yeterli.** %10 → %1 arası kayıp çok küçük; hız 3-20× artar. %0.1'e inme.
3. **Center-crop kullanma** (gerçek uygulamada kenardaki defektleri kaçırır; benchmark'ı da şişirir).
4. **Tespit mi segmentasyon mu?** Tespit için p=3, k=1; segmentasyon için p=5, k=3–5, layer1 eklemek, daha büyük çözünürlük.
5. **Eğitim verisini temizle.** %4 kontaminasyon bile AUPRO'yu ~10 puan düşürüyor; greedy coreset gürültüyü büyütüyor. Emin değilsen random coreset veya SoftPatch tarzı filtreleme.
6. **Hizalama/aydınlatma sabit olmalı.** PatchCore düşük seviyeli değişimlere (renk, ışık, rotasyon) hassas; drift'te AUPRO 84.5 → 29.9.
7. **Lojik anomaliler için PatchCore yetersiz** (eksik parça, yanlış sayı/sıra). EfficientAD (patentli), GCAD veya global bağlamlı yöntemlere bakın.
8. **Eşik seçimini test etiketleriyle yapma.** anomalib sadece normal doğrulama verisi varsa eşiği doğrulamadaki maksimum skora koyuyor → aykırı normallere hassas. Pratikte normal doğrulama setinde yüzdelik (ör. %99.5) + operasyonel metrik (PG2 benzeri) kullan.
9. **Metrik:** pixel AUROC küçük defektlerde yanıltıcı derecede yüksek (benim deneylerimde 0.99 iken pixel AP 0.27). AUPRO ve pixel AP'ye de bak.
10. **ImageNet doğruluğuna göre backbone seçme.** WRN50 / anti-aliased WRN50 iyi bir başlangıç; few-shot'ta DINOv2 güçlü.

## Kaynaklar

- Roth vd., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022 — https://arxiv.org/abs/2106.08265 · kod: https://github.com/amazon-science/patchcore-inspection
- Santos, Tran, Rippel, *Optimizing PatchCore for Few/many-shot Anomaly Detection*, 2023 — https://arxiv.org/abs/2307.10792 · kod: https://github.com/scortexio/patchcore-few-shot
- Baitieva vd., *Beyond Academic Benchmarks: Critical Analysis and Best Practices for Visual Industrial Anomaly Detection*, CVPRW 2025 — https://arxiv.org/abs/2503.23451
- Rolih vd., *Divide and Conquer: High-Resolution Industrial Anomaly Detection via Memory Efficient Tiled Ensemble*, CVPRW 2024 — https://arxiv.org/abs/2403.04932
- Batzner vd., *EfficientAD*, WACV 2024 — https://arxiv.org/abs/2303.14535
- Heckler, König, Bergmann, *Exploring the Importance of Pretrained Feature Extractors for Unsupervised Anomaly Detection and Localization*, CVPRW 2023 — https://openaccess.thecvf.com/content/CVPR2023W/VAND/papers/Heckler_Exploring_the_Importance_of_Pretrained_Feature_Extractors_for_Unsupervised_Anomaly_CVPRW_2023_paper.pdf
- Hyun vd., *ReConPatch*, WACV 2024 — https://arxiv.org/abs/2305.16713
- Jiang vd., *SoftPatch: Unsupervised Anomaly Detection with Noisy Data*, NeurIPS 2022 — https://arxiv.org/abs/2403.14233 · SoftPatch+: https://arxiv.org/abs/2412.20870
- Damm vd., *AnomalyDINO*, 2024 — https://arxiv.org/abs/2405.14529
- Koshil vd., *AnomalousPatchCore*, 2024 — https://arxiv.org/abs/2408.15113
- Ferrari vd., *Mahalanobis PatchCore*, 2026 — https://arxiv.org/abs/2605.27748
- Mao vd., *Sequential PatchCore*, 2025 — https://arxiv.org/abs/2501.09579
- Abbas vd., *Training-Free Human-in-the-Loop Anomaly Detection via Memory Bank Correction*, 2026 — https://arxiv.org/abs/2608.17775
- Meissen vd., *How Low Can You Go?*, 2024 — https://arxiv.org/abs/2312.03804
- Bertoldo vd., *AUPIMO*, 2024 — https://arxiv.org/abs/2401.01984
- Defard vd., *PaDiM*, 2020 — https://arxiv.org/abs/2011.08785
- Liu vd., *SimpleNet*, CVPR 2023 — https://arxiv.org/abs/2303.15140
- anomalib PatchCore — https://github.com/open-edge-platform/anomalib/tree/main/src/anomalib/models/image/patchcore · dokümantasyon: https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html
- anomalib tartışması (CPU kullanımı, faiss/ONNX): https://github.com/openvinotoolkit/anomalib/discussions/1935
- MVTec AD 2: https://arxiv.org/abs/2503.21622
- Horwitz & Hoshen, *Back to the Feature: Classical 3D Features are (Almost) All You Need for 3D Anomaly Detection*, CVPRW 2023 — https://arxiv.org/abs/2203.05550
- *VideoPatchCore*, 2024 — https://arxiv.org/abs/2409.16225
- *PB-IAD*, 2025 — https://arxiv.org/abs/2508.14504
- *FR-PatchCore*, 2024 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10934034/
- anomalib MH-PatchCore uygulaması — https://github.com/open-edge-platform/anomalib/tree/main/src/anomalib/models/image/mh_patchcore
- Stropeni vd., *Efficient Visual Anomaly Detection at the Edge* (PatchCore-Lite), 2026 — https://arxiv.org/abs/2603.20288
- Lee vd., *UniFormaly*, 2023 — https://arxiv.org/abs/2307.12540
- Guo vd., *Dinomaly*, CVPR 2025 — https://arxiv.org/abs/2405.14325
- Zhang vd., *ADer: A Comprehensive Library for Benchmarking Multi-class VAD*, 2024 — https://arxiv.org/abs/2406.03262
- Ugwu vd., *Fractals as Pre-training Datasets for Anomaly Detection and Localization*, 2024 — https://arxiv.org/abs/2405.06980
- Heckler, König, Bergmann, *Exploring the Importance of Pretrained Feature Extractors for Unsupervised Anomaly Detection and Localization*, CVPRW 2023 — https://openaccess.thecvf.com/content/CVPR2023W/VAND/html/Heckler_Exploring_the_Importance_of_Pretrained_Feature_Extractors_for_Unsupervised_Anomaly_CVPRW_2023_paper.html
- *Continual Visual Anomaly Detection on the Edge: Benchmark and Efficient Solutions* (PatchCoreCL++), 2026 — https://arxiv.org/abs/2604.06435
- Jung vd., *Memory-Bounded Continuation of Greedy Sampling for Continual Anomaly Detection* (ContCore), 2026 — https://arxiv.org/abs/2608.15277
