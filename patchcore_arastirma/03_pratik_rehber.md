# PatchCore — Pratik Rehber (kendi verine uygularken)

## 1. Ayar sırası (en çok etki edenden aza)

1. **Veri/çekim:** Sabit ışık, sabit konum/hizalama, arka plan temiz. PatchCore düşük seviye değişimlere hassas (ReConPatch: test-zamanı rotasyon/renk/blur ile MVTec 99.1 → 95.5; Baitieva: sentetik drift ile AUPRO 84.5 → 29.9). Gerekirse önce nesneyi kırp/hizala (klasik CV yeterli).
2. **Eğitim setini temizle:** İçine kaçmış hatalı parça = bankaya giren anomali. %4 kontaminasyon AUPRO'yu ~10 puan düşürüyor (Baitieva). Greedy coreset bu aykırıları özellikle seçer (SoftPatch). Benim deneyim için `02_kendi_deneylerim.md` §Kontaminasyon.
3. **Çözünürlük:** Defektin en küçük boyutu, girişte en az ~8–16 piksel olmalı (layer2 stride 8 → bir yama 8×8 piksel, receptive field çok daha büyük). 224 → 320/448/512 en güvenilir kazanç. Çok büyük görüntülerde: tek model + yüksek çözünürlük > karolama (tiling) (Rolih). Bellek yetmezse karola.
4. **Center-crop yerine ROI kırp.** Center-crop kenardaki defekti keser. Ama crop'u tamamen kapatmak arka planı artırır: bizde img −2.2, AUPRO +2.4, dokulu arka planda img −5.8. En iyisi ürünün bulunduğu bölgeyi kırpıp doğrudan hedef boyuta ölçeklemek. anomalib'de crop varsayılan olarak kapalı; resmi repoda `--resize` = `--imagesize` ver.
5. **Coreset:** %10 ile başla. Hız gerekiyorsa %1; görüntü kararında kayıp yok, ama dokulu arka planda haritayı bozabiliyor (macaroni2 AUPRO 83 → 71). %0.1'e inme. Rastgele örnekleme kullanma (kirli veri şüphesi yoksa).
6. **Katmanlar:** layer2+3 varsayılan. İnce/küçük defekt ve iyi harita gerekiyorsa layer1+2+3 dene; global/büyük yapısal defektlerde layer3 ağırlığı.
7. **p / k / σ:** p=3 varsayılan. p=5 sadece yüksek çözünürlükte (≥320) segmentasyon için; 224'te p=5 bizde img −7.8 / AUPRO −10. k=3–5 küçük ama tutarlı kazanç (+1 AUPRO). σ=2–4; σ≥6 küçük defektleri siler.
8. **Backbone:** WRN50 ile başla. anomalib'de `"wide_resnet50_2"` → timm'in **racm** ağırlıkları gelir; makaledeki torchvision ağırlıkları için `"wide_resnet50_2.tv_in1k"` yaz (bkz. §4). Çok az örnek varsa (≤10) DINOv2 tabanlı yama kNN (AnomalyDINO; anomalib'de `anomaly_dino`) dene.
9. **Augmentasyon:** Sadece az örnekte ve sadece sınıfı bozmayan dönüşümlerle (flip/rotasyon bir anomali tipi değilse).

## 2. Bellek ve hız hesabı

Görüntü başına yama sayısı (layer2 ızgarası, stride 8): `(S/8)²` → 224: 784, 320: 1.600, 448: 3.136, 512: 4.096.

`Banka (byte) = N_görüntü × (S/8)² × oran × D × 4`

**layer1 eklenirse** referans ızgara layer1'in stride 4 ızgarası olur: `(S/4)²`, yani yama sayısı **4×**. 320 px + layer1+2+3 için coreset öncesi ham banka 200 görüntüde 200 × 6400 × 1024 × 4 B ≈ 5.2 GB. Bizim 15 GB RAM'li CPU makinede ara tensörlerle bu bellek yetmedi.

| N | S | oran | D | Banka vektörü | Bellek |
|---|---|---|---|---|---|
| 200 | 224 | %10 | 1024 | 15.680 | 64 MB |
| 200 | 224 | %1 | 1024 | 1.568 | 6.4 MB |
| 200 | 448 | %10 | 1024 | 62.720 | 257 MB |
| 1000 | 512 | %10 | 1536 (anomalib) | 409.600 | 2.5 GB |
| 1000 | 512 | %1 | 1536 | 40.960 | 252 MB |

**Coreset ÖNCESİ** tüm yamalar bellekte tutulur (anomalib'de 1536-d): 1000 görüntü × 4096 yama × 1536 × 4 B = **25 GB**. Sorun buysa: eğitim görüntüsü sayısını azalt (benim deneyimde 50 görüntü ~ 200 görüntüye yakın), çözünürlüğü kademeli artır, Sequential/streaming PatchCore (MH-PatchCore anomalib'de var) veya resmi repodaki boyut indirgeme (1024 / 384).

Greedy coreset süresi O(N_yama × N_seçilen): benim CPU'mda 156k yama → %10 seçmek ~25 s, %25 ~64 s, %1 ~3.4 s (128-d projeksiyonla).

Çıkarım süresi ≈ backbone + kNN. kNN maliyeti banka boyutuyla lineer: CPU'da (4 çekirdek, faiss flat) %25: 288 ms, %10: 107 ms, %5: 22 ms, %1: 5 ms / görüntü (224px, 784 sorgu).

## 3. Eşik (threshold) seçimi

- Test etiketleriyle F1-optimal eşik seçmek **benchmark hilesi** (Baitieva, Sequential PatchCore). Gerçekte elinde sadece normal doğrulama verisi olur.
- Basit ve sağlam yöntem: ayrı bir **normal doğrulama setinin** görüntü skorlarının yüksek bir yüzdeliği (ör. 99–99.5. yüzdelik) veya `ortalama + 3·std`; ReConPatch'in kullandığı **modifiye z-skor**: `(s − medyan) / (1.4826 · MAD)`.
- anomalib: doğrulamada sadece normal varsa eşik = doğrulamadaki **maksimum** skor (bir aykırı normal eşiği uçurur). Normalizasyon min-max'ı da doğrulama skorlarına göre — ham ve normalize skorları karıştırma.
- Hat başında operatör onaylı küçük bir "kalibrasyon" seti tut; ışık/kamera değişince eşiği yeniden kalibre et.
- Operasyonel metrik olarak PG2 (≤%2 hatalı kaçırma şartında doğru ayrılan iyi parça oranı) gibi maliyet odaklı bir ölçüt kullan.

## 3b. Görüntü alma, hizalama ve ön işleme (çoğu zaman parametreden daha etkili)

- **Sabit çekim, model ayarından önce gelir.** PatchCore "bu yamaya benzeyen bir normal yama gördüm mü?" diye sorar.
  - Işık, kamera açısı veya arka plan değişirse normal yamalar bankada karşılık bulamaz ve skor yükselir.
  - Bunu kendi drift deneyimizde ölçtük: `02_kendi_deneylerim.md` §Test-zamanı kayma.
  - Baitieva vd. de aynı şeyi bulmuş: drift altında AUPRO 84.5'ten 29.9'a düştü.
- **Hizalama:** Parça her seferinde farklı konum veya açıyla geliyorsa yamalar kayar. FP'ler özellikle nesne kenarlarında patlar (PatchEAD, FR-PatchCore).
  - Seçenekler:
    1. Mekanik fikstür veya tetik.
    2. Klasik görüntü işleme: şablon eşleme, ECC/ORB + homografi ile referansa hizalama, sonra kırpma.
    3. Bankaya döndürülmüş ve kaydırılmış normal örnekler eklemek (augmentation). "Optimizing PatchCore" çalışmasında az örnekte faydalı, çok örnekte nötrdü.
  - Hizalama başarısız olursa sonuç daha da kötüleşir (CPR). Hizalama hatasını ayrı bir kontrol olarak tut.
  - Hizalamada oluşan **dolgu (padding) bölgeleri** sorun yaratır: siyah/yansıtmalı dolgu yamaları ön plan yamalarıyla eşleşip img AUROC'yi düşürebilir (HomographyAD). Kırp, ya da maskede dolguyu yok say.
- **Ön plan maskesi:** Arka planda toz, gölge veya bant hareketi FP üretiyorsa basit bir eşikleme ya da segmentasyonla nesne maskesi çıkar. Anomali haritasını maskeyle çarp.
  - Bu bir post-processing adımı. Modeli değiştirmez, FP'leri çok azaltır (PatchEAD).
  - VisA'daki capsules ve macaroni2 gibi çoklu nesne veya dokulu arka planlı kategoriler PatchCore'un en zayıf olduğu yerler. Bizim deneylerde de öyle çıktı.
- **ROI kırpma > center-crop:** Varsayılan 256→224 center-crop kenardaki defekti kesebilir. Ürünün olduğu bölgeyi (ROI) kırpıp doğrudan hedef çözünürlüğe ölçekle.
- **Çözünürlük:** Küçük defektler için en ucuz kazanç. Bizde 224→320 geçişi capsules'ta img AUROC'yi 77.7'den 89.6'ya çıkardı. Çok büyük görüntüde tiling yap (Divide & Conquer, `01_...md` §5.3).
- **Pratisyen deneyimi (DefectVision blog):** Fabrika webcam'inde sabit eşik ışık değişince FP üretmiş. Çözüm: sahada normal görüntülerle yeniden kalibrasyon, eşik = `ortalama + k·std`.

## 4. anomalib ile kullanım (v2 API)

```python
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

datamodule = Folder(
    name="urun",
    root="veri/urun",
    normal_dir="train/good",        # sadece normal
    abnormal_dir="test/defect",     # opsiyonel (test için)
    normal_test_dir="test/good",
    mask_dir="ground_truth/defect", # opsiyonel (piksel metrikleri için)
    train_batch_size=16, eval_batch_size=16,
)

pre = Patchcore.configure_pre_processor(image_size=(320, 320))  # crop yok
model = Patchcore(
    backbone="wide_resnet50_2.tv_in1k",  # makaledeki torchvision ağırlıkları; sadece "wide_resnet50_2" → timm racm
    layers=["layer2", "layer3"],
    coreset_sampling_ratio=0.1,
    num_neighbors=9,                    # DİKKAT: bu Eq.7 yeniden ağırlıklandırma 'b'si, kNN 'k' değil
    pre_processor=pre,
)
engine = Engine(max_epochs=1)
engine.fit(model=model, datamodule=datamodule)
engine.test(model=model, datamodule=datamodule)
engine.export(model=model, export_type="openvino")  # veya "onnx"
```

Notlar:
- anomalib PatchCore'da yama skoru her zaman 1-NN; kNN için tam uzaklık matrisi kullanıyor (ONNX/OpenVINO'ya aktarılabilsin diye faiss yok) → büyük bankada CPU yükü yüksek (anomalib tartışma #1935). Coreset'i küçük tutmak burada daha da önemli.
- `precision="float16"` bellek/hızı iyileştirir.
- Büyük görüntü için anomalib `Tiler` destekliyor ama PatchCore'da kNN karo konumuna kısıtlanmaz, model tekil — yine de bellek kazanımı için kullanılabilir.

## 5. Resmi repo ile kullanım

```bash
python bin/run_patchcore.py --gpu 0 --seed 0 --save_patchcore_model --log_group deney results \
  patch_core -b wideresnet50 -le layer2 -le layer3 --faiss_on_gpu \
  --pretrain_embed_dimension 1024 --target_embed_dimension 1024 --anomaly_scorer_num_nn 1 --patchsize 3 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 320 --imagesize 320 -d urun mvtec /veri
```
`--anomaly_scorer_num_nn` burada gerçekten kNN'in k'sı (yama skoru = k komşu uzaklığı ortalaması). Uzaklık kare L2.

## 6. Bu repodaki tarama aracı

`kod/patchcore_tarama.py` — MVTec klasör yapısındaki kendi verin üzerinde istediğin parametre ızgarasını tarar, CSV yazar:

```bash
pip install torch torchvision faiss-cpu scikit-learn scipy opencv-python-headless
python kod/patchcore_tarama.py --kok /veri/urun --crop-yok \
    --tarama imagesize=224,320,448 ratio=0.1,0.01 patchsize=3,5 sigma=2,4
```
Parametreler: `backbone` (wide_resnet50_2, wide_resnet101_2, resnet18, resnet50), `layers` (`layer1+layer2+layer3` gibi), `patchsize`, `pre_dim`, `tgt_dim`, `ratio`, `sampler` (greedy/random), `k`, `imagesize`, `sigma`, `proj_dim`.
Gömme (embedding) her backbone/katman/p/boyut/çözünürlük kombinasyonu için bir kez hesaplanır; coreset, k, σ değişiklikleri hızlıdır.

## 7. Ne zaman PatchCore DEĞİL?

| Durum | Neden | Alternatif |
|---|---|---|
| Lojik anomaliler (eksik/fazla parça, yanlış sıra/konum, yanlış renk kombinasyonu) | Yama yerel; global bağlam yok. LOCO lojik 75.8 vs yapısal 84.8 | EfficientAD (patentli!), GCAD, global modeller, VLM tabanlı yöntemler |
| Çok sıkı gecikme (ms seviyesi, gömülü) | WRN50 + kNN; 32 ms (GPU) | EfficientAD-S 2.2 ms, PaDiM (sabit maliyet), küçük backbone + %1 coreset |
| Eğitim verisi kirli/etiketsiz | Greedy coreset aykırıları seçer | SoftPatch, InReaCh, random coreset, önce temizleme |
| Çok değişken çekim koşulları | Düşük seviye özniteliklere bağımlı | Hizalama, normalizasyon, augmentasyon; ReConPatch gibi adaptasyonlu varyantlar |
| ≤5 normal örnek | Banka çok küçük | AnomalyDINO (DINOv2), WinCLIP+/APRIL-GAN (zero/few-shot) |
| Sistemin zamanla öğrenmesi gerekiyor | Banka sabit | Bankaya operatör onaylı normal yamaları eklemek (HITL memory bank correction) |

## Ek kaynaklar (§3b)
- PatchEAD (2025) — https://arxiv.org/abs/2509.25856
- FR-PatchCore (Sensors 2024) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10934034/
- HomographyAD (2025) — https://arxiv.org/abs/2506.08784
- CPR: Target before Shooting (2023) — https://arxiv.org/abs/2308.06748
- DefectVision (pratisyen blog yazısı, hakemli değil) — https://choeyunbeom.github.io/machine%20learning/computer%20vision/defectvision-anomaly-detection
