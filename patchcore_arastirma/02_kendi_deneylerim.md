# Kendi deneylerim — PatchCore parametre taraması (VisA)

> Tüm ham tablolar: [`deneyler/tablolar.md`](deneyler/tablolar.md). Her koşunun ham sonucu: [`deneyler/results.jsonl`](deneyler/results.jsonl). Kod: [`kod/`](kod/).

## 0. Kurulum ve dürüst uyarılar

- **Veri:** VisA, `1cls` bölmesi.
  - Parametre taraması 4 *zor ve farklı* kategoride yapıldı:
    - **candle:** tekrarlayan 4 nesne, küçük defekt
    - **capsules:** çok sayıda rastgele dizilmiş nesne
    - **pcb1:** hizalı devre kartı
    - **macaroni2:** dokulu arka plan, küçük nesneler
  - Temel ayar (baseline) ayrıca 8 kategoride daha koşuldu (12 kategorinin tamamı).
- **Eğitim:** Hız için her kategoride rastgele **200 normal görüntü** kullanıldı (VisA'da sınıf başına birkaç yüz ile ~1000 arası var). Test setinin tamamı kullanıldı.
- **Varsayılan ayar (resmi kodla aynı):**
  - WideResNet50, layer2+3, 3×3 komşuluk, 1024-d
  - Greedy coreset %10 (128-d random projeksiyon)
  - k=1, görüntü skoru = max yama skoru
  - Bilinear upsample + Gauss σ=4
  - 256'ya ölçekle → 224 center-crop
- **Ağırlık farkı:** torchvision indirme sunucusu bu ortamda kapalıydı. Bu yüzden timm'in `wide_resnet50_2.racm_in1k` ağırlıkları kullanıldı (anomalib'in varsayılanı da bu). Makale torchvision V1 ağırlıklarını kullanıyor. Mutlak sayılar makaleyle birebir kıyaslanmamalı. **Göreli etkiler** (bir parametreyi değiştirince ne oluyor) asıl çıktı.
- **Donanım:** 4 çekirdekli CPU, GPU yok. Süreler CPU süresi. GPU + faiss-gpu ile 10–50× daha hızlı olur.
- **Metrikler:**
  - Görüntü AUROC: normal/anomali ayırma
  - F1max
  - Piksel AUROC
  - Piksel AP: küçük defektlerde AUROC'den çok daha bilgilendirici
  - AUPRO@0.3: bölge bazlı lokalizasyon. Kendi implementasyonum, 300 eşik.
- **Δ sütunları:** Her ayarın, *aynı kategorilerdeki* temel ayara göre farkı. Bazı ayarlar (layer1, p=7, proj16) sadece candle'da koşuldu. Onların Δ'sı candle'ın kendi temeline göre hesaplandı.
- Kategori başına tek tohum (seed). Coreset tohumu değişince 4 kategori ortalamasında img AUROC −0.1 ile +0.6 arası oynuyor, tek bir zor kategoride 3 puana kadar (§3.7). **<1 puanlık ortalama farkları gürültü say.**

## 1. Temel ayarın sonuçları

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

- **12 kategori ortalaması img AUROC 92.0 (%1 coreset ile 92.1).** Literatürde PatchCore'un VisA sonucu 94.3–94.7 (tam eğitim seti, torchvision ağırlıkları; `04_...md`). Kategori başına 200 eğitim görüntüsü ve farklı ağırlıklarla 2–3 puan geride olmamız beklenen bir fark. Kurulum makul.
- **En zor kategoriler** parametre taraması için seçtiğim capsules (76.8) ve macaroni2 (71.5). İkisinde de çok sayıda küçük nesne var ya da arka plan dokulu.
- Gözlem: piksel AUROC 12 kategorinin 11'inde 96–99.6 arasında. Ama piksel AP **4 (macaroni2) ile 82 (pcb1)** arasında değişiyor. **Piksel AUROC, defektler küçük olduğunda neredeyse bilgi taşımıyor.** Arka plan pikselleri o kadar çok ki hepsi "kolay negatif" oluyor. Kendi verinde mutlaka piksel AP veya AUPRO'ya bak.

## 2. Anomali haritaları

![anomali haritaları](figurler/anomali_haritalari.png)

- **candle:** defektler net ve lokal.
- **capsules:** harita her yerde "ılık". Rastgele dizilmiş çok sayıda kapsülde normal yamaların çeşitliliği büyük, 200 görüntü bunu kapsamaya yetmiyor. Defektler de çok küçük.
- **pcb1:** bükülmüş veya eksik pin net yakalanıyor. Hizalı ve tekrar eden sahnede PatchCore çok iyi.
- **macaroni2:** gerçek defektler (küçük çatlak, leke) genelde en sıcak nokta. Ama dokulu yeşil arka plan ve makarnanın doğal kenar şekilleri de "ılık". Bu yüzden piksel AP %4 gibi çok düşük çıkıyor: defektler bir avuç piksel, arka plandaki yanlış pozitifler on binlerce piksel.
- PatchCore'un zayıf yanı tam olarak bu: **normal çeşitliliği yüksek, hizasız ya da dokulu sahneler.** Bu durumlarda çözünürlük + layer1 (§3.3, §3.6) ve ön plan maskesi (`03_pratik_rehber.md` §3b) en çok işe yarıyor.

## 3. Parametre etkileri

### 3.1 Coreset oranı ve örnekleyici (greedy vs rastgele)

![Coreset oranı ve örnekleyici (greedy vs rastgele)](figurler/coreset_orani.png)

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

- **Greedy coreset %25 → %1 arası görüntü AUROC'de pratikte bedava.** 4 kategori ortalaması 85.0 / 85.2 / 85.4 / 85.9. Fark gürültü seviyesinde.
- Bu arada kNN süresi 273 ms'den **4.7 ms'ye** iniyor (58× hız; CPU, görüntü başına). Bellek de aynı oranda küçülüyor.
- **Ama dikkat, lokalizasyonda bedava değil:** macaroni2'de (dokulu arka plan) %1'de AUPRO 83.2'den 71.1'e düştü. Diğer üç kategoride kayıp ≤3 puan.
  - Doku çeşitliliği yüksek sahnede %1'lik banka normal dokuların bir kısmını kaçırıyor. Arka plan yamaları da yüksek skor alıyor.
  - → Sadece OK/NOK kararı istiyorsan %1. Defekt haritası da önemliyse %5–10.
- **%0.1 çok agresif:** img −4.6, AUPRO −23.
- **Rastgele örnekleme her oranda daha kötü**, oran küçüldükçe fark açılıyor. %0.1'de rastgele −17 puan, greedy −4.6. Greedy'nin 'kapsama' garantisi tam olarak burada işe yarıyor.
- **Kural:** başlangıç olarak greedy %1–%10. Bellek/hız kısıtın yoksa %10, varsa %1.

### 3.2 Skorlama: k, Eq.7 yeniden ağırlıklandırma, görüntü skoru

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

- **k (en yakın k komşunun ortalaması):** k=3–5, AUPRO'yu +1 puan, img AUROC'yi +0.4 artırıyor. Küçük ama tutarlı bir kazanç. Resmi kodun segmentasyon konfigürasyonlarında k=3–5 kullanılmasının sebebi bu.
- **Eq.7 yeniden ağırlıklandırma** (makalede var, resmi kodda yok, anomalib'de var):
  - anomalib varsayılanı b=9 ile hiçbir şey değiştirmiyor (85.2 → 85.2).
  - b=3 ile −1.0 puan.
  - → anomalib'deki `num_neighbors` ayarıyla uğraşma.
- **sqrt (gerçek L2) vs karesel L2:** sıralama aynı olduğu için AUROC aynı. Resmi kod karesel kullanıyor, eşik değerleri ona göre ölçeklenir.
- **Görüntü skoru = max yerine top-k ortalaması:** ortalamada kötü (−0.8 ile −2.9). pcb1 ve candle'da biraz yardım ediyor, macaroni2 ve capsules'ta zarar veriyor. **Varsayılan 'max' doğru seçim.** Defekt küçükse ortalama onu sulandırıyor.

### 3.3 Katman seçimi

![Katman seçimi](figurler/katmanlar.png)

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| layer1 (n=1) | 88.1 | 99.0 | 29.1 | 96.3 | -9.2 | +1.3 | 88.1 | – | – | – | 6272 | 70.6 |
| layer2 | 83.9 | 97.6 | 45.4 | 83.1 | -2.0 | +0.0 | 96.1 | 72.2 | 95.4 | 71.9 | 1568 | 4.8 |
| layer3 | 77.8 | 93.2 | 27.8 | 66.4 | -8.1 | -16.7 | 93.4 | 66.5 | 85.7 | 65.6 | 392 | 0.4 |
| layer1+2 (n=1) | 96.5 | 99.2 | 30.9 | 96.0 | -0.9 | +1.0 | 96.5 | – | – | – | 6272 | 72.2 |
| layer2+3 (varsayılan) | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| layer1+2+3 | 91.5 | 99.4 | 51.4 | 93.9 | +5.6 | +10.8 | 95.5 | 87.3 | 97.2 | 86.0 | 6272 | 75.7 |

- **Tek başına layer3 kötü** (img −8, AUPRO −17): çözünürlüğü düşük (14×14), ImageNet'e çok yanlı.
- **Tek başına layer2 fena değil** (−2): varsayılana yakın.
- **layer1+2+3 en büyük ikinci kazanç:**
  - img AUROC +5.6, AUPRO **+10.8**, piksel AP +6
  - capsules: 77.7 → 87.3
  - macaroni2: 73.9 → 86.0
  - Bedeli: kNN süresi 16× (4.7 → 76 ms). layer1'in 56×56 ızgarası 4× daha fazla yama demek; aynı %1 oranında banka 4× büyük.
  - candle'da img AUROC'yi biraz düşürüyor (97.3 → 95.5). Makaledeki 'layer1 tespite zarar, segmentasyona yarar' bulgusu kolay kategorilerde geçerli.
- Sadece candle'da: layer1 tek başına AUPRO 96.3 (en iyi) ama img 88.1. layer1+2: 96.5 / 96.0.
- **Kural:** küçük defekt + karmaşık sahne → layer1+2+3 dene (ya da çözünürlüğü artır, §3.6). Basit ve hizalı parça → 2+3 yeterli.

### 3.4 Komşuluk (patch) boyutu p

![Komşuluk (patch) boyutu p](figurler/patch_boyutu.png)

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 | 85.9 | 98.1 | 41.6 | 85.5 | +0.0 | +2.4 | 94.0 | 75.9 | 95.3 | 78.3 | 1568 | 4.8 |
| p=3 | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| p=5 | 78.1 | 94.3 | 38.3 | 73.2 | -7.8 | -9.9 | 97.6 | 67.5 | 89.6 | 57.7 | 1568 | 4.8 |
| p=7 (n=1) | 96.0 | 97.7 | 16.4 | 91.9 | -1.3 | -3.0 | 96.0 | – | – | – | 1568 | 4.8 |

- **p=3 varsayılanı iyi.**
- **p=1** (komşuluk yok):
  - Ortalamada img AUROC aynı, AUPRO +2.4 (daha keskin harita).
  - Ama candle'da img −3.3.
  - macaroni2'de +4.4 (dokulu arka planda komşuluk ortalaması zararlı olabiliyor).
- **p=5 açıkça kötü:** img −7.8, AUPRO −10. 224 px'de 28×28 ızgarada 5×5 komşuluk çok geniş; küçük defekt ortalamada kayboluyor.
- p=7 (sadece candle): img 96.0 ama piksel AP 26.8'den 16.4'e çöküyor.
- Makaledeki 'p=5 segmentasyona iyi' bulgusu **320 px + kolay MVTec** için. Düşük çözünürlükte tersine dönüyor.

### 3.5 Öznitelik boyutu (target_embed_dimension)

![Öznitelik boyutu (target_embed_dimension)](figurler/boyut.png)

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 84.6 | 97.0 | 40.8 | 80.3 | -1.2 | -2.8 | 96.3 | 73.9 | 94.2 | 74.1 | 1568 | 1.0 |
| 256 | 85.1 | 97.3 | 43.3 | 79.9 | -0.8 | -3.2 | 96.6 | 78.0 | 92.2 | 73.5 | 1568 | 1.6 |
| 512 | 84.3 | 97.2 | 45.0 | 81.2 | -1.5 | -1.9 | 97.0 | 71.4 | 92.8 | 76.0 | 1568 | 2.7 |
| 1024 | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |

- 1024'ten 512, 256 ve 128'e inmek img AUROC'de −0.8 ile −1.5, AUPRO'da −2 ile −3 puan kaybettiriyor.
- Kazanç: kNN süresi 4.7 → 1.0 ms ve bellek 8× küçük.
- ReConPatch'in MVTec sonucuyla uyumlu: 1024 → 128'de −0.6.
- **Kural:** bellek kısıtın varsa önce coreset oranını düşür (neredeyse bedava), sonra boyutu. Boyutu düşürmek daha pahalı.

### 3.6 Backbone ve çözünürlük

![Backbone ve çözünürlük](figurler/backbone_cozunurluk.png)

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WRN50, 256→224 crop | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| ResNet18, 256→224 crop | 80.3 | 96.5 | 40.5 | 77.4 | -5.6 | -5.7 | 95.1 | 69.7 | 87.5 | 69.0 | 1568 | 4.6 |
| WRN50, 256 (crop yok) | 83.7 | 97.9 | 45.3 | 85.5 | -2.2 | +2.4 | 96.1 | 77.0 | 93.5 | 68.1 | 2048 | 7.4 |
| WRN50, 366→320 crop | 92.0 | 98.9 | 51.5 | 90.7 | +6.2 | +7.6 | 97.5 | 89.6 | 97.9 | 83.1 | 3200 | 19.5 |

- **Çözünürlük en büyük tek kazanç:** 256→224 yerine 366→320:
  - img AUROC **+6.2**, AUPRO **+7.6**
  - capsules 77.7 → 89.6, macaroni2 73.9 → 83.1, pcb1 94.6 → 97.9
  - Bedel: ~2× yama sayısı, kNN 4.7 → 19.5 ms, backbone süresi ~2×.
  - Literatürde de en tutarlı kazanç bu (Baitieva, Divide&Conquer, makale Tab. 4).
- **Crop'suz 256 (tam görüntü):** img −2.2, AUPRO +2.4.
  - Kenarlardaki defektler artık görülüyor, bu yüzden lokalizasyon iyileşiyor.
  - Ama arka plan da artıyor; macaroni2'de img −5.8.
  - Önemli: VisA'da center-crop bazı defektleri **kesiyor**. Kendi verinde crop yerine ROI'ye kırp.
- **ResNet18:** img −5.6, AUPRO −5.7. Ama bellek ve hız açısından çok daha hafif. Gömülü cihazda düşünülebilir (PatchCore-Edge'de MobileNetV2 ile benzer kayıp: `01_...md` §5.8).
- **Kural:** önce çözünürlüğü artır, sonra layer1 ekle. İkisi birlikte pahalı.
  - 320 px + layer1+2+3'ü birlikte denedim, 15 GB RAM'li makinede bellek yetmedi (OOM). Eğitim görüntüsünü 100'e indirince de yetmedi: bu kez 200 test görüntüsünün embedding'i (≈5.2 GB) sığmadı. Benim kodum test embedding'ini toptan tutuyor; üretimde test görüntüleri tek tek işlenir, orada sorun eğitim tarafıdır.
  - Sebep: layer1 ızgarası 80×80. Coreset öncesi ham banka 200 görüntü × 6400 yama × 1024-d × 4 bayt ≈ **5.2 GB**, ara tensörlerle 2–3 katı.
  - Çözüm: öznitelikleri parça parça çıkarıp coreset'i akan veriyle kurmak (Sequential/Mahalanobis PatchCore'daki gibi, `01_...md` §5.8), float16, daha az eğitim görüntüsü ya da GPU.

### 3.7 Coreset iç ayarları: projeksiyon boyutu ve tohum

| Ayar | img AUROC | pix AUROC | pix AP | AUPRO | Δ img AUROC | Δ AUPRO | img AUROC candle | img AUROC capsules | img AUROC pcb1 | img AUROC macaroni2 | banka | kNN ms/görüntü |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proj 16 (n=1) | 97.3 | 98.9 | 28.0 | 94.7 | +0.0 | -0.3 | 97.3 | – | – | – | 1568 | 4.7 |
| proj 32 | 83.5 | 97.5 | 44.5 | 80.3 | -2.4 | -2.8 | 96.9 | 72.8 | 91.7 | 72.5 | 1568 | 4.7 |
| proj 128 (varsayılan) | 85.9 | 97.4 | 45.3 | 83.1 | +0.0 | +0.0 | 97.3 | 77.7 | 94.6 | 73.9 | 1568 | 4.7 |
| projeksiyon yok (1024) | 85.0 | 97.3 | 45.4 | 82.1 | -0.9 | -1.0 | 97.8 | 76.0 | 94.0 | 72.2 | 1568 | 4.5 |
| seed 1 | 86.5 | 97.1 | 45.2 | 81.6 | +0.6 | -1.5 | 97.1 | 77.3 | 94.6 | 77.1 | 1568 | 4.7 |
| seed 2 | 85.7 | 97.7 | 45.3 | 83.3 | -0.1 | +0.2 | 97.4 | 76.2 | 95.1 | 74.3 | 1568 | 4.6 |

- Greedy coreset, uzaklıkları 128-d rastgele projeksiyonda hesaplıyor (hız için).
  - **Projeksiyonsuz (tam 1024-d) greedy daha iyi değil** (−0.9). Yani 128-d yaklaşımı kalite kaybettirmiyor.
  - 32-d'ye inmek −2.4 img, −2.8 AUPRO.
- **Tohum (seed) değişkenliği:** aynı ayar, farklı coreset tohumu → img AUROC −0.1 ile +0.6, AUPRO −1.5 ile +0.2 arası oynuyor. macaroni2'de tek tohumla 73.9 → 77.1!
  - **1 puandan küçük farklara anlam yükleme.** Zor kategorilerde birkaç tohumla tekrarla.
  - anomalib'deki SparseRandomProjection(eps=0.9) da benzer şekilde tohuma bağlı.

### 3.8 Kaç normal görüntü gerekir?

![Kaç normal görüntü gerekir?](figurler/egitim_sayisi.png)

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

- **1 görüntü bile bir şey yapıyor:** candle 90.3, pcb1 89.3. Ama zor kategoriler (macaroni2 64, capsules 68) neredeyse rastgele.
- **25 görüntü:** img −4.5, AUPRO −4.6. **50 görüntü:** −1.9 / −1.7. Sonrası yavaş iyileşme.
- **Kural:** prototip için 25–50 iyi görüntü yeterli. Üretim için 200+ topla, mümkünse farklı vardiya, ışık ve parti örnekleriyle (çeşitlilik sayıdan önemli).
- Az örnekte (n<10) sonuçlar çok oynak: macaroni2 n=2'de 45.1, n=1'de 64.2. Hangi görüntülerin seçildiği belirleyici ('How Low' makalesiyle uyumlu: prototipik örnek seçimi önemli).
- Az veride de bankayı coreset'lemek gerekmiyor (zaten küçük). Few-shot için AnomalyDINO (DINOv2) daha iyi bir seçenek (`04_...md`).

### 3.9 Anomali haritası Gauss yumuşatma σ

![Anomali haritası Gauss yumuşatma σ](figurler/sigma.png)

| σ | pix AUROC | pix AP | AUPRO |
|---|---|---|---|
| 0 | 98.23 | 45.33 | 86.50 |
| 1 | 98.26 | 45.40 | 86.57 |
| 2 | 98.31 | 45.49 | 86.68 |
| 4 | 98.38 | 45.50 | 86.63 |
| 6 | 98.35 | 45.15 | 86.05 |
| 8 | 98.24 | 44.47 | 85.16 |
| 12 | 97.82 | 42.10 | 82.82 |

- σ=2–4 tatlı nokta (resmi değer 4). σ=0 ile σ=4 arasında fark küçük (+0.2 AUPRO).
- **σ≥6 küçük defektleri sulandırıyor:** piksel AP ve AUPRO düşüyor (σ=12'de AUPRO −3.8). Piksel AUROC ise σ=4–6'ya kadar artıyor → piksel AUROC'ye göre σ seçme.
- Bu sadece harita/segmentasyon için. Görüntü skoru (max yama) σ'dan etkilenmiyor (resmi kodda σ yalnızca haritaya uygulanıyor).


## 4. Kirli eğitim verisi (kontaminasyon)

Senaryo: "normal" eğitim klasörüne fark edilmeden birkaç defektli görüntü karışmış. Gerçek hatlarda çok sık olur.

Deney: test setindeki anomali görüntülerinden eğitim setinin %5'i ve %10'u kadarını eğitime ekledim. İki şekilde ölçtüm:
- **overlap:** Eklenen görüntüler testte de duruyor. Aynı defekt bir daha gelirse ne olur?
- **no-overlap:** Eklenenler testten çıkarıldı. Benzer ama farklı defektler.

![kontaminasyon](figurler/kontaminasyon.png)

| örnekleyici | %0 | %5 overlap | %10 overlap | %5 no-overlap | %10 no-overlap | pix AUROC %10 overlap |
|---|---|---|---|---|---|---|
| greedy %10 | 85.2 | 76.0 | 67.2 | 84.3 | 83.4 | 75.9 |
| greedy %1 | 85.9 | 78.6 | 72.6 | 83.4 | 81.4 | 78.0 |
| random %10 | 82.1 | 81.4 | 80.1 | 82.2 | 81.4 | 94.1 |

**Yorum: literatürle birebir uyumlu (SoftPatch, NeurIPS 2022).**
- Greedy coreset tanım gereği *en uzak ve en farklı* yamaları seçer. Bankaya karışan defekt yamaları aykırı oldukları için **öncelikli olarak** seçilir.
- Sonuç: aynı tip defekt tekrar gelirse "bunu bankada gördüm" denir ve anomali skoru düşer.
- Rastgele örnekleme defekt yamalarını sadece oranları kadar seçer, bu yüzden çok daha dayanıklıdır.
- Temiz veride ise greedy daha iyi. Klasik bir ödünleşim (trade-off).
- Testten çıkarılan (farklı) defektlerde etki küçük. Hasar asıl, aynı defekt tipinin tekrarında ortaya çıkıyor. Endüstride en sık görülen defekt tipi de tam olarak bu.

**Pratik:**
1. Eğitim setini temizle (en yüksek skorlu %1–2 eğitim görüntüsüne göz at. Leave-one-out skorlama ile bunlar otomatik bulunabilir).
2. Veya SoftPatch / yama düzeyinde aykırı filtreleme kullan.
3. Veya kirlenme şüphesi varsa greedy yerine rastgele örneklemeyle ya da daha büyük banka ile karşılaştır.

## 5. Test zamanı kayma (drift): ışık, bulanıklık, gürültü, sıkıştırma, konum

Senaryo: banka temiz görüntülerle kuruldu (greedy %1), sonra hatta kamera veya ışık değişti. Test görüntülerinin tamamı (normal + anomali) bozuldu. Kategoriler: candle, pcb1, capsules (3 kategori ortalaması).

"Sadece normaller kaydı" sütunu: sadece normal görüntüler bozuldu, anomaliler temiz kaldı (kayma tek başına normalleri anomali gibi gösteriyor mu?). FP oranı: temiz normal skorlarının 95. yüzdeliği eşik alındığında bozulmuş normallerin alarm oranı (temizde tanım gereği ~%5).

![drift](figurler/drift.png)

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

**Yorum:**
- **"FP oranı" sütunu en önemli sütun.** AUROC bazı bozulmalarda (parlaklık, 5° rotasyon) neredeyse hiç değişmiyor. Çünkü normal ve anomaliler birlikte kayıyor, sıralama korunuyor.
- Ama **eşik sabit kaldığı için** normal görüntüler topluca alarm veriyor:
  - parlaklık ×1.2 → candle'da %62 (pcb1 ve capsules'ta %8–10)
  - hafif blur ve JPEG q30 → üç kategoride de %100
  - gürültü σ=10 → candle %100, capsules %88, pcb1 %7
- Hatta AUROC'yi koruyup eşiği bozan bir kayma, AUROC tablosunda **görünmez**. Sahada ilk gün patlayan şey bu.
- **Blur, 15° rotasyon ve agresif JPEG sıralamayı da bozuyor:** 3 kategori ortalamasında AUROC 65–71'e iniyor (candle'da JPEG ile 48, pcb1'de blur ile 38). Banka bu görünümleri hiç görmedi.
- Etki kategoriye göre çok değişiyor:
  - pcb1: hafif blur'da çöküyor (ince hatlar kayboluyor), gürültüye dayanıklı
  - candle: gürültü ve JPEG'de çöküyor (düz mumlu yüzeyde doku değişiyor), blur'a görece dayanıklı
- Literatürle uyumlu: Baitieva vd. drift altında AUPRO 84.5'ten 29.9'a düşüş raporluyor.

**Pratik:**
1. Kamera, ışık, odak ve sıkıştırma ayarlarını kilitle.
2. Beklenen küçük varyasyonları (±%10 parlaklık, ±5° açı) bankaya augmentation olarak ekle.
3. Eşiği periyodik olarak yeni normal görüntülerle yeniden kalibre et.
4. Normal skor dağılımını izle (drift alarmı). Ortalama skor kayıyorsa model değil, görüntü alma değişmiştir.

## 6. Eşik seçimi: gerçek hayatta ne kadar kaçırırsın?

Makaleler genelde ya AUROC raporlar ya da F1'i **test etiketlerine bakarak** seçilmiş en iyi eşikte verir. Sahada test etiketin yok, sadece normal görüntülerin var.

Deney:
- 200 eğitim görüntüsünü 160 eğitim + 40 normal doğrulama olarak böldüm (3 farklı bölme).
- Eşiği sadece doğrulama skorlarından seçtim.
- Test setinde FP (normal → alarm) ve kaçırma (anomali → geçti) oranlarını ölçtüm.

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

**Yorum:**
- **Normal-only eşikler** (doğrulama maks., 99p, ortalama+3σ, MAD):
  - Normal test görüntülerinde ~%4–5 yanlış alarm veriyor (beklendiği gibi).
  - Ama anomalilerin **yaklaşık yarısını kaçırıyor.**
  - Kategoriye göre çok değişiyor: pcb1'de 95p eşikle kaçırma %15, macaroni2'de %63.
- **Makalelerdeki F1-optimal eşik iki açıdan yanıltıcı:**
  1. Test etiketleriyle seçiliyor, sahada bu bilgi yok.
  2. VisA ve MVTec test setlerinin yarısından fazlası anomali. F1, anomali oranı bu kadar yüksekken "neredeyse her şeye alarm ver" eşiğini ödüllendiriyor. Zor kategorilerde F1-optimal eşik normallerin **%66 (macaroni2) ve %91'ine (capsules)** alarm veriyor!
  - Üretimde anomali oranı %0.1–1 olduğundan bu eşik kullanılamaz. F1max'ı bir sıralama metriği gibi oku, çalışma noktası olarak değil.
- **Eşik bir iş kararı.** Kaçırılan bir defektin maliyeti yanlış alarmın kaç katı? Buna göre doğrulama dağılımının daha düşük bir yüzdeliğini (95p, 90p) seç ve operatör kontrolüyle ayarla. 90p'de FPR %13, kaçırma %33.
- **İyi model > iyi eşik:** pcb1 (img AUROC 95) ile macaroni2 (72) arasındaki kaçırma farkı (15% vs 63%) eşik yöntemleri arasındaki farktan çok daha büyük. AUROC'yi artıran önlemler (çözünürlük, layer1, temiz veri, sabit görüntü alma) eşik ayarından daha etkili.
- 40 doğrulama görüntüsü az. "Maks" ve "99p" eşikleri tek bir aykırı normale çok duyarlı. Mümkünse 100–200 normal doğrulama görüntüsü ayır.

## 7. Literatürle karşılaştırma — tutarlı mı?

| Bulgu (bizim) | Literatür | Uyum |
|---|---|---|
| Greedy coreset %1–%25 arası neredeyse kayıpsız, %0.1'de belirgin düşüş | Makale Tab. 1: MVTec %25/%10/%1 → 99.1/99.0/99.0 img AUROC; %0.1 gibi agresif oranlarda düşüş | ✅ |
| Rastgele örnekleme greedy'den belirgin kötü, oran küçüldükçe fark açılıyor | Makale Fig. 5: greedy > öğrenilmiş proxy > random, fark küçük oranda büyüyor | ✅ |
| layer2+3 iyi bir varsayılan. Tek başına layer3 kötü. layer1 eklemek lokalizasyonu ve zor kategorileri iyileştiriyor | Makale Tab. 4: WRN101 1+2+3 piksel AUROC/PRO'da biraz daha iyi (98.4/95.0), görüntüde biraz kötü (99.2 vs 99.4). Heckler: katman seçimi kritik | ✅ (bizde 1+2+3 VisA'da görüntüde de ortalamada daha iyi) |
| p=3 tatlı nokta. p=5+ küçük defektte AP'yi öldürüyor | Makale Fig. 4: p=3 tespitte optimum; resmi segmentasyon konfigürasyonu p=5 (320px) piksel AUROC'yi artırıp img AUROC'yi düşürüyor | ✅ (bizde 224px'de p=5 her şeyi düşürdü) |
| Çözünürlük artışı (224→320) en büyük tek kazanç | Makale 320 ensemble; Baitieva: 128/256/512 → 88.3/91.6/94.1 | ✅ |
| k (komşu sayısı) ve Eq.7 yeniden ağırlıklandırma etkisi küçük (≤±1) | Resmi hazır modeller: k=3–5 piksel AUROC'yi biraz artırıp img AUROC'yi biraz düşürüyor. Resmi kod Eq.7'yi hiç uygulamıyor | ✅ |
| Az veri: 10–25 görüntüyle iyi bir başlangıç, 50+ ile doygunluğa yaklaşma | Makale Tab. S5 (MVTec 1/10/50-shot → 83.4/93.6/97.5); "How Low" çalışması | ✅ |
| Kirlenmede greedy rastgeleden daha hassas | SoftPatch: %10 gürültüde overlap senaryosunda PatchCore 0.740, random %1 0.896 | ✅ (aynı mekanizma) |
| Drift'te AUROC değil eşik/FP patlıyor | Baitieva: drift altında AUPRO 84.5 → 29.9 | ✅ |
| Piksel AUROC doygun, AP/AUPRO ayırt edici | AUPIMO makalesi, MVTec AD2 ve Baitieva: piksel AUROC yanıltıcı | ✅ |

Literatürden farklı ya da yeni olarak not ettiklerim:
1. **VisA'nın zor kategorilerinde layer1 eklemek ve çözünürlüğü artırmak görüntü AUROC'yi ~10–12 puan artırıyor** (capsules: layer1+2+3 77.7 → 87.3, 320 px 77.7 → 89.6; macaroni2: 73.9 → 86.0). Makaledeki MVTec deneylerinde bu etkiler ≤1 puan, çünkü MVTec'te tavana yakınsın. Kolay benchmark parametre etkilerini gizliyor.
2. **Görüntü skoru olarak top-k ortalaması kategoriye bağlı:** tekrarlayan nesnelerde (candle) bir miktar yardım ediyor, çok nesneli sahnede (capsules) zarar veriyor. Varsayılan "max" güvenli seçim.
3. **Coreset projeksiyon boyutu:** 32'ye indirmek AUPRO'yu birkaç puan düşürüyor. Projeksiyonsuz (tam 1024-d) greedy ise varsayılandan *daha iyi değil.* 128-d yaklaşımı yeterli.

