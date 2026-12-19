# PatchCore — Tezler, sahadan uygulamalar ve kullanıcı tecrübeleri

## Tek bakışta: sahadaki gerçek
- **Benchmark'ta ~%99 olan AUROC gerçek veride ~%56–93'e iniyor.** Yer yer 0.99'u koruyor: kontrollü ilaç muayenesi 0.996, güneş hücresi 0.97.
- **1 numaralı sorun yanlış alarm.**
  - Ahşapta kesinlik 0.08, PCB pin hatalı sınıfında kesinlik 0.48.
  - %95 duyarlılıkta FPR %50–60 (batarya, kablo).
  - Sebepleri: ışık, arka plan, doğal aşınma ve doku.
- **2 numaralı sorun bellek ve süre.**
  - 2.000 ilaç görüntüsünde 20 GB RAM ve 5.5 s/görüntü.
  - 4K PCB'de 93 s/görüntü.
  - 100k görüntüde çöküyor.
  - anomalib v2.1.0'da bellek gerilemesi var (~30–40 GB).
- **İşe yarayan önlemler:**
  - ROI kırpma ve hizalama
  - Ürün tipi başına model
  - Sahadaki gerçek ışıkta toplanmış çeşitli normal veri
  - Gerçek defekt örnekleriyle eşik kalibrasyonu: bir tezde F1 %32'den %67'ye çıktı.
  - PatchCore + denetimli sınıflandırıcı (hibrit)
  - Yeni alanda DINOv2/v3 backbone ya da adaptör
  - Sürümleri sabitlemek
- Bu bulgular bizim kendi deneylerimizle (`02_...md`: drift, kontaminasyon, eşik) birebir örtüşüyor.

Bu dosyada üç kaynak türü var:
1. Üniversite tezleri (yüksek lisans, lisans bitirme, doktora)
2. Gerçek veri üzerinde PatchCore kullanan uygulamalı makaleler
3. anomalib/PatchCore kullanıcılarının GitHub issue, blog ve forumlarda anlattığı sorunlar ve çözümler

> ⚠️ **Kaynak notu:** Tez arşivlerinin çoğu (DiVA, Padova, Polito, Theseus, Leiden, METU) bu oturumun ağ proxy'sinde kapalıydı. Bu yüzden **tez sayıları özet ve arama sonucu alıntılarından** alındı, tam metinden doğrulanmadı. Linkler açık, akşam doğrudan PDF'leri açıp kontrol edebilirsin.

---

## 1. Tezler

### 1.1 Gerçek endüstriyel, tarımsal veya laboratuvar verisi (en değerlileri)

**1) İşlenmiş ahşapta defekt tespiti: PatchCore vs denetimli ResNet-18** — Arfvidsson & Brisendal, Linnaeus Üniversitesi (İsveç), ~2025 — https://lnu.diva-portal.org/smash/get/diva2:2104491/FULLTEXT01.pdf
- Bir fabrikadan işlenmiş ahşap görüntüleri. Üretime benzer test setinde 1.502 görüntü var.
- **Kontrollü test (PatchCore):** doğruluk 0.8116, kesinlik 0.6635, duyarlılık 0.9452, F1 0.7796.
- **Üretime benzer test:**
  - PatchCore: kesinlik **0.0787**, duyarlılık 0.8077 (**492 yanlış pozitif**).
  - Denetimli sınıflandırıcı: kesinlik 0.1605, duyarlılık 0.75.
  - **PatchCore + sınıflandırıcı birlikte:** kesinlik 0.35 (30 TP, 55 FP, 22 FN).
- **Ders:** Laboratuvardan üretime geçince kesinlik çöküyor; sebep yanlış alarmlar. PatchCore'u "aday bulucu", denetimli modeli "onaylayıcı" olarak birleştirmek FP'yi ciddi azaltıyor.

**2) Mikroakışkan çip görüntülerinde anomali tespiti: PatchCore vs PaDiM** — Pengmei Hao, Uppsala Üniversitesi, YL 2025 — https://uu.diva-portal.org/smash/record.jsf?pid=diva2:2002342
- WRN50 backbone. AUC: **PatchCore 0.7691**, PaDiM 0.5734 (PaDiM iyi ile kötüyü neredeyse ayıramamış).
- PaDiM çok daha fazla alarm üretmiş; PatchCore'un ısı haritaları daha kararlı.
- Hız: PaDiM 1.14 s/görüntü, PatchCore **7 s/görüntü**.
- PatchCore haritasının üstüne kural tabanlı bir eleme eklenmiş: 1.904 test görüntüsünden %21'i (401 çip) %88.78 doğrulukla ayıklanmış.
- **Ders:** Ham AUROC orta düzeyde kalsa bile, harita + basit kurallar iş görebiliyor.

**3) Tek tek ahududu kalite sınıflandırması** — M. J. Helbing, Padova Üniversitesi, 2025/26 — https://thesis.unipd.it/handle/20.500.12608/110924
- Konveyörden çekilen fotoğraflardaki meyveler tek tek segmente edilmiş. 7 yöntem karşılaştırılmış: PatchCore, STFPM, RD4AD, CFA, FastFlow, GANomaly, SuperSimpleNet.
- **PatchCore %87.88 AUROC**, 531 MB, 0.14 s/kutu. **STFPM %91.66**, 449 MB, 0.09 s/kutu.
  - Başka bir alıntıda boru hattının tamamı için 909 MB / 0.69 s veriliyor; PDF'den kontrol et.
- **Ders:** Ahududu defektleri *yaygın*; meyvenin bütünü bozuk görünüyor, tek bir lekeye indirgenemiyor. "En anormal tek yama = görüntü skoru" mantığı bu tip defektte zayıf kalıyor. Bu, PatchCore'un yapısal bir sınırı.

**4) Gıda üretim hattı otomatik muayenesi (tavuk nugget)** — Kalam Md Abul, Theseus (Finlandiya, uygulamalı bilimler üniv.) — https://www.theseus.fi/handle/11111/351395
- 2.257 görüntü (~%82 iyi / %18 defektli). PatchCore WRN50 ile 1.523 normal görüntüyle eğitilmiş.
- ROC-AUC **0.7827**, doğruluk %70.43. Defekt etiketi kullanan CNN'ler (ResNet50, EfficientNet-B0) daha iyi.
- **Ders:** Haritalar yanık, çatlak ve kaplama defektlerini yine de doğru yerde gösteriyor. Etiketli defekt verisi varsa denetimli model genelde kazanıyor.

**5) Gerçek bir endüstriyel kullanım senaryosu** — Zanardo, Padova, 2023/24 — https://thesis.unipd.it/handle/20.500.12608/74895
- Şirket verisinde PatchCore ve Reverse Distillation karşılaştırılmış. Sonuç "karışık": en belirgin anomaliler bulunmuş, en zor olanlar kaçırılmış. (Sadece özet okundu.)

**6) Tren pantograflarında anomali tespiti** — L. A. Pronk, Leiden (LIACS), lisans bitirme 2025 — https://theses.liacs.nl/pdf/2024-2025-PronkLALeviAri.pdf
- PatchCore vs GLASS, gerçek tren çatısı görüntüleri.
- PatchCore "daha çok anomali buluyor, karşılığında daha çok yanlış pozitif" veriyor. **Arka plan değişkenliği** PatchCore'u zorlamış. (Sadece özet okundu.)

**7) Üretim parçalarının otomatik görsel muayenesi** — İsveç bitirme projesi — https://www.diva-portal.org/smash/get/diva2:1883537/FULLTEXT01.pdf
- anomalib + WRN50. **Bellek yetmediği için** görüntüler 256×256'ya küçültülmek zorunda kalınmış.
- F1: PatchCore %32, PaDiM %29. Anormal görüntü klasörü eklenince (eşik ve normalizasyon için) PatchCore F1 **%67**'ye çıkmış.
- **Ders:** Bizim §6 eşik bulgumuzla aynı. Eşiği birkaç gerçek defekt örneğiyle kalibre etmek F1'i ikiye katlıyor.

**8) Silindir kapağı kalite muayenesi — anomalib modelleri karşılaştırması** — lisans bitirme, DiVA — https://www.diva-portal.org/smash/get/diva2:1985391/FULLTEXT01.pdf
- Konfigürasyon: `wide_resnet50_2`, layer2+3, coreset 0.1, num_neighbors 9 (anomalib varsayılanları).
- FastFlow ayırt etmede en iyi, DFKDE ve DFM en hızlı. **PatchCore en yüksek GPU belleği tepesine** sahip.

### 1.2 Yöntem, verimlilik ve dayanıklılık çalışmaları (MVTec üzerinde)

**9) Gömülü cihaz için verimlilik odaklı PatchCore** — F. Zahiri Koupaei, Politecnico di Torino, YL 2025 — https://webthesis.biblio.polito.it/35452/
- Bellek bankasına PCA ve K-Means sıkıştırma uygulanmış. Bellek "büyük ölçüde azalmış", doğrulukta "hafif düşüş" olmuş. (Özette sayı yok.)

**10) TinyML için optimize edilmiş görsel anomali modelleri** — Y. Ben Khalifa, Padova, YL ~2025 — https://thesis.unipd.it/handle/20.500.12608/86897
- Greedy coreset + kuantize PatchCore, bellek kısıtlı cihazlar için. Aynı grup sonra PatchCore-Lite'ı yayınladı (`01_...md` §5.8).

**11) PatchCore'un eksik veriye dayanıklılığı** — YL, DiVA, ~2025 — http://www.diva-portal.org/smash/get/diva2:1972017/FULLTEXT01.pdf
- MVTec'te rastgele piksel kaybı ve oval örtmeler (%15'e kadar), 5 farklı ResNet-50 varyantıyla test edilmiş.
- **Eksik bölgelerin kenarları büyük bir yanlış pozitif kaynağı.** Küçük delikler büyüklerden daha sorunlu kenar üretiyor.
- **Ders:** Görüntüde maske, ölü piksel veya dolgu (padding) varsa PatchCore oraları anomali sanar. Bizim `03_...md` §3b'deki dolgu uyarısıyla aynı.

**12) Denetimsiz anomali yöntemlerinin karşılaştırması** — DiVA — https://www.diva-portal.org/smash/get/diva2:1958411/FULLTEXT01.pdf
- PatchCore'un piksel AUROC'si neredeyse mükemmel, ama yeni augmentasyonlar altında "daha belirgin performans düşüşü" göstermiş. Bizim drift deneyimizle uyumlu.

### 1.3 Doktora ve ilgili çalışmalar

**13) İlaç kalite kontrolünde anomali tespiti (endüstriyel doktora)** — Niccolò Ferrari, Ferrara Üniversitesi, 2021–2024 — https://sfera.unife.it/handle/11392/2587174
- PaDiM ve PatchCore ilaç muayenesinde değerlendirilmiş. Bellek bankasına ve hazır ağa bağımlılığı azaltan değişiklikler öneriliyor.
- Yazarın 2026 tarihli **Mahalanobis PatchCore** makalesi (`01_...md` §5.8) bu tezin devamı.

Daha az ilgili olanlar (PatchCore yalnızca karşılaştırma için kullanılmış):
- Chalmers YL 2025: anomalib ile Raspberry Pi 5'e dağıtım — https://odr.chalmers.se/items/cf6ba91c-0527-4718-b308-ac4c478ae734
- Skövde: "Data-Centric AI for Industrial Quality Control"; PatchCore'a karşı EfficientAD ve FastFlow — https://his.diva-portal.org/smash/get/diva2:2084937/FULLTEXT01.pdf
- METU (Y. Soydan): hafif tek-sınıf sınıflandırma; PatchCore yalnızca ilgili çalışma olarak geçiyor — https://open.metu.edu.tr/bitstream/handle/11511/117413/ysoydan_thesis.pdf
- **Türkçe tez:** PatchCore üzerine bir tez bulunamadı. YÖK Ulusal Tez Merkezi'nin arama motoru dizini yok; "PatchCore", "anomali tespiti bellek bankası", "denetimsiz yüzey hatası" diye elle aramak gerekiyor.

### 1.4 Tezlerden çıkan ortak dersler
1. **Benchmark'tan sahaya geçince ~%99 AUROC → ~%77–88'e iniyor** (çip 0.77, nugget 0.78, ahududu 0.88).
2. **Sahadaki ana sorun yanlış alarm** (ahşapta kesinlik 0.08). Sebepler: arka plan değişkenliği, ışık ve poz farkı, maske kenarları.
3. **Bellek ve gecikme dağıtımın asıl maliyeti:** en yüksek VRAM, 7 s/görüntü, 256 px'e zorunlu küçültme. Birçok tez PCA, K-Means veya kuantizasyonla bankayı küçültmeye çalışıyor.
4. **Yaygın veya global defektte zayıf** (ahududu; burada STFPM kazanmış).
5. **Hibrit kurulum işe yarıyor:** PatchCore + denetimli sınıflandırıcı, ya da PatchCore haritası + kural tabanlı eleme. PatchCore'un en çok övülen yanları: defekt etiketi istememesi ve açıklanabilir ısı haritası.
6. Tezlerde tipik ayar anomalib varsayılanları: WRN50, layer2+3, %10, num_neighbors 9. Neredeyse hiçbiri çözünürlük veya katman taraması yapmamış, bu da sahadaki düşük sayıların bir kısmını açıklıyor olabilir (bkz. `02_...md` §3.3, §3.6).

---

## 2. Kullanıcı tecrübeleri: GitHub issue'ları, bloglar, forumlar

Kaynaklar: **AL** = anomalib (open-edge-platform/anomalib, eski adı openvinotoolkit/anomalib), **PCI** = resmi repo (amazon-science/patchcore-inspection).
- GitHub maddeleri issue/discussion sayfasının kendisinden okundu.
- Blog maddeleri proxy engeli yüzünden sadece arama alıntısından görüldü ("(alıntı)" ile işaretli).
- Reddit veya Stack Overflow'da işe yarar bir başlık bulunamadı.

### 2.1 Bellek ve hız — en sık şikâyet

| # | Kaynak | Ne oldu | Çözüm / tavsiye |
|---|---|---|---|
| 1 | [AL #2207](https://github.com/open-edge-platform/anomalib/issues/2207) | 1024×1024, 50–60 görüntü, 10–20 px defekt. Tiler (448/400) + coreset 0.01 ile OOM. | **Coreset oranını düşürmek OOM'u çözmez**: coreset'ten önce tüm embedding'ler GPU belleğine sığmalı. 60 görüntü = 3.840 karo. Çözüm: karo başına ayrı model (tiled ensemble) + center-crop kapalı. |
| 2 | [PCI #69](https://github.com/amazon-science/patchcore-inspection/issues/69) | Özel veride "Tried to allocate 44.75 GiB" (GPU 10.75 GiB). | Eğitim seti küçültülmüş. |
| 3 | [AL #203](https://github.com/open-edge-platform/anomalib/issues/203) | 7.8 GB GPU'da OOM; oran 0.01 de çözmedi. | `limit_train_batches: 0.5`. "3 GB, büyük veride PatchCore için büyük ihtimalle az." |
| 4 | [AL #282](https://github.com/open-edge-platform/anomalib/issues/282) | Eğitim coreset seçiminde "takılı kalmış" gibi duruyor. | Asıl sebep: CPU-only PyTorch kurulmuş. RTX 3090'da bile coreset "bir saat kadar" sürebilir. Test batch size'ı değiştirmek metrikleri bozar. |
| 5 | [AL #268](https://github.com/open-edge-platform/anomalib/issues/268) | Batch size 1 ile ~18.000 görüntünün çıkarımı **10 saatten fazla** sürmüş; CPU'da coreset ~1.5 saat. | PR #580 ile batch>1 düzeltildi. |
| 6 | [AL Disc. #1935](https://github.com/open-edge-platform/anomalib/discussions/1935) | PatchCore neden CPU ve RAM yiyor? | anomalib tam uzaklık matrisi hesaplıyor. faiss daha hızlı ama ONNX/OpenVINO export'u bozuyor. Parça parça (chunked) uzaklık önerilmiş. |
| 7 | [AL #2886](https://github.com/open-edge-platform/anomalib/issues/2886) | **v2.1.0'da bellek gerilemesi**: MVTec bottle v2.0.0'da ~2 GB, v2.1.0'da ~30–40 GB. | Sebep: bankanın döngüde `torch.cat` ile büyütülmesi. Geçici çözüm: v2.0.0'a sabitle. → **Sürüm numarasını sabitle, güncellemeden sonra belleği ölç.** |
| 8 | [AL #3038](https://github.com/open-edge-platform/anomalib/issues/3038) | PatchCore'da çoklu GPU yok (`devices: 1`). Coreset adımında OOM. | Yarım hassasiyet (PR #3047) belleği azaltıyor. |
| 9 | [AL #1848](https://github.com/open-edge-platform/anomalib/issues/1848), [#1500](https://github.com/open-edge-platform/anomalib/issues/1500) | ~100k normal görüntü (ahşap kaplama) çekirdeği çökertti. >1.000 görüntüde PaDiM OOM. | Bakımcı: "100k, PaDiM/PatchCore için çok fazla." EfficientAD, RD, STFPM öner; ya da **ürün tipi başına ayrı model**. |
| 10 | [PCI #66](https://github.com/amazon-science/patchcore-inspection/issues/66) | Docker içinde model yükleme ~20 dk (dışarıda hızlı). | Yanıtsız. |
| 11 | Sequential PatchCore (arXiv 2501.09579) | Büyük görüntülerde tüketici donanımında bellek taşması. | Coreset'i sırayla kur, uzaklığı 2048'lik parçalarla hesapla (12 GB TITAN V'de yetmiş). |
| 12 | [AL #3780](https://github.com/open-edge-platform/anomalib/issues/3780) | İddia edilen 1.46× hızlanma (61 → 42 ms) sabitlenmiş ortamda "gürültü içinde" çıktı, geri çekildi. | **Hız ölçümünü kendi yazılım yığınında yap.** |

**Ortak ders:** Bellek, coreset *öncesi* `görüntü sayısı × (çözünürlük/8)² × boyut` ile büyür. Oranı düşürmek bunu çözmez. İşe yarayanlar:
- daha az ya da daha küçük görüntü
- karo başına ayrı model
- parça parça uzaklık hesabı
- fp16
- doğru sürüm

Formül için bkz. `03_...md` §2. Bizim 320 px + layer1 denememiz de aynı sebepten OOM oldu.

### 2.2 Eşik, skor normalizasyonu ve yanlış alarm — sahadaki 1 numaralı dert

| # | Kaynak | Ne oldu | Çözüm / tavsiye |
|---|---|---|---|
| 13 | [AL #554](https://github.com/open-edge-platform/anomalib/issues/554) | Eşiği elle vermek isteyen kullanıcı. | Eşik değerleri **normalize edilmemiş** skor cinsinden. `LoadModelCallback` elle verilen eşiği sessizce eziyordu; ağırlıkları elle yükleyerek çözülmüş. |
| 14 | [AL #173](https://github.com/open-edge-platform/anomalib/issues/173) | Maskeler boş olunca adaptif eşik saçma çıkıyor, ısı haritaları bozuk. | Maske yoksa `task: classification`, `mask: null`. |
| 15 | [PCI #51](https://github.com/amazon-science/patchcore-inspection/issues/51) | Resmi değerlendirme betiği min-max ölçeklemeyi **test setinin üzerinde** yapıyor (test bilgisi sızıyor). | Eğitim/doğrulama min-max'ını kullan; eşiği iyi ve kötü görüntü içeren doğrulama setinde ayarla. Maskeleri nearest-neighbor ile yeniden boyutlandır. |
| 16 | [PCI #60](https://github.com/amazon-science/patchcore-inspection/issues/60) | İyi ve defektli görüntünün haritası aynı görünüyor. | Her harita kendi aralığında renklendiriliyor. Sabit ölçek kullan: `imshow(seg, vmin=0, vmax=1)`. |
| 17 | [PCI #111](https://github.com/amazon-science/patchcore-inspection/issues/111) | Normal görüntüler anomali çıkıyor. | Normal veriyi "ciddi artırmak" da yetmemiş (Ağu 2026 yorumu). Çözümsüz. |
| 18 | [AL #1848](https://github.com/open-edge-platform/anomalib/issues/1848) | Ahşap kaplama: doğrulama AUROC 0.905. Gerçekçi test (20.000 iyi + 2.000 kötü): doğruluk 0.32, duyarlılık 0.97, **kesinlik 0.09**. Doğal damar ve plaka köşeleri alarm vermiş (PaDiM; yazar diğer modellerin de farklı olmadığını söylüyor). | Daha çeşitli normal veri, ahşap türü başına model, haritaya değil skora bak. |
| 19 | [AL Disc. #2051](https://github.com/open-edge-platform/anomalib/discussions/2051) | Görüntü etiketi ve piksel maskesi çelişiyor. | Görüntü ve piksel skorları **ayrı** normalize ediliyor ve ayrı eşikleniyor. Otomatik eşikleri önce incele. |
| 20 | [AL #1192](https://github.com/open-edge-platform/anomalib/issues/1192), [#74](https://github.com/open-edge-platform/anomalib/issues/74) | 1280×1024 görüntü 256→224'e küçültülmüş: piksel AUROC **0.985** ama piksel F1 **0.179**. | Küçük defekt için girişi 384/512'ye çıkar. Bakımcı: "AUROC endüstride yanıltabilir." (Bizim `02_...md` §1 bulgusuyla aynı.) |

### 2.3 Kendi verinde kötü sonuç / makaleyle tutmayan sayılar

| # | Kaynak | Ne oldu | Sebep / çözüm |
|---|---|---|---|
| 21 | [AL #715](https://github.com/open-edge-platform/anomalib/issues/715) | Carpet img AUROC main dalında **0.404**, v0.3.6'da 0.987. | Test batch-size hatası + pooling değişikliği (PR #791 ile geri alındı). Grid'deki fark 256→224 center-crop atlanmasından. |
| 22 | [PCI #49](https://github.com/amazon-science/patchcore-inspection/issues/49) | faiss-gpu 1.6.3 ile skorlar makaledekinden "çok düşük". | faiss 1.5.3 makaleyi tekrar üretti. **faiss sürümünü sabitle** (conda ile kur). |
| 23 | [AL #285](https://github.com/open-edge-platform/anomalib/issues/285) | Özel veride piksel metrikleri 0.0. | Maskeler ikili (0/1) değil, ya da `ground_truth/bad` altındaki isimler eşleşmiyor. |
| 24 | [AL #1869](https://github.com/open-edge-platform/anomalib/issues/1869) | WRN50 yerine ConvNeXtV2-huge: sonuç "çok daha kötü". | Daha büyük ve daha yeni backbone daha iyi demek değil (bkz. `01_...md` §3). |
| 25 | [AL #3407](https://github.com/open-edge-platform/anomalib/issues/3407) | img AUROC hep 0.5. | Hiç ayrım yok demek → veri yükleme veya datamodule hatası ara. |
| 26 | [PCI #76](https://github.com/amazon-science/patchcore-inspection/issues/76) | Eğitim ve test çözünürlüğü farklı → kötü sonuç. | Kod `--imagesize`'ı zorlamıyor. **Eğitim ve test ön işlemesi birebir aynı olmalı.** |
| 27 | Beyond Academic Benchmarks (2503.23451) | Gerçekçi veride anomalib PatchCore düşüyor (LOCO 84.2, VAD 88.0). 512 px'de belleğe sığması için eğitimin %25'i örneklenmiş. | Yazarlar PatchCore'un dağılım kaymasına görece dayanıklılığını layer2+3 kullanıp layer1'den kaçınmasına bağlıyor. Bizim drift ve layer1 bulgularıyla birlikte düşün: layer1 lokalizasyona yarıyor, kaymaya hassasiyeti artırabilir. |

### 2.4 Export ve dağıtım (ONNX / OpenVINO)

| # | Kaynak | Ne oldu | Çözüm |
|---|---|---|---|
| 28 | [AL #967](https://github.com/open-edge-platform/anomalib/issues/967) | ONNX modeli ~**288 GB** ayırmaya çalışıyor. | Bankada `unsqueeze` + `cdist` dev bir tensör (2500×48000×1536) üretiyor. Matmul tabanlı özel cdist yaz, ya da .ckpt ile çalıştır. |
| 29 | [AL #3916](https://github.com/open-edge-platform/anomalib/issues/3916) | ONNX Runtime bankanın ikinci (transpoze) kopyasını tutuyor: 0.6 GB banka → 1.2 GB. | `F.linear`/Gemm + önceden hesaplanmış normlar (PR #3932). Fark en fazla 7e-7. |
| 30 | [AL #2303](https://github.com/open-edge-platform/anomalib/issues/2303) | Export sonrası her şey "anormal". | `cv2.resize` ile PIL resize farkı. Ayrıca export'ta `input_size` verilmemiş. |
| 31 | [AL #3726](https://github.com/open-edge-platform/anomalib/issues/3726) | ckpt 0.6645 (NG), ONNX 0.4667 (OK). | Asıl sebep export değil: `predict` modeli varsayılan `num_neighbors=9` ile yeniden kurmuş (eğitimde 2). **Hiperparametreleri kaydet ve yükle.** |
| 32 | [AL #2483](https://github.com/open-edge-platform/anomalib/issues/2483), [#3261](https://github.com/open-edge-platform/anomalib/issues/3261) | ONNX 0.4595 vs OpenVINO 0.2968; özel veride çalışma ortamları arasında fark. | Export edilen modelin içinde ön işleme zaten var; kendi normalizasyonunu ekleme (iki kez uygulanır). Kök sebep doğrulanmamış. |

**Ortak ders:** "Export skorları bozdu" şikâyetlerinin çoğu export'tan değil. Asıl sebepler: ön işleme farkı (resize kütüphanesi, çift normalizasyon) ve hiperparametre uyuşmazlığı. Export'tan sonra aynı 20 görüntüyle ckpt ve ONNX skorlarını yan yana karşılaştır.

### 2.5 Ön işleme ipuçları
- [AL #1500](https://github.com/open-edge-platform/anomalib/issues/1500): 200×5000 line-scan görüntüler kare resize ile bozulmuş. Kare olmayan `image_size` (örn. `[256, 320]`) kullan, ya da önceden karola.
- [AL #1401](https://github.com/open-edge-platform/anomalib/issues/1401): 8000×2000 görüntüde 256'lık karolama kazanç sağlamamış. Tiler callback olarak eklenmeli. Karolama "her zaman doğruluğu artırmaz".

### 2.6 Bloglar ve diğer kaynaklar (alıntı)
- **DefectVision kişisel blog** (şişe hattı, webcam) — https://choeyunbeom.github.io/machine%20learning/computer%20vision/defectvision-anomaly-detection
  - MVTec AD'de img AUROC %100, zor MVTec AD 2'de çoklu ışık altında **8–20 puan düşüş**.
  - Işık augmentasyonu *zarar vermiş*. Çözüm: eğitim görüntülerini gerçek ışık altında toplamak.
  - Benchmark'ta seçilen eşik webcam'de FP üretmiş; sahada çalışan bir `/calibrate` uç noktası eklenmiş.
- **Roboflow PCB rehberi** — https://roboflow.com/blog/patchcore-anomaly-detection
  - 40 normal PCB, 224 px, test 10 iyi + 10 kötü: AUROC PatchCore %81, FoundAD %80.
  - PatchCore daha az yanlış alarm veriyor ama daha çok kaçırıyor.
  - Işık, konum ve kabul edilebilir görünüm değişiklikleri de yüksek skor alıyor → normal varyasyonları doğrulama setine koy.
- **Edge Impulse FOMO-AD** — PatchCore + MobileNetV2: ~9–10 ms, ~1.5 MB RAM (araç tahmini). Eğitim ile sahadaki arka plan veya fikstür farkı anomali olarak skorlanıyor.
- **dev.to / dataroots** — https://dev.to/dataroots/anomaly-detection-in-images-using-patchcore-2l0j — Tıbbi görüntüde PatchCore'un çok küçük veriyle bile çalıştığı sonucuna varılmış.

### 2.7 Kullanıcı tecrübelerinden 8 pratik kural
1. **OOM = coreset öncesi bellek.** Oranı değil görüntü sayısını, çözünürlüğü veya karo stratejisini değiştir. Ya da ürün tipi başına model kur.
2. **Sürümleri sabitle** (anomalib, faiss, torch). Bellek ve sonuç sürümden sürüme ciddi değişmiş (#2886, PCI #49, #715).
3. **Eşik ham skor cinsinden.** Görüntü ve piksel eşikleri ayrı. Test setinde min-max yapma.
4. **Piksel AUROC'ye güvenme.** Piksel F1, AP veya AUPRO'ya bak. Küçük defektte girişi büyüt.
5. **Eğitim, test ve dağıtımda ön işleme birebir aynı olmalı:** resize kütüphanesi, boyut, crop ve normalizasyon.
6. **Export'tan sonra ckpt ile ONNX/OpenVINO skorlarını aynı görüntülerde karşılaştır.** Hiperparametreleri (num_neighbors vb.) kaydet.
7. **Normal varyasyonu topla:** gerçek ışık, vardiyalar, parti farkları. Augmentasyon her zaman yerini tutmuyor.
8. **~100k+ görüntü ya da çok sayıda ürün tipi varsa** bellek bankası yöntemleri yerine EfficientAD, RD veya Dinomaly düşün.


---

## 3. Sahadan uygulamalı makaleler (MVTec/VisA dışı gerçek veri)

19 çalışma bulundu. 14'ünün tam metni okundu (arXiv); 5'i yalnızca özetten. Kritik sayıların birkaçını PDF'den ayrıca kontrol ettim (MIIC, CXR-AD, LIBAD, Mahalanobis PatchCore).

### 3.1 Üretim / endüstri

| Çalışma | Veri | PatchCore sonucu | Kıyas | Ders |
|---|---|---|---|---|
| **MIIC: Yarı iletken SEM** — Barusco vd., Padova, 2025 ([2505.07576](https://arxiv.org/abs/2505.07576)) | 25.276 SEM görüntüsü (116 anomali) | img AUROC **93.33**, piksel AUROC 98.64, PRO 93.03 | CFA 99.01, FastFlow 97.63, STFPM 96.32; PatchCore 7 yöntemde 5. | Belleğe sığması için **eğitimin yalnızca %50'si** kullanılabildi. MVTec sıralaması yeni alana taşınmıyor. |
| **CXR-AD: Komponent X-ray** — Bai vd., 2025 ([2505.03412](https://arxiv.org/abs/2505.03412)) | 653 normal + 561 defekt, %87'si küçük defekt | img AUROC **56.58** (5 kategorinin 3'ünde rastgeleye yakın veya altında), piksel 74.78 | ONENIP 85.34; aynı tabloda PatchCore'un MVTec değeri 99.0 | Düşük kontrast, X-ray gürültüsü, küçük defekt, defekte benzeyen iç yapılar. 256 px'e küçültmek küçük defekti yok ediyor. |
| **LIBAD: Li-ion batarya elektrodu** — Thermo Fisher, 2026 ([2608.07958](https://arxiv.org/abs/2608.07958)) | 744 parça; görünür ışık + düşük çözünürlüklü X-ray | AUROC: VIS 0.842, X-ray 0.712, **VIS+X-ray 0.865**; FPR95 0.604 | Özel çok-modlu yöntemler 0.833–0.862 | Basit çok-modlu PatchCore, özel yöntemler kadar iyi. **%95 duyarlılıkta FPR >%50.** Yoğunluğa duyarlı coreset (DA-Core, %5 oran) standart %20'yi geçti ve %44 daha hızlı (13.1 ms). Greedy seçim seyrek/sınır özniteliklerini fazla örnekleyip yoğun normal varyasyonu az kapsıyor → FP. |
| **Mahalanobis PatchCore: İlaç ampul/şişe** — Ferrari vd., 2026 ([2605.27748](https://arxiv.org/abs/2605.27748)) | 3 özel üretim veri seti (her biri 2.6k–3.8k eğitim) | img AUROC ortalama **0.996** (0.992 / 0.998 / 0.998) | Bellek sınırlı akış varyantları 0.957–0.986 | Kontrollü ROI'de mükemmel. Ama 300 → 2.000 görüntüde RAM **8.34 → 20.46 GB**, gecikme **0.84 → 5.5 s/görüntü** (CPU). Akış Mahalanobis: 2.000 görüntüde 8.8 GB, 66 ms, AUROC 0.971. |
| **PCB pin yerleştirme** — OTH Regensburg / Siemens, 2026 ([2608.22937](https://arxiv.org/abs/2608.22937)) | YOLOv8 ile kesilmiş pin bölgeleri; 108 normalle eğitim | Endüstriyel: hatalı sınıfında kesinlik **0.481**, duyarlılık 0.897. Roboflow verisinde F1 0.824. | Denetimli U-Net + LR: kart seviyesinde ROC-AUC 0.990 | Etiketsiz olmasına rağmen "karşılaştırılabilir". Ama sahada çok yanlış alarm var, ve sonuç YOLO kırpmasının kalitesine bağlı. |
| **HiSIR-Net: 4K PCBA** — HUST / Siemens, 2025 ([2512.17296](https://arxiv.org/abs/2512.17296)) | 4K üretim görüntüleri, 305 defekt | piksel AUROC 0.846, AUPRO 0.749, **93.1 s/görüntü** | EfficientAD 0.861 / 12.8 s; HiSIR-Net 0.987 / 2.8 s | 4K'da çok yavaş. Işık ve yansıma değişimlerine tepki verip arka plan gürültülü harita üretiyor. |
| **Halı / tekstil** — Auckland Üniv., 2024 ([2407.18450](https://arxiv.org/abs/2407.18450)) | 4 halı tipi, tip başına 300 normal (512 px → 256) | AUPRO 0.76–0.97, F1 0.55–0.64 (tek sınıf) | STFPM ve RD genelde daha iyi | Hafif renk tonu farkı ve ince çizgisel defektleri bütün yöntemler kaçırıyor. GPU'da en hızlı (0.148 s), **CPU'da 0.883 s** (kNN). |
| **CableInspect-AD: Enerji hattı kablosu** — Mila / Hydro-Québec, 2024 ([2409.20353](https://arxiv.org/abs/2409.20353)) | Robot videosu, 4.798 görüntü | 100 örnekle F1 0.75, **FPR 0.55**, AUROC 0.78. Eşik sadece eğitim setinden seçilmiş (beta-prime). | CogVLM2 AUROC 0.86, FPR 0.04; WinCLIP 0.70 | Arka plana hassas; kabloya kırpmak varyansı azaltıyor. Uzmanların defekt saymadığı doğal aşınma modeli şaşırtıyor. |
| **Güneş hücresi EL** — SiliconPV 2022 (özet) | 3 EL veri seti | polikristal EL'de AUROC **0.97** | – | Az eğitim verisi istemesi yeni hücre tipleri için avantaj. |
| **Kaynak yüzeyi** — Can Tho Üniv. 2026 (özet) | ~5.451 kaynak ROI | PatchCore-Lite img AUROC 0.8978 | FastFlow daha düşük | – |

### 3.2 Altyapı / ulaşım
- **3DMulti-FPFHI: Köprü ve tünel LiDAR** — Oxford / Cambridge, 2025 ([2502.05779](https://arxiv.org/abs/2502.05779))
  - PatchCore'un bellek bankası mantığı CNN özniteliği yerine elle tasarlanmış 3D özniteliklerle (FPFH + yoğunluk) kullanılmış.
  - Gerçek kemer köprüde çatlak F1 en fazla **0.289**; düz FPFH ile 0.
  - Hava ve nem zamanla yansıtıcılığı değiştiriyor. "Normal test noktası bankadakine benzer" varsayımı bozuluyor ve yanlış tespit üretiyor.
- **Rail-PatchCore: Demiryolu makası** — Applied Intelligence 2025 (özet): kalabalık arka planı bastırmak için PatchCore'a öznitelik yeniden yapılandırma ve dikkat eklenmiş.
- **Tren pantografı** (Leiden lisans tezi, §1.1-6): arka plan değişkenliği sorunu.

### 3.3 Tıbbi görüntüleme

| Çalışma | Sonuç | Ders |
|---|---|---|
| **BMAD benchmark** ([2306.11876](https://arxiv.org/abs/2306.11876)) | Beyin MRI img AUROC **91.55** (en iyi), retina OCT 91.50 (en iyi), OCT2017 98.56; ama karaciğer BT 60.40, göğüs röntgeni 75.17 (en iyi 83.24), histopatoloji 69.34 | Genelde ilk 3'te. Görüntü seviyesinde güçlü, **lokalizasyonu "çok kaba".** |
| **IL-PatchCore + SWAG** — Güney Dakota Üniv., 2025 ([2511.03912](https://arxiv.org/abs/2511.03912)) | ROC-AUC: pnömoni 0.683 → 0.897, COVID 0.949 → 0.998, beyin MRI 0.604 → 0.727 | Düz ImageNet öznitelikli PatchCore pnömonide zayıf. Kazancın çoğu, öznitelikleri alana uyarlayan **küçük adaptör katmanlarından** geliyor (yalnız ısınma ile 0.882). |
| **Beyin görüntülemede büyük ölçekli benchmark** — Tübingen, 2025 ([2512.01534](https://arxiv.org/abs/2512.01534)) | BraTS AUPRC: T1 0.223, T2 0.347 (diffüzyon 0.638) | Bellek bankası sadece 92 hacimden kurulabilmiş ve **~3 gün** sürmüş. Küçük ve düşük kontrastlı lezyonları (MS) kaçırıyor. Ama farklı tarayıcılara daha dayanıklı, sağlıklı taramada FP daha düşük. Yanlış alarmlar yaş ve cinsiyete göre değişiyor. k=1 en iyi. |
| **SADUSI ultrason** — Augsburg, 2026 ([2610.09677](https://arxiv.org/abs/2610.09677)) | piksel AUROC: DINOv3 ile 0.82–0.83, WRN50 ile 0.77–0.80. Diffüzyon yöntemleri 0.56–0.72, EfficientAD ~0.50. | Test edilen yöntemlerin en iyisi. Ama maksimum F1 sadece 0.14–0.40; normal anatomi patolojiye çok benziyor. |
| **Göğüs röntgeni için bölgesel + global PatchCore** — KSII 2024 (özet) | – | Afin hizalama + bölge bazlı PatchCore + maskeleme. Hizalama burada da kritik. |

### 3.4 Dış mekân (sentetik ama öğretici)
- **MIAD** (SenseTime, [2211.13968](https://arxiv.org/abs/2211.13968)): ortalama img AUROC 0.73 (DRAEM 0.85, RD 0.82).
  - %1 FPR'de duyarlılık sadece **0.14**. Kaynakta AUROC 0.95 iken duyarlılık 0.22.
  - **2.000'den büyük eğitim setleri GPU belleğine sığmamış.**

### 3.5 Sentez: PatchCore nerede iyi, nerede kötü?

**İyi çalıştığı yerler:**
- Sabit, hizalı çekim ve iyi tanımlı normal görünüm: ilaç ampulleri (0.99+), güneş EL (0.97), kırpılmış PCB pinleri, beyin MRI ve OCT'de görüntü seviyesi tespit.
- Defektin nadir olduğu, etiketlemenin pahalı olduğu durumlar. 100–300 normal görüntüyle başlanabiliyor.
- Yeni bir alanda en iyi "ilk deneme" (baseline): ultrason, BMAD, batarya.

**Zayıf kaldığı yerler:**
- X-ray ve SEM gibi düşük kontrastlı, gürültülü modaliteler + küçük defekt (CXR-AD 56.6).
- İnce veya renk tonu defektleri (tekstil).
- Küçük ve düşük kontrastlı tıbbi lezyonlar (pnömoni, MS, histopatoloji, karaciğer).
- Dış mekân ve değişken arka plan (kablo, pantograf, köprü, MIAD).
- Genel olarak piksel seviyesinde lokalizasyon ("kaba").

**Tekrar eden dersler (bizim deneylerle birlikte):**
1. **Sahada belirleyici olan AUROC değil, düşük FPR'deki duyarlılık.**
   - Saha değerleri: LIBAD FPR95 >%54, MIAD %1 FPR'de duyarlılık 0.14, kablo FPR 0.55, ahşap kesinliği 0.08.
   - Bizim eşik deneyimiz (`02_...md` §6) aynı şeyi gösteriyor.
2. **Bellek ve gecikme normal veri miktarıyla büyüyor.**
   - Örnekler: 20 GB / 5.5 s (2.000 ampul), 3 gün (92 MRI hacmi), eğitimin %50'si (SEM), >2.000 görüntüde OOM (MIAD), 93 s (4K).
   - Çözümler: akan coreset, yoğunluğa duyarlı coreset, ürün başına model, ROI kırpma.
3. **Coreset seçimi önemli.** Greedy seçim aykırıları seviyor. Bunu bizim kontaminasyon deneyimiz de gösterdi; LIBAD'da da yoğun normal varyasyonu az kapsadığı için FP üretti. Yoğunluğa duyarlı seçim %5 bellekle daha iyi sonuç verdi.
4. **ImageNet öznitelikleri yeni alanda bir boşluk bırakıyor.** En büyük kazançlar şunlardan geldi:
   - alan adaptörleri (göğüs röntgeni)
   - DINOv3 backbone (ultrason, batarya)
   - alana özel öznitelikler (LiDAR)
5. **Girdiyi kontrol et.** ROI kırpma, hizalama (göğüs röntgeni afin, PCB'de YOLO kırpma) ve arka planı atma (kablo) varyansı sürekli azaltıyor. 224/256'ya küçültmek küçük defekti kaybettiriyor.
6. k=1 ve MVTec'teki varsayılan yama ayarları yeni alana genelde iyi taşınıyor.
   - Asıl yanlış alarm kaynağı "zararsız varyasyon": aşınma, ışık, nem, hasta demografisi.

