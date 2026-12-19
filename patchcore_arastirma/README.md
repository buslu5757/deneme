# PatchCore Anomali Tespiti — Araştırma Paketi

Bu klasör PatchCore hakkında üç şey topluyor: literatür (orijinal makale ve 20+ takip çalışması), parametrelerin ne işe yaradığı ve kendi koştuğum deneyler (VisA, CPU, ~100+ koşu).

## Nereden başlamalı?

| Dosya | İçerik | Süre |
|---|---|---|
| **Bu README → "En önemli 12 bulgu"** | Her şeyin özeti | 3 dk |
| [`01_literatur_ve_parametreler.md`](01_literatur_ve_parametreler.md) | Algoritma adım adım; resmi kod ile anomalib farkları; her parametrenin etkisi; orijinal makaledeki bütün tablolar; 20+ makalenin deney sonuçları | 25 dk |
| [`02_kendi_deneylerim.md`](02_kendi_deneylerim.md) | VisA üzerinde parametre taraması: coreset, katman, p, k, σ, çözünürlük, backbone, eğitim sayısı, kirli veri, test kayması | 15 dk |
| [`03_pratik_rehber.md`](03_pratik_rehber.md) | Kendi verinde hangi sırayla ayar yapacağın, bellek ve hız hesabı, eşik seçimi, anomalib kod örneği | 10 dk |
| [`04_karsilastirma_ve_kaynaklar.md`](04_karsilastirma_ve_kaynaklar.md) | PatchCore'un Dinomaly, EfficientAD, SimpleNet gibi yöntemlerle karşılaştırması; ne zaman başka yöntem seçmeli; repo, veri seti ve okuma listesi | 8 dk |
| [`05_tezler_ve_saha_tecrubeleri.md`](05_tezler_ve_saha_tecrubeleri.md) | **13 tez, 38 kullanıcı tecrübesi** (GitHub issue, blog, forum) ve **19 uygulamalı saha çalışması** (yarı iletken, X-ray, batarya, ilaç, PCB, tekstil, kablo, köprü, tıbbi); PatchCore'un nerede tuttuğu, nerede çöktüğü | 15 dk |
| `deneyler/` | Ham tablolar (`tablolar.md`), tüm koşuların ham sonuçları (`results.jsonl`), resmi modellerin sınıf bazında sonuçları | |
| `figurler/` | Grafikler | |
| `kod/` | Deney kodu + **kendi verin için tarama aracı** (`patchcore_tarama.py`) | |

## En önemli 12 bulgu

Önce literatür, sonra kendi deneylerim (VisA'nın 4 zor kategorisi: candle, capsules, pcb1, macaroni2; ayrıntı `02_...md`).

1. **Önce görüntü alma, sonra model ayarı.**
   - Banka temiz görüntülerle kuruldu, test görüntüleri bozuldu (candle, pcb1, capsules).
   - Işık %20 artınca AUROC neredeyse değişmedi, ama candle'da normal parçaların **%62'si** alarm verdi.
   - Hafif blur (σ=1.5) ve JPEG q30'da üç kategoride de normallerin **%100'ü** alarm verdi. 15° dönmede ikisinde %100.
   - Hassasiyet kategoriye göre değişiyor: pcb1 gürültüye dayanıklı (%7), candle değil (%100).
   - Kamera, ışık, odak ve sıkıştırmayı kilitle. Normal skor dağılımını izle.
2. **Çözünürlük en büyük tek kazanç.** 224 → 320 px: img AUROC +6.2, AUPRO +7.6 (capsules 78 → 90). Literatürde de en tutarlı bulgu bu.
3. **layer1 eklemek (layer1+2+3) zor sahnede çok iyi:**
   - img AUROC +5.6, AUPRO +10.8 (macaroni2 74 → 86).
   - Bedeli 16× daha yavaş kNN.
   - Kolay kategoride (candle) tespiti biraz düşürüyor.
4. **Greedy coreset %10 → %1 görüntü kararında bedava** (85.2 → 85.9), kNN süresinde 23× hızlı.
   - Ama dokulu arka planda haritayı bozabiliyor (macaroni2 AUPRO 83 → 71).
   - %0.1 fazla agresif.
   - **Rastgele örnekleme her zaman daha kötü.**
5. **Kirli eğitim verisi greedy coreset'in zayıf noktası:**
   - Eğitime %10 defektli görüntü karışınca aynı tip defektlerde img AUROC 85.2'den **67.2'ye** düştü. Rastgele örneklemede 80.1'de kaldı.
   - Greedy aykırı yamaları *öncelikle seçer* (SoftPatch makalesiyle birebir).
   - → Eğitim setini temizle.
6. **Makalelerdeki F1 sayısına aldanma.**
   - Sadece normal doğrulama görüntüleriyle seçilen gerçekçi eşikler (99p, ortalama+3σ) ~%5 yanlış alarmda anomalilerin **~%50'sini kaçırdı** (4 kategori ortalaması). Test etiketiyle seçilen "F1-optimal" eşik %8 kaçırıyor.
   - Ama o eşik zor kategorilerde normallerin %66–91'ine alarm veriyor. Test setlerinin yarısı anomali olduğu için F1 "her şeye alarm ver"i ödüllendiriyor (bkz. `02_...md` §6).
   - Eşik bir iş kararı. Kaçırma/alarm maliyetine göre seç, 100+ normal doğrulama görüntüsü ayır.
7. **Piksel AUROC yanıltıcı:** her kategoride ~97–99.5. Ama piksel AP %4 (macaroni2) ile %82 (pcb1) arasında. Lokalizasyonu AUPRO veya piksel AP ile değerlendir.
8. **Küçük ayarlar küçük etki:**
   - k=3–5: AUPRO +1
   - Eq.7 yeniden ağırlıklandırma: 0 ile −1
   - Hedef boyutu 1024 → 128: −1.2
   - σ (2–4 iyi; ≥6 küçük defekti siliyor)
   - top-k görüntü skoru: kötü
   - Coreset tohumu tek başına ±0.6 oynatıyor. **<1 puanlık farklara anlam yükleme.**
9. **p=3 komşuluk doğru.** p=5 224 px'de her şeyi düşürüyor (img −7.8). Makaledeki "p=5 segmentasyona iyi" bulgusu yalnızca 320 px'de geçerli.
10. **Kaç görüntü?** 25 iyi görüntüyle img −4.5, 50 ile −1.9. Prototip için 25–50, üretim için 200+ ve çeşitli görüntü.
11. **anomalib ≠ resmi PatchCore:**
    - anomalib'de `num_neighbors` k değil, Eq.7'nin b'si.
    - Boyut 1536 ve pooling yok.
    - `"wide_resnet50_2"` timm'in *racm* ağırlıklarını yüklüyor, makalenin ağırlığı `"wide_resnet50_2.tv_in1k"`.
    - Sayıları kıyaslarken bunu bil (`01_...md` §2.1).
12. **PatchCore'un sınırları:**
    - Mantıksal anomaliler (LOCO 80 vs EfficientAD 90).
    - Çok büyük veri ya da çok sınıf (Real-IAD'de OOM).
    - Gerçek zamanlı gömülü (32 ms vs 2 ms).
    - Few-shot: DINOv2 tabanlı AnomalyDINO daha iyi.
    - Bu durumlar için `04_...md`'deki karar tablosuna bak.

## Kaynaklar ve yöntem notu

- Literatür: orijinal makale ve 20+ takip makalesinin tam metinleri okundu (`01_...md` sonunda tam liste ve linkler).
- Temel ayarın 12 VisA kategorisi ortalaması: img AUROC 92.0, piksel AUROC 97.9, AUPRO 86.8. Literatürdeki VisA değeri 94.3–94.7; kurulum makul.
- Deneyler: CPU'da, timm WRN50 ağırlıklarıyla, kategori başına 200 eğitim görüntüsüyle yapıldı (makalede torchvision ağırlıkları ve tam eğitim seti var). Mutlak sayılar değil, **parametre değişikliklerinin yönü ve büyüklüğü** önemli.
- Her deneyi kendi verinde tekrarlamak için: `kod/patchcore_tarama.py` (bkz. `03_pratik_rehber.md` §6).

