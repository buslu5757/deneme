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
| `deneyler/` | Ham tablolar (`tablolar.md`), tüm koşuların ham sonuçları (`results.jsonl`), resmi modellerin sınıf bazında sonuçları | |
| `figurler/` | Grafikler | |
| `kod/` | Deney kodu + **kendi verin için tarama aracı** (`patchcore_tarama.py`) | |

## En önemli 12 bulgu

<!-- BULGULAR -->
