# Kod

| Dosya | Ne işe yarar |
|---|---|
| `patchcore_tarama.py` | **Kendi verin için** bağımsız parametre tarama aracı (MVTec klasör formatı). Bkz. `../03_pratik_rehber.md` §6. |
| `pc.py` | Deneylerde kullanılan sade PatchCore yeniden-uygulaması (resmi `patchcore-inspection` ile aynı mantık: WRN50 layer2+3, 3×3 komşuluk, adaptive-avg-pool 1024-d, approx. greedy coreset + 128-d random projeksiyon, faiss L2, max görüntü skoru, bilinear upsample + Gauss σ=4). `run(...)` fonksiyonu her parametreyi argüman olarak alır; AUROC, F1max, pixel AUROC/AP ve AUPRO@0.3 döndürür. |
| `prep.py` | VisA'yı (split_csv/1cls.csv) kategori başına `.npz`'ye çevirir (256 ve 366 px, kategori başına en fazla 200 eğitim görüntüsü, seed 0). |
| `sweep.py` | İlk (candle) tam tarama — katman, p, σ, k, Eq.7, oran, örnekleyici, boyut, backbone, çözünürlük, n_train... |
| `sweep2.py` | Hafifletilmiş tarama (capsules, pcb1, macaroni2). Bellek birikimi yüzünden pcb1'de OOM oldu. |
| `sweep3.py` | `sweep2`'nin kaldığı yerden devamı: tamamlanmış koşuları atlar, her kategoriyi ayrı süreçte koşar (`python sweep3.py pcb1`, `... macaroni2`, `... others`). |
| `threshold.py` | Eşik seçimi deneyi: 160 eğitim + 40 normal doğrulama; doğrulama yüzdelikleri, ortalama+3σ ve MAD eşiklerini test etiketiyle seçilen F1-optimal eşikle karşılaştırır. |
| `fill.py` | `tablolar.md`'deki tabloları `02_kendi_deneylerim.md` şablonuna yerleştirir. |
| `contam.py` | Eğitim kümesine anomali karışması (kontaminasyon) deneyi. |
| `robust.py` | Test zamanı kayma (parlaklık, blur, gürültü, JPEG, rotasyon, öteleme) deneyi. |
| `analyze.py` | `results.jsonl` → `../deneyler/tablolar.md` + `../figurler/*.png`. |

Yeniden üretmek için (CPU'da ~3-4 saat):

```bash
pip install torch torchvision timm faiss-cpu scikit-learn scipy opencv-python-headless matplotlib
# VisA: https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (+ split_csv/1cls.csv, VisA github reposundan)
python prep.py /yol/VisA ../data/visa_npz
python sweep.py; python sweep2.py   # sonuçlar results.jsonl'a eklenir
for c in pcb1 macaroni2 others; do python sweep3.py $c; done
python contam.py; python robust.py; python threshold.py
python analyze.py ..  # tablolar + figürler
```

Not: `pc.py` veriyi `../data/visa_npz`, ağırlıkları `../weights`, önbelleği `../cache` altında arar (betik klasörüne göre).
Ağırlık olarak timm'in `wide_resnet50_racm-8234f177.pth` dosyası kullanıldı (makalede torchvision V1 vardı).
