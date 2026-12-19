# Kod

| Dosya | Ne işe yarar |
|---|---|
| `patchcore_tarama.py` | **Kendi verin için** bağımsız parametre tarama aracı (MVTec klasör formatı). Bkz. `../03_pratik_rehber.md` §6. |
| `pc.py` | Deneylerde kullanılan sade PatchCore yeniden-uygulaması (resmi `patchcore-inspection` ile aynı mantık: WRN50 layer2+3, 3×3 komşuluk, adaptive-avg-pool 1024-d, approx. greedy coreset + 128-d random projeksiyon, faiss L2, max görüntü skoru, bilinear upsample + Gauss σ=4). `run(...)` fonksiyonu her parametreyi argüman olarak alır; AUROC, F1max, pixel AUROC/AP ve AUPRO@0.3 döndürür. |
| `prep.py` | VisA'yı (split_csv/1cls.csv) kategori başına `.npz`'ye çevirir (256 ve 366 px, kategori başına en fazla 200 eğitim görüntüsü, seed 0). |
| `sweep.py` | İlk (candle) tam tarama — katman, p, σ, k, Eq.7, oran, örnekleyici, boyut, backbone, çözünürlük, n_train... |
| `sweep2.py` | Hafifletilmiş tarama (diğer kategoriler + 12 kategori temel koşular). |
| `contam.py` | Eğitim kümesine anomali karışması (kontaminasyon) deneyi. |
| `robust.py` | Test zamanı kayma (parlaklık, blur, gürültü, JPEG, rotasyon, öteleme) deneyi. |
| `analyze.py` | `results.jsonl` → `../deneyler/tablolar.md` + `../figurler/*.png`. |

Yeniden üretmek için (CPU'da ~3-4 saat):

```bash
pip install torch torchvision timm faiss-cpu scikit-learn scipy opencv-python-headless matplotlib
# VisA: https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (+ split_csv/1cls.csv, VisA github reposundan)
python prep.py /yol/VisA ../data/visa_npz
python sweep2.py      # sonuçlar results.jsonl'a eklenir
python contam.py; python robust.py
python analyze.py ..  # tablolar + figürler
```

Not: `pc.py` veriyi `../data/visa_npz`, ağırlıkları `../weights`, önbelleği `../cache` altında arar (betik klasörüne göre).
Ağırlık olarak timm'in `wide_resnet50_racm-8234f177.pth` dosyası kullanıldı (makalede torchvision V1 vardı).
