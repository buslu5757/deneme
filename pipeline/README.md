# audi_story_v3 – işlem hattı

Kaynak: IMG_4622.mov (HEVC 10-bit HLG, 187 kare @30fps). GPU yok, her şey CPU'da çalıştı.

1. **HDR→SDR kareler**: `zscale=t=linear:npl=110 → tonemap=hable:desat=0 → bt709` (720x1280 PNG).
2. **Silecek maskesi (SAM2.1-b, ultralytics)**: `sam_wiper_track.py` – kare 80'de her silecek için
   3 pozitif + 2 negatif nokta; video takibi 80→187 ve 80→1 (ters sıralı) yönde. Crop: x=40,y=540,520x280.
   Maske 11px genişletildi. Kare 66–105 arasında silecek kolunun kaldığı cam bölgesi de maskeye eklendi
   (sileceğin alt yarısı aşağı/sola süpürülerek, cam ∩ araba maskesiyle sınırlı).
3. **Video inpainting (ProPainter)**: tüm 187 kare + kare 60–110 için genişletilmiş maskeyle ikinci geçiş.
   Park hâlindeki silecekler de dahil tüm silecekler silindi → kesinti/açı atlaması yok.
4. **Yol/araba segmentasyonu (SAM2 video)**: `runvid.py` – araba (5 nokta) ve çamurlu yol (5 nokta), 187 kare.
5. **Kar**: `snowfx.py` – yolun kendi dokusundan türetilmiş kar (tekerlek izleri, taşlar, gölgeler kaynak
   videodan geldiği için kareler arası tutarlı). Araba maskesi korunur, altına temas gölgesi eklenir,
   far ışığı rengi kara yansıtılır, yol kenarındaki çamur yığınlarına hafif kar serpilir.
   Yol maskesi zamanda [0.25,0.5,0.25] ile yumuşatıldı.
6. **Final** (`final.py` sonrası ffmpeg): setpts×300/187 + minterpolate(mci,aobmc,bidir) 30fps,
   lanczos 1080x1920, cas=0.5, önceki curves/eq/colorbalance, H.264 High CRF16, sessiz, tam 300 kare.

## v4 (karsız)
`python3 final.py nosnow` → sadece silecekler silinir, yol orijinal kalır. Aynı ffmpeg derecelendirmesi. Çıktı: audi_story_v4.mp4

## v5 (cam sabitleme)
Silecek silinse de camdaki ıslaklık deseni süpürülerek değişiyordu. `glass_track.py` ön camı SAM2 ile takip eder (kare 60–110), `glass_fix.py` kare 64 (silmeden önce) ve 106 (sonra) camlarını araba gövdesindeki LK izleriyle bulunan homografiyle her kareye oturtup smoothstep ile çapraz geçiş yapar. Süpürme çizgisi kalmaz. Çıktı: audi_story_v5.mp4

## v6 (farlar)
`headlight_fx.py`: araba maskesi içinde parlak+sarı pikseller = yanan LED. Çekirdek soğuk beyaza çekilir, lambanın hemen dışında ince koyu halka (keskin siluet), 4 yarıçaplı yumuşak bloom (screen blend). v5 karelerine bloom=1.0 ile uygulandı. Çıktı: audi_story_v6.mp4
