Nachi MZ07 robotla freze işleme için bir G-code → Nachi robot programı çeviricisi ve 3B simülatör yap. Arayüz ve açıklamalar Türkçe olsun. Bu aşamada gerçek robota bağlanma; yalnızca simülasyon ve dosya üretimi.

## 0. ÖRNEK DOSYALAR
Örnek G-code'lar GitHub'da: buslu5757/deneme reposu, claude/relaxed-allen-ie7awo dalı, nachi-mz07/ornekler/ klasörü.
- O1001_HAVUZ.nc (T1, havuz) ve O1002_PAH.nc (T2, pah)
- Yanında yoksa indir: git clone --filter=blob:none --no-checkout --single-branch -b claude/relaxed-allen-ie7awo https://github.com/buslu5757/deneme.git kaynak, sonra kaynak klasöründe: git sparse-checkout set nachi-mz07 ve git checkout
- Projeyi ayrı, yeni bir klasörde kur ve iki dosyayı onun ornekler/ klasörüne kopyala. deneme reposundaki videolara dokunma.
- Bu iki dosyayı değiştirme; test girdisi olarak kullan. SolidCAM'den (standart FANUC 3 eksen postu, mm) alınan başka dosyalar da yüklenebilsin.

## 1. İŞ
- Parça: 200x200x200 mm sarı kestamit (döküm PA6), yaklaşık 9 kg.
- Üst yüzün ortasında 100x100x30 mm havuz, köşe radyüsü R10.
- Havuz ağzında ve parçanın üst dış kenarlarında 2x45° pah.
- İş sıfırı (G54): üst yüzün merkezi, Z yukarı.
- Parça robot tabanıyla aynı düzlemde: merkez X=450, Y=0, üst yüz Z=200 (robot makine koordinatı, mm). Ayarlanabilir olsun.

## 2. TAKIM (varsayım, ayarlanabilir olsun)
- Spindle ~3 kg, 18.000 dev/dk; ekseni flanş ekseniyle aynı.
- T1: Ø10 tek ağızlı parmak freze, kesme boyu en az 32 mm. T2: 90° sivri uçlu pah takımı, en az Ø8.
- Flanştan takım ucuna 200 mm. Takım değişimi elle; her takım ayrı program.

## 3. ROBOT: Nachi MZ07-01, 6 eksen, CFD kontrolcü, yere montaj
- Erişim 723 mm, bilekte en fazla 7 kg.
- Geometri (mm): taban→J2 yükseklik 345, J1→J2 yatay 50, üst kol 330, dirsek ofseti 45, ön kol 340, J5→flanş 73.
- Limitler (derece): J1 ±170, J2 -135/+80, J3 -136/+270, J4 ±190, J5 ±120, J6 ±360.
- Hızlar (derece/s): J1 450, J2 380, J3 520, J4 550, J5 550, J6 1000.
- DİKKAT: Nachi'nin J2/J3 sıfır noktası ve işareti URDF modellerinden farklı olabilir. Dönüşümü tek yerde, ayarlanabilir tut; doğrulanana kadar arayüzde ve README'de "doğrulanmadı" diye göster.

## 4. MİMARİ (Python çekirdek + tarayıcıda Three.js arayüz)
1. G-code okuyucu: G0/G1/G2/G3 (I,J,K ve R, helis ve tam daire dahil), G17/18/19, G20/21, G90/91, G40, G49, G43, G54, G80, delik çevrimleri, F, S, T, M3/M5/M6/M8/M9/M30, modal davranış, parantezli yorumlar. Tanınmayan kodu sessizce atlama; satır numarasıyla hata ver.
2. Yol: yayları ayarlanabilir kiriş hatasıyla (varsayılan 0,02 mm) doğrulara böl. F mm/dk → mm/s çevir.
3. Kinematik: ileri ve ters kinematik, tüm çözümler, sürekli eklem yolu seçimi. Takım ekseni etrafındaki serbest dönüşü limitlerden ve tekillikten kaçmak için kullan.
4. Kontroller: erişim, eklem limiti, eklem hızı, bilek tekilliği, kol/spindle/takım ile parça/tabla çarpışması, G0 ile malzemeye girme. Hata varsa robot dosyası üretme; sorunlu G-code satırını göster.
5. Post: robottan bağımsız ortak hareket listesi, üstünde Nachi postu. İleride FANUC LS eklenebilsin.
6. Simülasyon: robot, spindle, parça ve takım yolu; oynat/durdur, hız, satır satır ilerleme; malzeme kaldırma (yükseklik haritası yeterli); eklem açıları ve uyarılar. Resmi mesh yoksa ölçüleri doğru basit gövdeler kullan.

## 5. NACHI POSTU (SLIM robot dili)
- Düz metin kaynak dosya. Ad biçimi ROBOTTIPI-A.001 (ör. MZ07-01-A.001); uzantı program numarasıdır. Robot tipi kısmı kontrolcünün PROGRAM klasöründen doğrulanmalı, ayar olsun.
- Kontrolcüde Service Utilities > 9 Program Conversion > 8 Language ile derlenir.
- Doğrusal hareket: MOVEX A=1,M1X,L,(X,Y,Z,r,p,y),S=30,H=1,MS
- X,Y,Z robotun MAKİNE koordinatındadır; G54 noktalarını robot koordinatına çevir.
- r,p,y = Z, Y, X etrafında dönüş; sıra Roll, Pitch, Yaw. Dik aşağı takım: (0,0,180). Takım ekseni etrafındaki dönüş kullanılırsa bu değerler değişir.
- İlk hareket eklem olarak verilir: MOVEX A=1,M1J,P,(j1,j2,j3,j4,j5,j6),R=5.0,H=1,MS
- Gerekirse duruş için CONF kullan. Açıklama: REM "...". Son satır END. Satır en fazla 254 karakter.
- Yayları doğrulara bölünmüş yaz. Uzun programı parçalara böl; satır sınırı ayar olsun.
- S= biriminin mm/s olduğu, A= yumuşatma değeri ve CONF anlamı kılavuzdan veya FD on Desk'ten doğrulanmalı. Spindle için çıkış numarası veya komut uydurma; ayar yap, boşsa REM ile uyar.
- Robot dili kılavuzu: https://ppnfiles.s3-ap-southeast-2.amazonaws.com/22281-0099-1637543913843.pdf
- Robot şartnamesi: https://ramcoi.s3.us-east-2.amazonaws.com/Nachi/SMZEN-054-016-MZ10-01_MZ07_MZ03EL-01-11-CFD.PDF
- Referans post kodu (Apache 2.0): https://github.com/ros-industrial-attic/robodk_postprocessors, Nachi_AX_FD.py

## 6. TESTLER
- Yay, helis, tam daire, birim ve modal kodlar.
- IK→FK geri dönüşü hatası < 0,01 mm.
- Limit dışı ve çarpışan örnekler reddedilmeli.
- Nachi çıktısını tekrar okuyup G-code yoluyla karşılaştır: fark < 0,05 mm.
- Örnek nokta: G-code X50 Y20 Z-2 → robot X500 Y20 Z198.
- İki örnek dosya sırayla işlendikten sonra: havuz tabanı Z-30, pahlar 2x45° (0,05 mm içinde), G0 malzemeye girmiyor.

## 7. ÇALIŞMA ŞEKLİ
Önce kısa bir plan yaz, onay beklemeden sırayla yap: okuyucu, kinematik, kontroller, post, simülasyon. Her aşamada testleri çalıştır. Sonunda uygulamayı açıp ekran görüntüsüyle kontrol et. Windows'ta tek komutla başlasın. README'ye kurulum, kullanım, varsayımlar ve doğrulanmamış noktaları yaz. Bir şeyi doğrulayamadıysan açıkça söyle.

Üretilen her robot programının başına REM ile şu uyarıyı koy (Türkçe karakter kullanma): ONCE FD ON DESK, SONRA TAKIMSIZ VE DUSUK HIZDA HAVADA DENE.
