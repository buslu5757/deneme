"""Göbek deliğini dışarıda bırakıp çevresindeki halkayı 8 parçaya böler.
Parçalar kare olmak zorunda değil; komşu parçalar ortak sınırda ~%10 örtüşür.
Göbeğin duvarı (halka) komşu parçalara dahil edilir: kenar parçaları göbek
merkezine kadar uzanır, göbeğin içindeki delik ise saydam yapılır (maske)."""
from PIL import Image, ImageDraw
import sys
src = sys.argv[1] if len(sys.argv) > 1 else '/root/.claude/uploads/d573303c-fa69-5e85-85ee-296799b91669/d92d7f3d-image.jpg'
out = sys.argv[2] if len(sys.argv) > 2 else '/home/user/deneme/kareler/halka'
OV = 0.10
# Sütun / satır sınırları (piksel). Ortadaki hücre = göbek.
XS = [180, 772, 1125, 1600]   # sol kulak dahil -> sağ kulak
YS = [245, 558, 872, 1335]    # üst kulak -> alt kenar
# Göbek deliğinin iç kenarı (duvar bunun dışında kalır, parçalara girer)
HOLE = (802, 582, 1092, 845)
CX, CY = (HOLE[0]+HOLE[2])//2, (HOLE[1]+HOLE[3])//2
import os; os.makedirs(out, exist_ok=True)
im = Image.open(src).convert('RGBA')
mask = Image.new('L', im.size, 255)
ImageDraw.Draw(mask).ellipse(HOLE, fill=0)
im.putalpha(mask)
W = [XS[i+1]-XS[i] for i in range(3)]
H = [YS[i+1]-YS[i] for i in range(3)]
def pad(sizes, i, j):
    # i hücresinin j komşusuyla ortak sınırda kendi tarafından taşacağı miktar
    return round(OV * (sizes[i] + sizes[j]) / 2 / 2)
prev = Image.open(src).convert('RGB'); d = ImageDraw.Draw(prev)
cols = ['red','lime','cyan','yellow',None,'orange','blue','white','pink']
for r in range(3):
    for c in range(3):
        if r == 1 and c == 1:
            continue
        x0, x1, y0, y1 = XS[c], XS[c+1], YS[r], YS[r+1]
        # yatay komşu (aynı satırda, göbek değilse) ile örtüş
        if c > 0 and not (r == 1 and c-1 == 1): x0 -= pad(W, c, c-1)
        if c < 2 and not (r == 1 and c+1 == 1): x1 += pad(W, c, c+1)
        if r > 0 and not (c == 1 and r-1 == 1): y0 -= pad(H, r, r-1)
        if r < 2 and not (c == 1 and r+1 == 1): y1 += pad(H, r, r+1)
        # göbeğe bakan kenar: duvarı almak için göbek merkezine kadar uzat
        if (r, c) == (0, 1): y1 = CY + pad(H, 1, 1)//2
        if (r, c) == (2, 1): y0 = CY - pad(H, 1, 1)//2
        if (r, c) == (1, 0): x1 = CX + pad(W, 1, 1)//2
        if (r, c) == (1, 2): x0 = CX - pad(W, 1, 1)//2
        box = (max(0,x0), max(0,y0), min(im.width,x1), min(im.height,y1))
        im.crop(box).save(f'{out}/parca_{r+1}_{c+1}.png')
        d.rectangle(box, outline=cols[r*3+c], width=5)
        print(f'parca_{r+1}_{c+1}: {box}  {box[2]-box[0]}x{box[3]-box[1]}')
d.ellipse(HOLE, outline='red', width=3)
d.line((HOLE[0], HOLE[1], HOLE[2], HOLE[3]), fill='red', width=2)
d.line((HOLE[2], HOLE[1], HOLE[0], HOLE[3]), fill='red', width=2)
prev.save(f'{out}/onizleme_halka.jpg', quality=90)
