from PIL import Image, ImageDraw
src='/root/.claude/uploads/d573303c-fa69-5e85-85ee-296799b91669/d92d7f3d-image.jpg'
out='/home/user/deneme/kareler'
im=Image.open(src).convert('RGB')
# Parçayı saran kare bölge
x0,y0,S=325,155,1270
N,ov=3,0.10
s=round(S/(N-(N-1)*ov)); step=round(s*(1-ov))
prev=im.copy(); d=ImageDraw.Draw(prev)
cols=['red','lime','cyan','yellow','magenta','orange','blue','white','pink']
k=0
for r in range(N):
  for c in range(N):
    x=x0+c*step; y=y0+r*step
    im.crop((x,y,x+s,y+s)).save(f'{out}/kare_{r+1}_{c+1}.png')
    d.rectangle((x,y,x+s,y+s),outline=cols[k],width=5); k+=1
prev.save(f'{out}/onizleme_grid.jpg',quality=90)
print('kare',s,'adim',step,'ortusme',s-step)
