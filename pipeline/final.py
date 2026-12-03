import sys, numpy as np, cv2, glob
sys.path.insert(0,'snow')
from snowfx import snowify
import os
NOSNOW=len(sys.argv)>1; OUT='final_nosnow' if NOSNOW else 'final'; os.makedirs(OUT,exist_ok=True)
vm=np.load('snow/vidmasks.npy')   # (187,2,H,W/8) packed
ppdir='pp/out/frames/frames'
GM=np.load('glass/gm.npy')
X0,Y0,W,H=40,540,520,280
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
for n in range(1,188):
    im=cv2.imread('f/%04d.png'%n)
    # 1) wiper removal paste-back
    if 60<=n<=110:
        inp=cv2.imread('glass/out/%04d.png'%(n-60)); m=cv2.imread('pp3/masks/%04d.png'%(n-60),0)
        g=(GM[n-60]>0).astype(np.uint8); c,_=cv2.findContours(g,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        hh=np.zeros_like(m); cv2.fillPoly(hh,[cv2.convexHull(max(c,key=cv2.contourArea))],255); m=np.maximum(m,hh)
    else:
        inp=cv2.imread('%s/%04d.png'%(ppdir,n-1)); m=cv2.imread('pp/masks/%04d.png'%(n-1),0)
    a=cv2.GaussianBlur(cv2.dilate(m,k).astype(np.float32)/255.,(0,0),2.5)[...,None]
    crop=im[Y0:Y0+H,X0:X0+W].astype(np.float32)
    im[Y0:Y0+H,X0:X0+W]=(crop*(1-a)+inp.astype(np.float32)*a+0.5).astype(np.uint8)
    # 2) snow on the road
    def get(i,c): 
        i=min(max(i,1),187); return np.unpackbits(vm[i-1,c],axis=-1)[:,:im.shape[1]].astype(np.float32)
    road=0.25*get(n-1,1)+0.5*get(n,1)+0.25*get(n+1,1)
    car=get(n,0)
    out=im if NOSNOW else snowify(im,road,car,berm=True)
    cv2.imwrite(OUT+'/%04d.png'%n,out)
print('done')
