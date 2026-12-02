import numpy as np,cv2
from ultralytics import SAM
m=SAM('sam2.1_b.pt')
im=cv2.imread('f/0080.png')[540:820,40:560].copy()
P=[[[234,115],[239,130],[245,145],[200,130],[270,130]],[[294,115],[315,130],[327,145],[280,140],[305,150]]]
L=[[1,1,1,0,0],[1,1,1,0,0]]
r=m(im,points=P,labels=L,verbose=False)[0]
ms=r.masks.data.cpu().numpy()
print(ms.shape,[int(x.sum()) for x in ms])
col=[(0,0,255),(255,0,0)]
for k,x in enumerate(ms): im[x>0]=(im[x>0]*0.4+np.array(col[k])*0.6).astype(np.uint8)
for o in P:
  for i,p in enumerate(o): cv2.circle(im,tuple(p),2,(0,255,0) if i<3 else (0,255,255),-1)
cv2.imwrite('sam/img.png',cv2.resize(im,None,fx=2,fy=2))
