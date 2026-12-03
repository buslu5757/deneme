import numpy as np,cv2,os
A,B=64,106
gm=np.load('glass/gm.npy'); vm=np.load('snow/vidmasks.npy')
fr={n:cv2.imread('pp3/out/frames/frames/%04d.png'%(n-60)) for n in range(60,111)}
def car(n): return np.unpackbits(vm[n-1,0],axis=-1)[540:820,40:560]
def hull(n):
    m=gm[n-60].astype(np.uint8); c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    h=cv2.convexHull(max(c,key=cv2.contourArea)); o=np.zeros_like(m); cv2.fillPoly(o,[h],1); return o
G={n:hull(n) for n in range(60,111)}
def ring(n):
    g=G[n]; r=cv2.dilate(g,np.ones((61,61),np.uint8))&(1-cv2.dilate(g,np.ones((5,5),np.uint8)))
    return (r&car(n)).astype(np.uint8)*255
H={A:np.eye(3)}  # H[n]: maps frame A coords -> frame n coords (forward chain)
def step(a,b):
    ga=cv2.cvtColor(fr[a],cv2.COLOR_BGR2GRAY); gb=cv2.cvtColor(fr[b],cv2.COLOR_BGR2GRAY)
    p=cv2.goodFeaturesToTrack(ga,800,0.005,4,mask=ring(a))
    q,st,_=cv2.calcOpticalFlowPyrLK(ga,gb,p,None,winSize=(21,21),maxLevel=3)
    r,st2,_=cv2.calcOpticalFlowPyrLK(gb,ga,q,None,winSize=(21,21),maxLevel=3)
    ok=(st[:,0]==1)&(st2[:,0]==1)&(np.linalg.norm(r-p,axis=2)[:,0]<0.7)
    h,_=cv2.findHomography(p[ok],q[ok],cv2.RANSAC,1.5); return h
def chain(ref,rng):
    Hs={ref:np.eye(3)}; prev=ref
    for n in rng: Hs[n]=step(prev,n)@Hs[prev]; prev=n
    return Hs
HA=chain(A,range(A+1,B+1)); HB=chain(B,range(B-1,A-1,-1))
os.makedirs('glass/out',exist_ok=True)
for n in range(60,111):
    o=fr[n].copy()
    if A<n<B:
        s=(n-A)/(B-A); s=s*s*(3-2*s)
        h,w=o.shape[:2]
        wa=cv2.warpPerspective(fr[A],HA[n],(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        wb=cv2.warpPerspective(fr[B],HB[n],(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        glass=(1-s)*wa.astype(np.float32)+s*wb.astype(np.float32)
        a=cv2.GaussianBlur(cv2.erode(G[n],np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2.0)[...,None]
        o=(o*(1-a)+glass*a+0.5).astype(np.uint8)
    cv2.imwrite('glass/out/%04d.png'%(n-60),o)
