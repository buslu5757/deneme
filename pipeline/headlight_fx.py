import numpy as np, cv2
from headlight_mask import lit_mask
def headlights(bgr, car, core_white=0.92, bloom=0.8, edge_dark=0.18,
               glow_w=((2,0.12),(8,0.18),(24,0.22),(60,0.12))):
    img=bgr.astype(np.float32)/255.
    m=lit_mask(bgr,car)
    ms=(m>0.35).astype(np.uint8)
    # darken a thin ring just outside the lamp -> crisper silhouette
    ring=cv2.dilate(ms,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))-ms
    ring=cv2.GaussianBlur(ring.astype(np.float32),(0,0),1.5)*(1-m)
    img=img*(1-edge_dark*ring[...,None])
    white=np.array([1.0,0.985,0.96],np.float32)
    core=(m*core_white)[...,None]
    img=img*(1-core)+white*core
    glow=sum(w*cv2.GaussianBlur(m,(0,0),s) for s,w in glow_w)
    gcol=np.array([1.0,0.95,0.88],np.float32)
    img=1-(1-img)*(1-np.clip(glow*bloom,0,1)[...,None]*gcol)
    return (np.clip(img,0,1)*255+0.5).astype(np.uint8), m
