import numpy as np, cv2
def snowify(bgr, road, car, berm=None):
    img = bgr.astype(np.float32)/255.
    L = img @ np.array([0.114,0.587,0.299],np.float32)
    H,W = L.shape
    rm = road>0.5
    wgt = (1.0-cv2.dilate((car>0).astype(np.uint8),np.ones((5,5),np.uint8))).astype(np.float32)
    def nblur(x,s):
        if x.ndim==3:
            return cv2.GaussianBlur(x*wgt[...,None],(0,0),s)/(cv2.GaussianBlur(wgt,(0,0),s)[...,None]+1e-4)
        return cv2.GaussianBlur(x*wgt,(0,0),s)/(cv2.GaussianBlur(wgt,(0,0),s)+1e-4)
    low = nblur(L,22)
    mid = nblur(L,2.0)
    ref = np.median(L[rm]) if rm.any() else 0.4
    shade = np.clip((low/ref)**0.8, 0.5, 1.12)
    detail = mid - low            # ruts / tyre tracks / stones
    grain  = L - mid              # fine texture
    # snow base (BGR) - cool white matching the snow bank
    base = np.array([0.93,0.885,0.845],np.float32)
    shadow_tint = np.array([1.0,0.93,0.86],np.float32)
    t = np.clip((1.0-shade)/0.45,0,1)[...,None]
    col = base*((1-t)+t*shadow_tint)
    v = shade[...,None]*col
    d = detail[...,None]
    v = v + np.where(d<0, 0.9*d, 0.45*d) + 0.5*grain[...,None]
    # headlight / ambient colour cast from the original low-frequency chroma
    lowc = nblur(img,30)
    cast = lowc - nblur(L,30)[...,None]
    cast -= np.median(cast[rm],axis=0) if rm.any() else 0
    v = v + 0.6*cast
    # stones poking through: strong small dark details keep some original colour
    stone = np.clip((-detail-0.06)/0.08,0,1)
    stone = cv2.GaussianBlur(stone,(0,0),0.8)[...,None]
    v = v*(1-0.7*stone) + img*0.7*stone
    # contact shadow / ambient occlusion around the car
    carm = (car>0).astype(np.uint8)
    dist = cv2.distanceTransform(1-carm, cv2.DIST_L2, 5)
    ao = 1-0.28*np.exp(-dist/10.0) - 0.12*np.exp(-dist/40.0)
    v = v*ao[...,None]
    v = np.clip(v,0,1)
    # alpha
    a = cv2.GaussianBlur(road.astype(np.float32),(0,0),3)
    if berm is not None:
        near = cv2.dilate(rm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(91,91)))>0
        ys = np.where((car>0).any(1))[0]
        ytop = ys.min() if len(ys) else 0
        yy = np.arange(H)[:,None]
        bm = near & ~rm & (car==0) & (L<0.62) & (yy>ytop+40)
        bm = cv2.morphologyEx(bm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        a = np.maximum(a, 0.6*cv2.GaussianBlur(bm.astype(np.float32),(0,0),5))
    keep = cv2.dilate(carm, np.ones((3,3),np.uint8))
    a = a*(1-keep)
    a = a[...,None]
    out = img*(1-a)+v*a
    return (np.clip(out,0,1)*255+0.5).astype(np.uint8)
