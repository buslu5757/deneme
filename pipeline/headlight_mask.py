import numpy as np, cv2
def lit_mask(bgr, car):
    f=bgr.astype(np.float32)
    b,g,r=f[...,0],f[...,1],f[...,2]
    L=0.114*b+0.587*g+0.299*r
    yel=(r+g)/2-b
    m=np.clip((L-185)/40,0,1)*np.clip((yel-12)/25,0,1)
    m*=cv2.dilate(car.astype(np.uint8),np.ones((9,9),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    return cv2.GaussianBlur(m,(0,0),0.8)
def headlights(bgr, car, core_white=0.85, bloom=0.55, tint=(1.0,0.97,0.93)):
    img=bgr.astype(np.float32)/255.
    m=lit_mask(bgr,car)
    # 1) core: desaturate yellow-green toward cool white and lift
    white=np.array(tint,np.float32)  # BGR, slightly cool
    core=m[...,None]*core_white
    img=img*(1-core)+white*core
    # LED structure: keep a bit of the original luminance detail inside the lamp
    # 2) bloom: multi-radius glow from the lit mask, coloured cool white with a hint of warmth at the edge
    glow=np.zeros_like(img)
    for s,w in ((3,0.55),(9,0.35),(22,0.22),(45,0.10)):
        gm=cv2.GaussianBlur(m,(0,0),s)
        glow+=w*gm[...,None]
    gcol=np.array([1.0,0.96,0.90],np.float32)
    img=1-(1-img)*(1-np.clip(glow*bloom,0,1)*gcol)   # screen blend
    return (np.clip(img,0,1)*255+0.5).astype(np.uint8), m
