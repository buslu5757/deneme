import sys, numpy as np
from ultralytics.models.sam import SAM2VideoPredictor
src, out = sys.argv[1], sys.argv[2]
P=[[[234,115],[239,130],[245,145],[200,130],[270,130]],[[294,115],[315,130],[327,145],[280,140],[305,150]]]
L=[[1,1,1,0,0],[1,1,1,0,0]]
p = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model="sam2.1_b.pt", device="cpu", verbose=False, save=False))
masks=[]
for r in p(source=src, points=P, labels=L, stream=True):
    masks.append(r.masks.data.cpu().numpy() if r.masks is not None else np.zeros((2,)+r.orig_shape,bool))
np.save(out, np.array(masks))
print(len(masks), [m.sum(axis=(1,2)).tolist() for m in masks])
