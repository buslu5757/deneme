import numpy as np
from ultralytics.models.sam import SAM2VideoPredictor
P=[[[270,765],[345,885],[45,810],[150,832],[225,675]],[[360,1125],[150,1050],[600,1050],[450,1230],[570,900]]]
L=[[1]*5,[1]*5]
p = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model="sam2.1_b.pt", device="cpu", verbose=False, save=False))
masks=[]
for r in p(source='snow/full.mp4', points=P, labels=L, stream=True):
    masks.append(np.packbits(r.masks.data.cpu().numpy().astype(bool),axis=-1) if r.masks is not None else None)
    print(len(masks), flush=True)
np.save('snow/vidmasks.npy', np.array(masks))
