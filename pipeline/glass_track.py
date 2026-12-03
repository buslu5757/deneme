import numpy as np
from ultralytics.models.sam import SAM2VideoPredictor
P=[[[150,140],[220,130],[280,150],[200,165],[200,85],[250,215]]]; L=[[1,1,1,1,0,0]]
p=SAM2VideoPredictor(overrides=dict(conf=0.25,task="segment",mode="predict",imgsz=1024,model="sam2.1_b.pt",device="cpu",verbose=False,save=False))
out=[r.masks.data.cpu().numpy().any(0) for r in p(source='glass/clip.mp4',points=P,labels=L,stream=True)]
np.save('glass/gm.npy',np.array(out)); print(len(out),[int(m.sum()) for m in out])
