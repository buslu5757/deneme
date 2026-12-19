# Preprocess VisA: resize image+mask to fixed sizes, save as npz per category.
import csv, sys, os, numpy as np, cv2, random
from multiprocessing import Pool
ROOT = sys.argv[1]; OUT = sys.argv[2]; SIZES = [256, 366]
MAX_TRAIN = 200
def load(row):
    img = cv2.imread(os.path.join(ROOT, row['image']))[:, :, ::-1]
    out = {}
    for s in SIZES:
        out[f'img{s}'] = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        if row['mask']:
            m = cv2.imread(os.path.join(ROOT, row['mask']), cv2.IMREAD_GRAYSCALE)
            m = (cv2.resize((m > 0).astype(np.uint8) * 255, (s, s), interpolation=cv2.INTER_NEAREST) > 127)
        else:
            m = np.zeros((s, s), bool)
        out[f'mask{s}'] = m
    return out
rows = list(csv.DictReader(open(os.path.join(ROOT, 'split_csv/1cls.csv'))))
cats = sorted(set(r['object'] for r in rows))
os.makedirs(OUT, exist_ok=True)
with Pool(4) as pool:
    for c in cats:
        tr = [r for r in rows if r['object'] == c and r['split'] == 'train']
        random.Random(0).shuffle(tr); tr = tr[:MAX_TRAIN]
        te = [r for r in rows if r['object'] == c and r['split'] == 'test']
        d = {}
        for name, rs in [('train', tr), ('test', te)]:
            res = pool.map(load, rs)
            for s in SIZES:
                d[f'{name}_img{s}'] = np.stack([r[f'img{s}'] for r in res])
                d[f'{name}_mask{s}'] = np.stack([r[f'mask{s}'] for r in res])
            d[f'{name}_label'] = np.array([r['label'] == 'anomaly' for r in rs])
        np.savez(os.path.join(OUT, c + '.npz'), **d)
        print(c, len(tr), len(te), d['test_label'].sum(), flush=True)
