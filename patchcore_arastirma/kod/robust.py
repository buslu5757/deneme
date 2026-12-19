"""Test-time drift robustness: bank built from clean train images, test images perturbed."""
import json, os, numpy as np, cv2, torch
from sklearn.metrics import roc_auc_score
import pc

OUT = os.path.join(os.path.dirname(__file__), 'results.jsonl')
CATS = ['candle', 'pcb1', 'capsules']


def perturb(imgs, kind, rng):
    out = []
    for im in imgs:
        x = im.astype(np.float32)
        if kind == 'bright0.8': x = x * 0.8
        elif kind == 'bright1.2': x = x * 1.2
        elif kind == 'blur1.5': x = cv2.GaussianBlur(x, (0, 0), 1.5)
        elif kind == 'noise10': x = x + rng.normal(0, 10, x.shape)
        elif kind.startswith('rot'):
            a = float(kind[3:]); M = cv2.getRotationMatrix2D((x.shape[1] / 2, x.shape[0] / 2), a, 1.0)
            x = cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REFLECT)
        elif kind.startswith('shift'):
            s = float(kind[5:]); M = np.float32([[1, 0, s], [0, 1, s]])
            x = cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REFLECT)
        elif kind == 'jpeg30':
            _, b = cv2.imencode('.jpg', np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 30]); x = cv2.imdecode(b, 1).astype(np.float32)
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return np.stack(out)


for cat in CATS:
    d = pc.load_cat(cat)
    tr, te, y = d['train_img256'], d['test_img256'], d['test_label']
    gt = d['test_mask256'][:, 16:240, 16:240]
    etr, grid = pc.embed(pc.extract('wrn50', tr, 224), ['layer2', 'layer3'])
    bank = np.ascontiguousarray(etr[pc.greedy_coreset(etr, 0.01)])
    clean_scores = None
    for kind in ['none', 'bright0.8', 'bright1.2', 'blur1.5', 'noise10', 'jpeg30', 'rot5', 'rot15', 'shift8']:
        rng = np.random.default_rng(0)
        x = te if kind == 'none' else perturb(te, kind, rng)
        ete, _ = pc.embed(pc.extract('wrn50', x, 224, cache=(kind == 'none')), ['layer2', 'layer3'])
        D, _ = pc.knn(bank, ete, 1)
        ps = D[:, 0].reshape(len(te), *grid)
        img = ps.reshape(len(te), -1).max(1)
        if kind == 'none':
            clean_scores = img
            thr = np.max(img[~y])  # not used for AUROC; for FP rate below we use clean-normal 95th pct
            thr95 = np.percentile(img[~y], 95)
        up = torch.nn.functional.interpolate(torch.from_numpy(ps).float()[:, None], size=(224, 224), mode='bilinear')[:, 0].numpy()
        # "only normals drifted": perturbed normals vs clean anomalies
        mixed = np.where(y, clean_scores, img)
        rec = dict(exp='robust', cat=cat, kind=kind, img_auroc=roc_auc_score(y, img),
                   pix_auroc=roc_auc_score(gt.ravel(), up.ravel()),
                   img_auroc_normals_drifted=roc_auc_score(y, mixed),
                   fp_rate_at_clean95=float(np.mean(img[~y] > thr95)))
        with open(OUT, 'a') as f:
            f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in rec.items()}) + '\n')
        print(rec, flush=True)
