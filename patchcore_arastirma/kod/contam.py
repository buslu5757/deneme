"""Training-set contamination experiment (cf. SoftPatch, NeurIPS'22): inject anomalous test
images into the nominal training set and compare greedy vs random coreset."""
import json, os, numpy as np, torch
from sklearn.metrics import roc_auc_score
import pc

OUT = os.path.join(os.path.dirname(__file__), 'results.jsonl')
_E = {}
CATS = ['candle', 'capsules', 'pcb1', 'macaroni2']


def run(cat, frac, sampler, ratio, seed=0):
    d = pc.load_cat(cat)
    tr, te, y, gt = d['train_img256'], d['test_img256'], d['test_label'], d['test_mask256'][:, 16:240, 16:240]
    an = np.where(y)[0]
    n_inj = int(round(frac * len(tr)))
    inj = np.random.default_rng(seed).choice(an, n_inj, replace=False) if n_inj else np.array([], int)
    key = (cat, frac, seed)
    if key not in _E:
        _E.clear()
        ftr = pc.extract('wrn50', np.concatenate([tr, te[inj]]) if n_inj else tr, 224)
        _E[key] = pc.embed(ftr, ['layer2', 'layer3'])
        fte = pc.extract('wrn50', te, 224)
        _E[key + ('te',)] = pc.embed(fte, ['layer2', 'layer3'])[0]
    etr, grid = _E[key]
    ete = _E[key + ('te',)]
    if sampler == 'greedy':
        sel = pc.greedy_coreset(etr, ratio, seed=seed)
    else:
        sel = pc.random_subset(len(etr), ratio, seed)
    bank = np.ascontiguousarray(etr[sel])
    D, _ = pc.knn(bank, ete, 1)
    ps = D[:, 0].reshape(len(te), -1)
    img = ps.max(1)
    keep = np.setdiff1d(np.arange(len(te)), inj)
    rec = dict(exp='contam', cat=cat, frac=frac, n_inj=n_inj, sampler=sampler, ratio=ratio,
               img_auroc_overlap=roc_auc_score(y, img), img_auroc_noov=roc_auc_score(y[keep], img[keep]))
    # pixel AUROC on overlap set (coarse: patch grid upsampled)
    up = torch.nn.functional.interpolate(torch.from_numpy(ps.reshape(len(te), *grid)).float()[:, None], size=(224, 224), mode='bilinear')[:, 0].numpy()
    rec['pix_auroc_overlap'] = roc_auc_score(gt.ravel(), up.ravel())
    rec['pix_auroc_noov'] = roc_auc_score(gt[keep].ravel(), up[keep].ravel())
    with open(OUT, 'a') as f:
        f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rec.items()}) + '\n')
    print(rec, flush=True)


for cat in CATS:
    for frac in [0.0, 0.05, 0.10]:
        for sampler, ratio in [('greedy', 0.1), ('greedy', 0.01), ('random', 0.1)]:
            run(cat, frac, sampler, ratio)
