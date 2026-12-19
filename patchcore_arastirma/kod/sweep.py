import json, sys, time, os, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score
import pc

OUT = os.path.join(os.path.dirname(__file__), 'results.jsonl')
SWEEP_CATS = ['candle', 'capsules', 'pcb1', 'macaroni2']
OTHER_CATS = ['cashew', 'chewinggum', 'fryum', 'macaroni1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
only = sys.argv[1] if len(sys.argv) > 1 else 'all'


def log(exp, r, **cfg):
    rec = {'exp': exp, **cfg, **{k: (float(v) if not isinstance(v, str) else v) for k, v in r.items() if not k.startswith('_')}}
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


def R(exp, cat, **cfg):
    t = time.time()
    r = pc.run(cat, **cfg)
    r['t_total'] = time.time() - t
    log(exp, r, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()})
    return r


def sweep_cat(cat):
    d = pc.load_cat(cat)
    # ---- default embedding
    base = R('baseline', cat, ratio=0.1)
    gt = d['test_mask256'][:, 16:240, 16:240]
    # sigma post-hoc
    up = F.interpolate(torch.from_numpy(base['_ps']).float()[:, None], size=(224, 224), mode='bilinear', align_corners=False)[:, 0].numpy()
    for s in [0, 1, 2, 4, 6, 8, 12]:
        am = np.stack([ndimage.gaussian_filter(a, s) if s > 0 else a for a in up])
        log('sigma', {'cat': cat, 'pix_auroc': roc_auc_score(gt.ravel(), am.ravel()),
                      'pix_ap': average_precision_score(gt.ravel(), am.ravel()), 'aupro': pc.aupro(gt, am)}, sigma=s)
    # save some maps for figures
    an = np.where(d['test_label'])[0][:6]
    np.savez_compressed(f'maps_{cat}.npz', idx=an, amap=base['_amap'][an], img=d['test_img256'][an][:, 16:240, 16:240],
                        mask=gt[an], score=base['_img'], label=d['test_label'])
    for r in [0.25, 0.05, 0.01, 0.001]:
        R('ratio', cat, sampler='greedy', ratio=r)
    for r in [0.25, 0.1, 0.01, 0.001]:
        R('ratio', cat, sampler='random', ratio=r)
    # scoring variants on 10% greedy bank
    for k in [3, 5, 9]:
        R('k', cat, ratio=0.1, k=k)
    R('k', cat, ratio=0.1, k=5, sqrt_dist=True)
    R('reweight', cat, ratio=0.1, reweight_b=9)
    R('reweight', cat, ratio=0.1, reweight_b=3)
    R('img_agg', cat, ratio=0.1, img_agg='top10', pixel=False)
    R('img_agg', cat, ratio=0.1, img_agg='top50', pixel=False)
    R('img_agg', cat, ratio=0.1, img_agg='mean', pixel=False)
    # coreset internals at 1%
    for pdim in [16, 32, 0]:
        R('proj_dim', cat, ratio=0.01, proj_dim=pdim)
    for s in [1, 2]:
        R('seed', cat, ratio=0.01, seed=s)
    # ---- embedding variants (1% greedy for speed; baseline at 1% logged above as 'ratio')
    for L in [('layer1',), ('layer2',), ('layer3',), ('layer1', 'layer2'), ('layer1', 'layer2', 'layer3')]:
        R('layers', cat, ratio=0.01, layers=L)
    for p in [1, 5, 7]:
        R('patchsize', cat, ratio=0.01, patchsize=p)
    for td in [128, 256, 512]:
        R('tgt_dim', cat, ratio=0.01, tgt_dim=td, pre_dim=1024)
    R('backbone', cat, ratio=0.01, bb='r18')
    R('resolution', cat, ratio=0.01, resize=366, crop=320)
    R('resolution', cat, ratio=0.01, resize=256, crop=256)
    # ---- few-shot
    for n in [1, 2, 5, 10, 25, 50, 100]:
        R('n_train', cat, ratio=0.1 if n >= 5 else 1.0, n_train=n)


if only in ('all', 'sweep'):
    for c in SWEEP_CATS:
        sweep_cat(c)
if only in ('all', 'others'):
    for c in OTHER_CATS:
        R('baseline', c, ratio=0.1)
        R('ratio', c, ratio=0.01)
if only in ('all', 'full'):
    for c in SWEEP_CATS[:2]:
        R('ratio', c, sampler='none', ratio=1.0)
