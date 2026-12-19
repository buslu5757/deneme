"""Minimal PatchCore re-implementation that mirrors amazon-science/patchcore-inspection
(patchify -> per-layer adaptive mean projection -> aggregation -> approx. greedy coreset ->
faiss L2 kNN -> max-pooling for image score -> bilinear upsampling + gaussian(sigma=4)).
Extra switches allow the ablations used in the report."""
import os, time, numpy as np, torch, torch.nn.functional as F, faiss, timm
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import cv2

torch.set_num_threads(4)
faiss.omp_set_num_threads(4)
W = os.path.join(os.path.dirname(__file__), '..', 'weights')
DATA = os.path.join(os.path.dirname(__file__), '..', 'data', 'visa_npz')
CACHE = os.path.join(os.path.dirname(__file__), '..', 'cache')
os.makedirs(CACHE, exist_ok=True)

BACKBONES = {
    'wrn50': ('wide_resnet50_2', 'wide_resnet50_racm-8234f177.pth'),
    'r18': ('resnet18', 'resnet18_a1_0-d63eafa0.pth'),
}
_bb = {}


def backbone(name):
    if name not in _bb:
        arch, f = BACKBONES[name]
        m = timm.create_model(arch, pretrained=False)
        sd = torch.load(os.path.join(W, f), map_location='cpu', weights_only=False)  # official timm GitHub release
        m.load_state_dict(sd)
        _bb[name] = m.eval()
    return _bb[name]


@torch.no_grad()
def extract(bbname, imgs, crop, cache=True):
    """imgs uint8 NHWC already resized; center-crop to `crop`; returns dict layer->float16 tensor."""
    key = os.path.join(CACHE, f'{bbname}_{imgs.shape[1]}_{crop}_{imgs.shape[0]}_{int(imgs[:, ::17, ::17].sum())}.pt')
    if cache and os.path.exists(key):
        return torch.load(key)
    m = backbone(bbname)
    s = imgs.shape[1]; o = (s - crop) // 2
    x = torch.from_numpy(imgs[:, o:o + crop, o:o + crop].copy()).permute(0, 3, 1, 2).float() / 255.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = {'layer1': [], 'layer2': [], 'layer3': []}
    for i in range(0, len(x), 16):
        h = (x[i:i + 16] - mean) / std
        h = m.maxpool(m.act1(m.bn1(m.conv1(h))))
        h = m.layer1(h); out['layer1'].append(h.half())
        h = m.layer2(h); out['layer2'].append(h.half())
        h = m.layer3(h); out['layer3'].append(h.half())
    out = {k: torch.cat(v) for k, v in out.items()}
    if cache:
        torch.save(out, key)
    return out


@torch.no_grad()
def embed(feats, layers, patchsize=3, pre_dim=1024, tgt_dim=1024, bs=8):
    """Official PatchCore embedding. Returns (N*H*W, tgt_dim) float32 numpy and grid (H, W)."""
    ref = feats[layers[0]].shape[-2:]
    pad = (patchsize - 1) // 2
    n = feats[layers[0]].shape[0]
    res = []
    for i in range(0, n, bs):
        per_layer = []
        for l in layers:
            f = feats[l][i:i + bs].float()
            b, c, h, w = f.shape
            u = F.unfold(f, kernel_size=patchsize, padding=pad)  # b, c*p*p, h*w
            u = u.reshape(b, c * patchsize * patchsize, h, w)
            if (h, w) != tuple(ref):
                u = F.interpolate(u, size=ref, mode='bilinear', align_corners=False)
            u = u.permute(0, 2, 3, 1).reshape(-1, 1, c * patchsize * patchsize)
            per_layer.append(F.adaptive_avg_pool1d(u, pre_dim).squeeze(1))
        e = torch.stack(per_layer, 1).reshape(per_layer[0].shape[0], 1, -1)
        e = F.adaptive_avg_pool1d(e, tgt_dim).squeeze(1)
        res.append(e)
    return torch.cat(res).numpy().astype(np.float32), tuple(ref)


@torch.no_grad()
def greedy_coreset(x, ratio, proj_dim=128, n_start=10, seed=0, exact_start=False):
    """Approximate greedy coreset (as official ApproximateGreedyCoresetSampler)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(x)
    if proj_dim and proj_dim < x.shape[1]:
        P = torch.randn(x.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim)
        z = x @ P
    else:
        z = x
    n = len(z); k = max(1, int(n * ratio))
    zn = (z * z).sum(1)
    rng = np.random.default_rng(seed)
    st = rng.choice(n, min(n_start, n), replace=False)
    d = ((zn[:, None] - 2 * z @ z[st].T + zn[st][None]).clamp_min(0).sqrt()).mean(1)
    idx = []
    for _ in range(k):
        j = int(torch.argmax(d)); idx.append(j)
        dj = (zn - 2 * (z @ z[j]) + zn[j]).clamp_min(0).sqrt()
        d = torch.minimum(d, dj)
    return np.array(idx)


def random_subset(n, ratio, seed=0):
    return np.random.default_rng(seed).choice(n, max(1, int(n * ratio)), replace=False)


def knn(bank, q, k):
    index = faiss.IndexFlatL2(bank.shape[1]); index.add(bank)
    D, I = index.search(q, k)
    return D, I  # NOTE: squared L2, exactly like the official repo


def reweight_scores(patch_d1, patch_i1, q, bank, b, batch, grid):
    """anomalib / paper eq.(7) style reweighting of the max patch score (num_neighbors=b)."""
    npatch = grid[0] * grid[1]
    d = np.sqrt(np.maximum(patch_d1.reshape(batch, npatch), 0))
    I = patch_i1.reshape(batch, npatch)
    qq = q.reshape(batch, npatch, -1)
    arg = d.argmax(1)
    s_star = d[np.arange(batch), arg]
    m_star = bank[I[np.arange(batch), arg]]
    _, sup = knn(bank, m_star, min(b, len(bank)))
    mt = qq[np.arange(batch), arg]
    dist = np.sqrt(((mt[:, None, :] - bank[sup]) ** 2).sum(-1))
    e = np.exp(dist - dist.max(1, keepdims=True))
    w = 1 - (e[:, 0] / e.sum(1))
    return w * s_star


def aupro(masks, amaps, max_fpr=0.3, n_th=300):
    """Per-region overlap integrated up to FPR=max_fpr (normalised)."""
    region_scores = []
    for m, a in zip(masks, amaps):
        if m.any():
            nlab, lab = cv2.connectedComponents(m.astype(np.uint8))
            for r in range(1, nlab):
                region_scores.append(np.sort(a[lab == r]))
    neg = np.sort(amaps[~masks])
    ths = np.quantile(neg, np.linspace(1 - max_fpr, 1, n_th))[::-1]
    fprs = 1 - np.searchsorted(neg, ths, side='right') / len(neg)
    pros = np.array([np.mean([1 - np.searchsorted(rs, t, side='right') / len(rs) for rs in region_scores]) for t in ths])
    order = np.argsort(fprs); fprs, pros = fprs[order], pros[order]
    keep = fprs <= max_fpr
    fprs, pros = fprs[keep], pros[keep]
    # extend to max_fpr
    fprs = np.append(fprs, max_fpr); pros = np.append(pros, pros[-1])
    return np.trapezoid(pros, fprs) / max_fpr


def f1max(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return np.max(2 * p * r / np.maximum(p + r, 1e-12))


_data = {}
_emb = {}
_core = {}


def load_cat(cat):
    if cat not in _data:
        _data[cat] = dict(np.load(os.path.join(DATA, cat + '.npz')))
    return _data[cat]


def run(cat, bb='wrn50', layers=('layer2', 'layer3'), patchsize=3, pre_dim=1024, tgt_dim=1024,
        sampler='greedy', ratio=0.1, k=1, resize=256, crop=224, sigma=4, n_train=None,
        reweight_b=0, sqrt_dist=False, proj_dim=128, img_agg='max', seed=0, pixel=True, train_idx=None):
    d = load_cat(cat)
    tr = d[f'train_img{resize}']
    if train_idx is not None:
        tr = tr[train_idx]
    elif n_train:
        tr = tr[np.random.default_rng(seed).choice(len(tr), n_train, replace=False)]
    te = d[f'test_img{resize}']
    o = (resize - crop) // 2
    gt = d[f'test_mask{resize}'][:, o:o + crop, o:o + crop]
    y = d['test_label']
    t0 = time.time()
    ekey = (cat, bb, tuple(layers), patchsize, pre_dim, tgt_dim, resize, crop, n_train, seed if n_train else 0,
            None if train_idx is None else tuple(train_idx))
    if ekey not in _emb:
        _emb.clear(); _core.clear()
        ftr = extract(bb, tr, crop)
        etr, grid = embed(ftr, list(layers), patchsize, pre_dim, tgt_dim)
        fte = extract(bb, te, crop)
        ete, _ = embed(fte, list(layers), patchsize, pre_dim, tgt_dim)
        _emb[ekey] = (etr, ete, grid, time.time() - t0)
    etr, ete, grid, t_embed = _emb[ekey]
    t0 = time.time()
    ckey = (sampler, ratio, proj_dim, seed)
    if ckey not in _core:
        if sampler == 'greedy' and ratio < 1:
            sel = greedy_coreset(etr, ratio, proj_dim=proj_dim, seed=seed)
        elif sampler == 'random' and ratio < 1:
            sel = random_subset(len(etr), ratio, seed)
        else:
            sel = np.arange(len(etr))
        _core[ckey] = (np.ascontiguousarray(etr[sel]), time.time() - t0)
    bank, t_core = _core[ckey]
    t0 = time.time()
    D, I = knn(bank, ete, k)
    t_knn = time.time() - t0
    D = np.sqrt(np.maximum(D, 0)) if sqrt_dist else D
    ps = D.mean(1).reshape(len(te), grid[0], grid[1])
    if reweight_b:
        img = reweight_scores(D[:, :1] if sqrt_dist is False else D[:, :1] ** 2, I[:, :1], ete, bank, reweight_b, len(te), grid)
    elif img_agg == 'max':
        img = ps.reshape(len(te), -1).max(1)
    elif img_agg.startswith('top'):
        kk = int(img_agg[3:]); img = np.sort(ps.reshape(len(te), -1), 1)[:, -kk:].mean(1)
    elif img_agg == 'mean':
        img = ps.reshape(len(te), -1).mean(1)
    out = dict(cat=cat, img_auroc=roc_auc_score(y, img), img_f1max=f1max(y, img),
               bank=len(bank), t_embed=t_embed, t_core=t_core, t_knn_per_img_ms=1000 * t_knn / len(te))
    if pixel:
        up = F.interpolate(torch.from_numpy(ps).float()[:, None], size=(crop, crop), mode='bilinear', align_corners=False)[:, 0].numpy()
        am = np.stack([ndimage.gaussian_filter(a, sigma) if sigma > 0 else a for a in up])
        out['pix_auroc'] = roc_auc_score(gt.ravel(), am.ravel())
        out['pix_ap'] = average_precision_score(gt.ravel(), am.ravel())
        out['aupro'] = aupro(gt, am)
        out['_amap'] = am
        out['_ps'] = ps
    out['_img'] = img
    return out
