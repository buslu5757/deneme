"""
PatchCore parametre tarama aracı — kendi verin için.

Resmi PatchCore (amazon-science/patchcore-inspection) mantığını birebir izler:
  patchify (p x p) -> katman başına adaptive avg pool (pre_dim) -> katmanları birleştir (tgt_dim)
  -> approximate greedy coreset (128-d rastgele projeksiyon) -> faiss L2 kNN
  -> görüntü skoru = max yama skoru, harita = bilinear upsample + Gauss(sigma)

Veri yapısı (MVTec tarzı):
  KOK/train/good/*.png|jpg
  KOK/test/good/*.png
  KOK/test/<defekt_tipi>/*.png
  KOK/ground_truth/<defekt_tipi>/<ad>_mask.png   (opsiyonel; yoksa sadece görüntü metrikleri)

Kurulum:  pip install torch torchvision faiss-cpu scikit-learn scipy opencv-python-headless
Örnek:
  python patchcore_tarama.py --kok /veri/vida --tarama ratio=0.1,0.01 patchsize=3,5 imagesize=224,320
  python patchcore_tarama.py --kok /veri/vida --tarama layers=layer2+layer3,layer1+layer2+layer3 --crop-yok

Her kombinasyon için img AUROC, F1max, pixel AUROC, pixel AP, AUPRO, banka boyutu ve süreler
CSV'ye yazılır. Gömme (embedding) önbelleklenir; sadece coreset/k/sigma değişirse tekrar hesaplanmaz.
"""
import argparse, glob, itertools, os, time, csv
import numpy as np, torch, torch.nn.functional as F, cv2, faiss
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

DEFAULTS = dict(backbone='wide_resnet50_2', layers='layer2+layer3', patchsize=3, pre_dim=1024, tgt_dim=1024,
                ratio=0.1, sampler='greedy', k=1, imagesize=224, sigma=4.0, proj_dim=128)
INT = {'patchsize', 'pre_dim', 'tgt_dim', 'k', 'imagesize', 'proj_dim'}
FLOAT = {'ratio', 'sigma'}
EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.JPG', '.PNG')


def listimg(d):
    return sorted(f for f in glob.glob(os.path.join(d, '*')) if f.endswith(EXT))


def load_split(root):
    tr = listimg(os.path.join(root, 'train', 'good'))
    te, y, masks = [], [], []
    for d in sorted(os.listdir(os.path.join(root, 'test'))):
        for f in listimg(os.path.join(root, 'test', d)):
            te.append(f); y.append(d != 'good')
            stem = os.path.splitext(os.path.basename(f))[0]
            cand = glob.glob(os.path.join(root, 'ground_truth', d, stem + '*'))
            masks.append(cand[0] if (d != 'good' and cand) else None)
    return tr, te, np.array(y), masks


def read(f, size, resize, crop):
    im = cv2.imread(f, cv2.IMREAD_COLOR)[:, :, ::-1]
    im = cv2.resize(im, (resize, resize), interpolation=cv2.INTER_AREA)
    o = (resize - crop) // 2
    return im[o:o + crop, o:o + crop]


def read_mask(f, resize, crop):
    if f is None:
        return np.zeros((crop, crop), bool)
    m = cv2.imread(f, cv2.IMREAD_GRAYSCALE) > 0
    m = cv2.resize(m.astype(np.uint8), (resize, resize), interpolation=cv2.INTER_NEAREST) > 0
    o = (resize - crop) // 2
    return m[o:o + crop, o:o + crop]


_models = {}


def get_backbone(name, device):
    if name not in _models:
        import torchvision
        # Makaledeki gibi torchvision ImageNet (V1) ağırlıkları
        w = {'wide_resnet50_2': 'Wide_ResNet50_2_Weights', 'wide_resnet101_2': 'Wide_ResNet101_2_Weights',
             'resnet18': 'ResNet18_Weights', 'resnet50': 'ResNet50_Weights'}[name]
        m = getattr(torchvision.models, name)(weights=getattr(torchvision.models, w).IMAGENET1K_V1)
        _models[name] = m.eval().to(device)
    return _models[name]


@torch.no_grad()
def features(m, imgs, device, bs=16):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = {'layer1': [], 'layer2': [], 'layer3': [], 'layer4': []}
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[i:i + bs])).permute(0, 3, 1, 2).float().to(device) / 255.
        h = m.maxpool(m.relu(m.bn1(m.conv1((x - mean) / std))))
        for l in ['layer1', 'layer2', 'layer3', 'layer4']:
            h = getattr(m, l)(h); out[l].append(h.half().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def embed(feats, layers, p, pre_dim, tgt_dim, bs=8):
    ref = feats[layers[0]].shape[-2:]
    pad = (p - 1) // 2
    res = []
    for i in range(0, feats[layers[0]].shape[0], bs):
        per = []
        for l in layers:
            f = feats[l][i:i + bs].float()
            b, c, h, w = f.shape
            u = F.unfold(f, kernel_size=p, padding=pad).reshape(b, c * p * p, h, w)
            if (h, w) != tuple(ref):
                u = F.interpolate(u, size=ref, mode='bilinear', align_corners=False)
            u = u.permute(0, 2, 3, 1).reshape(-1, 1, c * p * p)
            per.append(F.adaptive_avg_pool1d(u, pre_dim).squeeze(1))
        e = torch.stack(per, 1).reshape(per[0].shape[0], 1, -1)
        res.append(F.adaptive_avg_pool1d(e, tgt_dim).squeeze(1))
    return torch.cat(res).numpy().astype(np.float32), tuple(ref)


@torch.no_grad()
def greedy_coreset(x, ratio, proj_dim=128, n_start=10, seed=0, device='cpu'):
    g = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(x)
    z = (x @ (torch.randn(x.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim))) if proj_dim else x
    z = z.to(device)
    n = len(z); k = max(1, int(n * ratio)); zn = (z * z).sum(1)
    st = torch.from_numpy(np.random.default_rng(seed).choice(n, min(n_start, n), replace=False)).to(device)
    d = (zn[:, None] - 2 * z @ z[st].T + zn[st][None]).clamp_min(0).sqrt().mean(1)
    idx = []
    for _ in range(k):
        j = int(torch.argmax(d)); idx.append(j)
        d = torch.minimum(d, (zn - 2 * (z @ z[j]) + zn[j]).clamp_min(0).sqrt())
    return np.array(idx)


def aupro(masks, amaps, max_fpr=0.3, n_th=200):
    regions = []
    for m, a in zip(masks, amaps):
        if m.any():
            n, lab = cv2.connectedComponents(m.astype(np.uint8))
            regions += [np.sort(a[lab == r]) for r in range(1, n)]
    if not regions:
        return float('nan')
    neg = np.sort(amaps[~masks])
    ths = np.quantile(neg, np.linspace(1 - max_fpr, 1, n_th))
    fpr = 1 - np.searchsorted(neg, ths, side='right') / len(neg)
    pro = np.array([np.mean([1 - np.searchsorted(r, t, side='right') / len(r) for r in regions]) for t in ths])
    o = np.argsort(fpr); fpr, pro = np.append(fpr[o], max_fpr), np.append(pro[o], pro[o][-1])
    return np.trapz(pro, fpr) / max_fpr if hasattr(np, 'trapz') else np.trapezoid(pro, fpr) / max_fpr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kok', required=True)
    ap.add_argument('--tarama', nargs='*', default=[], help='param=v1,v2 ...  (parametreler: ' + ', '.join(DEFAULTS) + ')')
    ap.add_argument('--crop-yok', action='store_true', help='center-crop yapma (önerilir)')
    ap.add_argument('--cikti', default='patchcore_tarama.csv')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()

    grid = {}
    for t in a.tarama:
        k, v = t.split('=')
        grid[k] = [int(x) if k in INT else float(x) if k in FLOAT else x for x in v.split(',')]
    keys = list(grid)
    combos = [dict(DEFAULTS, **dict(zip(keys, vals))) for vals in itertools.product(*[grid[k] for k in keys])] or [dict(DEFAULTS)]
    # gömme anahtarına göre sırala ki önbellek işe yarasın
    ek = lambda c: (c['backbone'], c['layers'], c['patchsize'], c['pre_dim'], c['tgt_dim'], c['imagesize'])
    combos.sort(key=ek)

    tr, te, y, mfiles = load_split(a.kok)
    print(f'{len(tr)} eğitim, {len(te)} test ({y.sum()} anomali)')
    rows, cache = [], {}
    for c in combos:
        t0 = time.time()
        key = ek(c)
        if key not in cache:
            cache.clear()
            crop = c['imagesize']; resize = crop if a.crop_yok else int(round(crop * 256 / 224))
            m = get_backbone(c['backbone'], a.device)
            layers = c['layers'].split('+')
            Xtr = [read(f, None, resize, crop) for f in tr]
            Xte = [read(f, None, resize, crop) for f in te]
            etr, g = embed(features(m, Xtr, a.device), layers, c['patchsize'], c['pre_dim'], c['tgt_dim'])
            ete, _ = embed(features(m, Xte, a.device), layers, c['patchsize'], c['pre_dim'], c['tgt_dim'])
            gt = np.stack([read_mask(f, resize, crop) for f in mfiles])
            cache[key] = (etr, ete, g, gt)
        etr, ete, g, gt = cache[key]
        t_emb = time.time() - t0; t0 = time.time()
        if c['ratio'] >= 1:
            sel = np.arange(len(etr))
        elif c['sampler'] == 'random':
            sel = np.random.default_rng(0).choice(len(etr), int(len(etr) * c['ratio']), replace=False)
        else:
            sel = greedy_coreset(etr, c['ratio'], c['proj_dim'], device=a.device)
        bank = np.ascontiguousarray(etr[sel]); t_core = time.time() - t0; t0 = time.time()
        index = faiss.IndexFlatL2(bank.shape[1]); index.add(bank)
        D, _ = index.search(ete, c['k'])
        t_knn = (time.time() - t0) / len(te) * 1000
        ps = D.mean(1).reshape(len(te), *g)
        img = ps.reshape(len(te), -1).max(1)
        up = F.interpolate(torch.from_numpy(ps)[:, None], size=gt.shape[-2:], mode='bilinear', align_corners=False)[:, 0].numpy()
        am = np.stack([ndimage.gaussian_filter(x, c['sigma']) if c['sigma'] > 0 else x for x in up])
        p, r, _ = precision_recall_curve(y, img)
        res = dict(c, img_auroc=roc_auc_score(y, img), img_f1max=np.max(2 * p * r / np.maximum(p + r, 1e-12)),
                   bank=len(bank), t_embed_s=t_emb, t_coreset_s=t_core, knn_ms_per_img=t_knn)
        if gt.any():
            res.update(pix_auroc=roc_auc_score(gt.ravel(), am.ravel()), pix_ap=average_precision_score(gt.ravel(), am.ravel()),
                       aupro=aupro(gt, am))
        rows.append(res)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    with open(a.cikti, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys())); w.writeheader(); w.writerows(rows)
    print('yazıldı:', a.cikti)


if __name__ == '__main__':
    main()
