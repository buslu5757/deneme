# Threshold selection with normal-only validation data: what FPR / miss rate do you actually get on the test set?
import json, os, sys, numpy as np
import pc

OUT = os.environ.get('OUT', os.path.join(os.path.dirname(__file__), 'results.jsonl'))
CATS = sys.argv[1:] or ['candle', 'capsules', 'pcb1', 'macaroni2']
N_VAL = 40
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0,1,2').split(',')]


def scores(bank, e, n, grid):
    D, _ = pc.knn(bank, e, 1)
    return D[:, 0].reshape(n, -1).max(1)


for cat in CATS:
    d = pc.load_cat(cat)
    tr = d['train_img256']; te = d['test_img256']; y = d['test_label'].astype(bool)
    ftr = pc.extract('wrn50', tr, 224)               # cached (all 200 train images)
    fte = pc.extract('wrn50', te, 224)
    L = ['layer2', 'layer3']
    ete, _ = pc.embed(fte, L)
    for seed in SEEDS:
        perm = np.random.default_rng(100 + seed).permutation(len(tr))
        vi, ti = perm[:N_VAL], perm[N_VAL:]
        etr, grid = pc.embed({k: v[ti] for k, v in ftr.items()}, L)
        eva, _ = pc.embed({k: v[vi] for k, v in ftr.items()}, L)
        bank = etr[pc.greedy_coreset(etr, 0.01, seed=seed)]
        sv = scores(bank, eva, len(vi), grid)
        st = scores(bank, ete, len(te), grid)
        med = np.median(sv); mad = np.median(np.abs(sv - med))
        th = {'max(val)': sv.max(), 'p99(val)': np.percentile(sv, 99), 'p95(val)': np.percentile(sv, 95), 'p90(val)': np.percentile(sv, 90),
              'mean+3std': sv.mean() + 3 * sv.std(), 'z_MAD>3.5': med + 3.5 * 1.4826 * mad}
        # oracle F1-optimal threshold on test labels (what papers report)
        cand = np.unique(st); best = (0, None)
        for t in cand:
            p = st >= t; tp = (p & y).sum(); f1 = 2 * tp / (p.sum() + y.sum())
            if f1 > best[0]:
                best = (f1, t)
        th['oracle_F1(test)'] = best[1]
        for name, t in th.items():
            p = st >= t
            tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
            rec = dict(exp='threshold', cat=cat, seed=seed, method=name, thr=float(t),
                       fpr=float(fp / (~y).sum()), miss=float(fn / y.sum()),
                       f1=float(2 * tp / (2 * tp + fp + fn)), n_val=N_VAL)
            with open(OUT, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(rec, flush=True)
