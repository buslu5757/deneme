import json, os, sys, numpy as np, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = sys.argv[1]
FIG = os.path.join(OUTD, 'figurler'); os.makedirs(FIG, exist_ok=True)
R = [json.loads(l) for l in open(os.environ.get('RES', os.path.join(HERE, 'results.jsonl')))]
SC = ['candle', 'capsules', 'pcb1', 'macaroni2']
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT, 'xtick.color': TXT2,
                     'ytick.color': TXT2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                     'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def sel(exp=None, cats=SC, **kw):
    out = []
    for r in R:
        if exp and r['exp'] not in (exp if isinstance(exp, (list, tuple)) else [exp]):
            continue
        if cats and r['cat'] not in cats:
            continue
        if all(r.get(k, DEF.get(k)) == v for k, v in kw.items()):
            out.append(r)
    return out


DEF = dict(bb='wrn50', layers=['layer2', 'layer3'], patchsize=3, tgt_dim=1024, sampler='greedy', ratio=0.1, k=1,
           resize=256, crop=224, n_train=None, reweight_b=0, sqrt_dist=False, proj_dim=128, img_agg='max', seed=0)
BASE_EXPS = ['baseline', 'ratio', 'k', 'reweight', 'img_agg', 'proj_dim', 'seed', 'layers', 'patchsize', 'tgt_dim',
             'backbone', 'resolution', 'n_train']


def row(cfg, cats=SC, exps=BASE_EXPS):
    rs = [r for r in sel(exps, cats, **cfg)]
    by = {}
    for r in rs:
        by.setdefault(r['cat'], r)
    return by


def mean(by, key):
    v = [r[key] for r in by.values() if key in r]
    return np.mean(v) if v else float('nan')


METRICS = [('img_auroc', 'img AUROC'), ('pix_auroc', 'pix AUROC'), ('pix_ap', 'pix AP'), ('aupro', 'AUPRO')]


def table(title, rows, extra=('bank', 't_knn_per_img_ms'), ref=None):
    """rows: list of (label, cfg); ref: reference cfg for paired deltas"""
    refby = row(ref if ref is not None else rows[0][1])
    lines = [f'**{title}**', '',
             '| Ayar | ' + ' | '.join(m[1] for m in METRICS) + ' | Δ img AUROC | Δ AUPRO | ' + ' | '.join(f'img AUROC {c}' for c in SC) +
             (' | banka | kNN ms/görüntü' if extra else '') + ' |',
             '|' + '---|' * (3 + len(METRICS) + len(SC) + (2 if extra else 0))]
    for lab, cfg in rows:
        by = row(cfg)
        if not by:
            continue
        com = [c for c in by if c in refby]
        def dl(k):
            v = [by[c][k] - refby[c][k] for c in com if k in by[c] and k in refby[c]]
            return f'{100 * np.mean(v):+.1f}' if v else '–'
        deltas = [dl('img_auroc'), dl('aupro')]
        cells = [f'{100 * mean(by, k):.1f}' if not np.isnan(mean(by, k)) else '–' for k, _ in METRICS]
        pc = [f'{100 * by[c]["img_auroc"]:.1f}' if c in by else '–' for c in SC]
        ex = []
        if extra:
            ex = [f'{int(mean(by, "bank"))}', f'{mean(by, "t_knn_per_img_ms"):.1f}']
        n = len(by)
        lines.append(f'| {lab}' + ('' if n == len(SC) else f' (n={n})') + ' | ' + ' | '.join(cells + deltas + pc + ex) + ' |')
    return '\n'.join(lines) + '\n'


md = ['# Deney tabloları (otomatik üretildi)', '',
      'Tüm değerler 4 VisA kategorisinin (candle, capsules, pcb1, macaroni2) ortalamasıdır, %. '
      'Varsayılan: WRN50 (timm), layer2+3, p=3, 1024-d, greedy coreset %10, k=1, 256→224 crop, 200 eğitim görüntüsü.', '']

md.append(table('Coreset oranı ve örnekleyici', ref=dict(ratio=0.1), rows=[
    ('%100 (coreset yok)', dict(sampler='none', ratio=1.0)),
    ('greedy %25', dict(ratio=0.25)), ('greedy %10 (baseline)', dict(ratio=0.1)), ('greedy %5', dict(ratio=0.05)),
    ('greedy %1', dict(ratio=0.01)), ('greedy %0.1', dict(ratio=0.001)),
    ('random %25', dict(sampler='random', ratio=0.25)), ('random %10', dict(sampler='random', ratio=0.1)),
    ('random %1', dict(sampler='random', ratio=0.01)), ('random %0.1', dict(sampler='random', ratio=0.001))]))
md.append(table('Skorlama: k (komşu ortalaması), Eq.7 yeniden ağırlıklandırma, görüntü skoru birleştirme (greedy %10)', ref=dict(), rows=[
    ('k=1, max (baseline)', dict()), ('k=3', dict(k=3)), ('k=5', dict(k=5)), ('k=9', dict(k=9)),
    ('k=5, sqrt uzaklık', dict(k=5, sqrt_dist=True)),
    ('Eq.7 reweight b=3', dict(reweight_b=3)), ('Eq.7 reweight b=9 (anomalib varsayılanı)', dict(reweight_b=9)),
    ('görüntü skoru = top-10 yama ort.', dict(img_agg='top10')), ('top-50 yama ort.', dict(img_agg='top50')),
    ('tüm yamaların ortalaması', dict(img_agg='mean'))], extra=False))
md.append(table('Katman seçimi (greedy %1)', ref=dict(ratio=0.01), rows=[
    ('layer1', dict(ratio=0.01, layers=['layer1'])), ('layer2', dict(ratio=0.01, layers=['layer2'])),
    ('layer3', dict(ratio=0.01, layers=['layer3'])), ('layer1+2', dict(ratio=0.01, layers=['layer1', 'layer2'])),
    ('layer2+3 (varsayılan)', dict(ratio=0.01)), ('layer1+2+3', dict(ratio=0.01, layers=['layer1', 'layer2', 'layer3']))]))
md.append(table('Komşuluk (patch) boyutu p (greedy %1)', ref=dict(ratio=0.01), rows=[
    (f'p={p}', dict(ratio=0.01, patchsize=p)) for p in [1, 3, 5, 7]]))
md.append(table('Öznitelik boyutu (target_embed_dimension, greedy %1)', ref=dict(ratio=0.01), rows=[
    (f'{d}', dict(ratio=0.01, tgt_dim=d)) for d in [128, 256, 512, 1024]]))
md.append(table('Backbone ve çözünürlük (greedy %1)', ref=dict(ratio=0.01), rows=[
    ('WRN50, 256→224 crop', dict(ratio=0.01)), ('ResNet18, 256→224 crop', dict(ratio=0.01, bb='r18')),
    ('WRN50, 256 (crop yok)', dict(ratio=0.01, resize=256, crop=256)),
    ('WRN50, 366→320 crop', dict(ratio=0.01, resize=366, crop=320))]))
md.append(table('Coreset projeksiyon boyutu ve tohum (greedy %1)', ref=dict(ratio=0.01), rows=[
    ('proj 16', dict(ratio=0.01, proj_dim=16)), ('proj 32', dict(ratio=0.01, proj_dim=32)),
    ('proj 128 (varsayılan)', dict(ratio=0.01)), ('projeksiyon yok (1024)', dict(ratio=0.01, proj_dim=0)),
    ('seed 1', dict(ratio=0.01, seed=1)), ('seed 2', dict(ratio=0.01, seed=2))]))
md.append(table('Eğitim görüntü sayısı (n<5: coreset yok, n≥5: greedy %10)', ref=dict(), rows=[
    (f'n={n}', dict(n_train=n, ratio=0.1 if n >= 5 else 1.0)) for n in [1, 2, 5, 10, 25, 50, 100]] +
    [('n=200 (tümü)', dict())]))

# sigma table
sg = collections.defaultdict(dict)
for r in sel('sigma'):
    sg[r['sigma']][r['cat']] = r
if sg:
    md += ['**Gauss yumuşatma σ (greedy %10 haritası üzerinde, post-hoc)**', '', '| σ | pix AUROC | pix AP | AUPRO |', '|---|---|---|---|']
    for s in sorted(sg):
        by = sg[s]
        md.append(f'| {s} | {100 * mean(by, "pix_auroc"):.2f} | {100 * mean(by, "pix_ap"):.2f} | {100 * mean(by, "aupro"):.2f} |')
    md.append('')

# other 8 categories baseline
oth = [r for r in R if r['exp'] in ('baseline', 'ratio') and r['cat'] not in SC]
allc = sorted(set(r['cat'] for r in R if r['exp'] in ('baseline', 'ratio')))
if oth:
    md += ['**Tüm 12 VisA kategorisi — baseline (greedy %10) ve greedy %1**', '',
           '| kategori | img AUROC %10 | pix AUROC %10 | pix AP %10 | AUPRO %10 | img AUROC %1 | pix AP %1 |', '|---|---|---|---|---|---|---|']
    acc = collections.defaultdict(list)
    for c in allc:
        b = [r for r in R if r['cat'] == c and r['exp'] == 'baseline']
        o = [r for r in R if r['cat'] == c and r['exp'] == 'ratio' and r.get('ratio') == 0.01 and r.get('sampler', 'greedy') == 'greedy']
        if not b:
            continue
        b = b[0]; o = o[0] if o else {}
        vals = [b['img_auroc'], b['pix_auroc'], b['pix_ap'], b['aupro'], o.get('img_auroc', np.nan), o.get('pix_ap', np.nan)]
        for i, v in enumerate(vals):
            acc[i].append(v)
        md.append(f'| {c} | ' + ' | '.join(f'{100 * v:.1f}' for v in vals) + ' |')
    md.append('| **ortalama** | ' + ' | '.join(f'**{100 * np.nanmean(acc[i]):.1f}**' for i in range(6)) + ' |')
    md.append('')

# contamination
ct = [r for r in R if r['exp'] == 'contam']
if ct:
    md += ['**Eğitim setine anomali karışması (kontaminasyon)** — img AUROC, ' + f'kategoriler: {", ".join(sorted(set(r["cat"] for r in ct)))} (ortalama). '
           '"overlap": eğitime karıştırılan anomali görüntüleri test setinde de duruyor (aynı görüntü — en kötü durum); '
           '"no-overlap": karıştırılanlar test setinden çıkarıldı (benzer ama farklı anomaliler). %5 = eğitim setinin %5\'i kadar anomali görüntüsü eklendi.', '',
           '| örnekleyici | %0 | %5 overlap | %10 overlap | %5 no-overlap | %10 no-overlap | pix AUROC %10 overlap |', '|---|---|---|---|---|---|---|']
    for smp, rt in [('greedy', 0.1), ('greedy', 0.01), ('random', 0.1)]:
        def m(fr, key):
            v = [r[key] for r in ct if r['sampler'] == smp and r['ratio'] == rt and r['frac'] == fr]
            return f'{100 * np.mean(v):.1f}' if v else '–'
        md.append(f'| {smp} %{rt * 100:g} | {m(0.0, "img_auroc_overlap")} | {m(0.05, "img_auroc_overlap")} | {m(0.1, "img_auroc_overlap")} | '
                  f'{m(0.05, "img_auroc_noov")} | {m(0.1, "img_auroc_noov")} | {m(0.1, "pix_auroc_overlap")} |')
    md.append('')

rb = [r for r in R if r['exp'] == 'robust']
if rb:
    NAMES = {'none': 'temiz', 'bright0.8': 'parlaklık ×0.8', 'bright1.2': 'parlaklık ×1.2', 'blur1.5': 'Gauss blur σ=1.5',
             'noise10': 'Gauss gürültü σ=10', 'jpeg30': 'JPEG kalite 30', 'rot5': 'rotasyon 5°', 'rot15': 'rotasyon 15°', 'shift8': 'öteleme 8 px'}
    md += ['**Test-zamanı kayma (drift) — banka temiz eğitimden (greedy %1), test görüntüleri bozuldu.** '
           f'Kategoriler: {sorted(set(r["cat"] for r in rb))}. "Sadece normaller kaydı": bozulmuş normal vs temiz anomali. '
           '"FP oranı": temiz normal skorların 95. yüzdeliği eşik alınınca bozulmuş normallerin eşiği aşma oranı (temizde ~%5).', '',
           '| bozulma | img AUROC | pix AUROC | img AUROC (sadece normaller kaydı) | FP oranı @temiz-95p |', '|---|---|---|---|---|']
    for k, nm in NAMES.items():
        v = [r for r in rb if r['kind'] == k]
        if v:
            md.append(f'| {nm} | {100*np.mean([r["img_auroc"] for r in v]):.1f} | {100*np.mean([r["pix_auroc"] for r in v]):.1f} | '
                      f'{100*np.mean([r["img_auroc_normals_drifted"] for r in v]):.1f} | {100*np.mean([r["fp_rate_at_clean95"] for r in v]):.0f}% |')
    md.append('')

th = [r for r in R if r['exp'] == 'threshold']
if th:
    md += ['**Eşik seçimi — sadece normal doğrulama görüntüleriyle (gerçek hayat) vs test etiketleriyle (makale).** '
           f'Kategoriler: {", ".join(sorted(set(r["cat"] for r in th)))}; 160 eğitim + 40 normal doğrulama görüntüsü, greedy %1, '
           '3 farklı bölme ortalaması. FPR: normal test görüntülerinin hatalı alarm oranı; kaçırma: anomalilerin kaçırılma oranı.', '',
           '| eşik yöntemi | FPR | kaçırma | F1 |', '|---|---|---|---|']
    for mth in ['max(val)', 'p99(val)', 'p95(val)', 'p90(val)', 'mean+3std', 'z_MAD>3.5', 'oracle_F1(test)']:
        v = [r for r in th if r['method'] == mth]
        if v:
            nm = {'oracle_F1(test)': 'F1-optimal (test etiketleriyle — makalelerdeki "hile")', 'max(val)': 'doğrulama maks.',
                  'p99(val)': 'doğrulama 99. yüzdelik', 'p95(val)': 'doğrulama 95. yüzdelik', 'p90(val)': 'doğrulama 90. yüzdelik',
                  'mean+3std': 'ortalama + 3·std', 'z_MAD>3.5': 'modifiye z-skor > 3.5 (medyan/MAD)'}[mth]
            md.append(f'| {nm} | {100*np.mean([r["fpr"] for r in v]):.1f}% | {100*np.mean([r["miss"] for r in v]):.1f}% | {100*np.mean([r["f1"] for r in v]):.1f} |')
    md.append('')
    md.append('Kategori bazında (doğrulama 95. yüzdelik / F1-optimal): ' + '; '.join(
        f'{c}: kaçırma {100*np.mean([r["miss"] for r in th if r["cat"]==c and r["method"]=="p95(val)"]):.0f}% / {100*np.mean([r["miss"] for r in th if r["cat"]==c and r["method"]=="oracle_F1(test)"]):.0f}%'
        for c in sorted(set(r['cat'] for r in th))))
    md.append('')

open(os.path.join(OUTD, 'deneyler', 'tablolar.md'), 'w').write('\n'.join(md))


# ---------------- figures
def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)


# 1 coreset
ratios = [0.001, 0.01, 0.05, 0.1, 0.25]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, key, lab in [(axs[0], 'img_auroc', 'Görüntü AUROC (%)'), (axs[1], 'aupro', 'AUPRO (%)')]:
    for smp, col, name in [('greedy', BLUE, 'greedy coreset'), ('random', ORANGE, 'rastgele')]:
        xs, ys = [], []
        for rt in ratios:
            by = row(dict(sampler=smp, ratio=rt))
            if len(by) == len(SC):
                xs.append(rt * 100); ys.append(100 * mean(by, key))
        ax.plot(xs, ys, color=col, marker='o', ms=6, label=name)
    full = row(dict(sampler='none', ratio=1.0), cats=SC[:2])
    ax.set_xscale('log'); ax.set_xlabel('Hafıza bankasında tutulan oran (%)'); ax.set_ylabel(lab)
    ax.set_xlim(0.07, 60)
axs[0].legend(frameon=False, loc='lower right')
fig.subplots_adjust(wspace=0.28)
fig.suptitle('Coreset oranı: greedy vs rastgele (VisA, 4 kategori ort.)', color=TXT)
save(fig, 'coreset_orani.png')

# 2 few-shot
ns = [1, 2, 5, 10, 25, 50, 100, 200]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, key, lab in [(axs[0], 'img_auroc', 'Görüntü AUROC (%)'), (axs[1], 'aupro', 'AUPRO (%)')]:
    xs, ys = [], []
    for n in ns:
        by = row(dict(n_train=n, ratio=0.1 if n >= 5 else 1.0)) if n < 200 else row(dict())
        if len(by) == len(SC):
            xs.append(n); ys.append(100 * mean(by, key))
    ax.plot(xs, ys, color=BLUE, marker='o', ms=6)
    for x, y in zip(xs, ys):
        if x in (1, 10, 200):
            ax.annotate(f'{y:.1f}', (x, y), xytext=(0, 8), textcoords='offset points', ha='center', color=TXT, fontsize=9)
    ax.set_xscale('log'); ax.set_xlabel('Eğitim görüntüsü sayısı'); ax.set_ylabel(lab)
fig.suptitle('Az örnekle PatchCore (VisA, 4 kategori ort.)', color=TXT)
save(fig, 'egitim_sayisi.png')

# 3 sigma
if sg:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    ss = sorted(sg)
    for ax, key, lab in [(axs[0], 'pix_auroc', 'Piksel AUROC (%)'), (axs[1], 'pix_ap', 'Piksel AP (%)')]:
        ax.plot(ss, [100 * mean(sg[s], key) for s in ss], color=BLUE, marker='o', ms=6)
        ax.axvline(4, color=TXT2, lw=1, ls='--'); ax.text(4.2, ax.get_ylim()[0], 'σ=4 (varsayılan)', color=TXT2, fontsize=8, va='bottom')
        ax.set_xlabel('Gauss σ (piksel)'); ax.set_ylabel(lab)
    fig.suptitle('Harita yumuşatma: AUROC ↑ ama küçük defekt AP ↓', color=TXT)
    save(fig, 'sigma.png')

# 4 layers / patch / dim bars
def bars(name, title, items):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    labs = [i[0] for i in items]
    for ax, key, lab in [(axs[0], 'img_auroc', 'Görüntü AUROC (%)'), (axs[1], 'pix_ap', 'Piksel AP (%)')]:
        vals = [100 * mean(row(c), key) for _, c in items]
        part = [len(row(c)) < len(SC) for _, c in items]
        cols = ['#a9cdf4' if p else BLUE for p in part]
        ax.bar(range(len(vals)), vals, color=cols, width=0.6, edgecolor='white', linewidth=2)
        lo = np.nanmin(vals); hi = np.nanmax(vals)
        ax.set_ylim(max(0, lo - (hi - lo) * 0.6 - 1), hi + (hi - lo) * 0.25 + 0.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=TXT)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels([l + ('*' if p else '') for l, p in zip(labs, part)], fontsize=8); ax.set_ylabel(lab); ax.grid(axis='x', visible=False)
    if any(part):
        title += '\n* açık renk: sadece candle (diğerleri 4 kategori ortalaması) — doğrudan kıyaslama yapma'
    fig.suptitle(title, color=TXT, fontsize=11, y=1.08 if any(part) else 0.98)
    save(fig, name)


bars('katmanlar.png', 'Katman seçimi (WRN50, greedy %1)', [
    ('L1', dict(ratio=0.01, layers=['layer1'])), ('L2', dict(ratio=0.01, layers=['layer2'])),
    ('L3', dict(ratio=0.01, layers=['layer3'])), ('L1+2', dict(ratio=0.01, layers=['layer1', 'layer2'])),
    ('L2+3', dict(ratio=0.01)), ('L1+2+3', dict(ratio=0.01, layers=['layer1', 'layer2', 'layer3']))])
bars('patch_boyutu.png', 'Komşuluk boyutu p (greedy %1)', [(f'p={p}', dict(ratio=0.01, patchsize=p)) for p in [1, 3, 5, 7]])
bars('boyut.png', 'Öznitelik boyutu (greedy %1)', [(f'{d}', dict(ratio=0.01, tgt_dim=d)) for d in [128, 256, 512, 1024]])
bars('backbone_cozunurluk.png', 'Backbone ve çözünürlük (greedy %1)', [
    ('WRN50\n224', dict(ratio=0.01)), ('R18\n224', dict(ratio=0.01, bb='r18')),
    ('WRN50\n256 crop yok', dict(ratio=0.01, resize=256, crop=256)), ('WRN50\n320', dict(ratio=0.01, resize=366, crop=320))])

# 5 anomaly maps
cats = [c for c in SC if os.path.exists(os.path.join(HERE, f'maps_{c}.npz'))]
if cats:
    fig, axs = plt.subplots(len(cats), 6, figsize=(13, 2.3 * len(cats)))
    axs = np.atleast_2d(axs)
    for i, c in enumerate(cats):
        z = np.load(os.path.join(HERE, f'maps_{c}.npz'))
        vmax = np.percentile(z['amap'], 99.5)
        for j in range(3):
            a = axs[i, 2 * j]; b = axs[i, 2 * j + 1]
            a.imshow(z['img'][j]); a.contour(z['mask'][j], levels=[0.5], colors=['#ec4647'], linewidths=1)
            b.imshow(z['img'][j]); b.imshow(z['amap'][j], cmap='magma', alpha=0.55, vmin=np.percentile(z['amap'], 5), vmax=vmax)
            for x in (a, b):
                x.set_xticks([]); x.set_yticks([]); x.grid(False)
            if i == 0:
                a.set_title('görüntü + GT', fontsize=9); b.set_title('anomali haritası', fontsize=9)
        axs[i, 0].set_ylabel(c, fontsize=10)
    fig.suptitle('PatchCore anomali haritaları (WRN50, %10, σ=4) — kırmızı kontur: gerçek defekt', color=TXT)
    save(fig, 'anomali_haritalari.png')

# 6 contamination
if ct:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, ttl in [(axs[0], 'img_auroc_overlap', 'Karışan anomaliler testte de var'),
                         (axs[1], 'img_auroc_noov', 'Karışanlar testten çıkarıldı')]:
        for (smp, rt), col in zip([('greedy', 0.1), ('greedy', 0.01), ('random', 0.1)], [BLUE, AQUA, ORANGE]):
            xs, ys = [], []
            for fr in [0.0, 0.05, 0.1]:
                v = [r[key] for r in ct if r['sampler'] == smp and r['ratio'] == rt and r['frac'] == fr]
                if v:
                    xs.append(fr * 100); ys.append(100 * np.mean(v))
            if xs:
                ax.plot(xs, ys, color=col, marker='o', ms=6, label=f'{smp} %{rt * 100:g}')
        ax.set_xlabel('Eğitim setine karışan anomali oranı (%)'); ax.set_xticks([0, 5, 10])
        ax.set_title(ttl, color=TXT, fontsize=10)
    axs[0].set_ylabel('Görüntü AUROC (%)'); axs[0].legend(frameon=False)
    fig.suptitle('Kirli eğitim verisi: greedy coreset aykırıları seçer, aynı defekt tipi görülmez olur', color=TXT, fontsize=11, y=1.03)
    save(fig, 'kontaminasyon.png')

# 7 robustness
rb = [r for r in R if r['exp'] == 'robust']
if rb:
    kinds = ['none', 'bright0.8', 'bright1.2', 'rot5', 'shift8', 'blur1.5', 'noise10', 'rot15', 'jpeg30']
    labs = ['temiz', 'parlak.\n×0.8', 'parlak.\n×1.2', 'rot\n5°', 'öteleme\n8px', 'blur\nσ1.5', 'gürültü\nσ10', 'rot\n15°', 'JPEG\nq30']
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, ttl, sc in [(axs[0], 'img_auroc', 'Görüntü AUROC (tüm test bozuk) %', 100),
                             (axs[1], 'fp_rate_at_clean95', 'Bozuk normallerde yanlış alarm % (eşik: temiz 95p)', 100)]:
        vals = [sc * np.mean([r[key] for r in rb if r['kind'] == k]) for k in kinds]
        ax.bar(range(len(kinds)), vals, color=BLUE if key == 'img_auroc' else ORANGE, width=0.6, edgecolor='white', linewidth=2)
        for x, v in enumerate(vals):
            ax.text(x, v + 1, f'{v:.0f}', ha='center', fontsize=8, color=TXT)
        ax.set_xticks(range(len(kinds))); ax.set_xticklabels(labs, fontsize=8); ax.set_title(ttl, color=TXT, fontsize=10)
        ax.grid(axis='x', visible=False); ax.set_ylim(0, 108)
    fig.suptitle(f'Test-zamanı kayma: banka temiz veriyle kuruldu ({", ".join(sorted(set(r["cat"] for r in rb)))})', color=TXT, fontsize=11, y=1.03)
    save(fig, 'drift.png')
print('ok')
