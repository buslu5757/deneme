# Fill placeholders in 02_kendi_deneylerim.md from deneyler/tablolar.md (+ commentary file)
import sys, re, json
D = sys.argv[1]
T = open(f'{D}/deneyler/tablolar.md').read().split('\n')


def section(prefix, table_only=False):
    out, on = [], False
    for l in T:
        if l.startswith('**') and on:
            break
        if l.startswith(prefix):
            on = True
            if table_only:
                continue
        if on:
            out.append(l)
    if table_only:
        extra = [l for l in out if l.startswith('Kategori bazında')]
        out = [l for l in out if l.startswith('|')] + ([''] + extra if extra else [])
    return '\n'.join(out).strip()


doc = open(f'{D}/02_kendi_deneylerim.md').read()
doc = doc.replace('<!-- BASELINE_TABLE -->', section('**Tüm 12 VisA', True))
doc = doc.replace('<!-- CONTAM_TABLE -->', section('**Eğitim setine anomali', True))
doc = doc.replace('<!-- ROBUST_TABLE -->', section('**Test-zamanı kayma', True))
doc = doc.replace('<!-- THRESHOLD_TABLE -->', section('**Eşik seçimi', True))
# parameter sections: commentary json {title_prefix: [heading, figure or '', text]}
C = json.load(open(sys.argv[2]))
parts = []
for i, (pref, head, fig, txt) in enumerate(C):
    tab = section(pref, True)
    if pref.startswith('**Gauss'):
        pass
    parts.append(f'### 3.{i + 1} {head}\n\n' + (f'![{head}](figurler/{fig})\n\n' if fig else '') + tab + '\n\n' + txt.strip() + '\n')
doc = doc.replace('<!-- PARAM_SECTIONS -->', '\n'.join(parts))
open(f'{D}/02_kendi_deneylerim.md', 'w').write(doc)
print('filled', doc.count('<!--'))
