#!/usr/bin/env python3
"""Tables for the backbone sweep: CV (3 folds pooled) and test (mean over seeds) per backbone.
Usage (from the CiteAudit root):  python summarize_backbones.py results/classification/v10 [reference_dir_v5]
Reads  cv_<tag>_f{0,1,2}/oof.jsonl  and  final_<tag>_s{0,1,2}/ours_20r_test.jsonl ."""
import json, statistics, sys
from pathlib import Path

L = ['ACCURATE', 'NOT_ACCURATE', 'NOT ENOUGH INFO']
rd = lambda p: [json.loads(x) for x in open(p, encoding='utf8')]


def scores(rows):
    f = []
    for c in L:
        tp = sum(r['gold'] == c and r['prediction'] == c for r in rows)
        fp = sum(r['gold'] != c and r['prediction'] == c for r in rows)
        fn = sum(r['gold'] == c and r['prediction'] != c for r in rows)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.)
    acc = sum(r['gold'] == r['prediction'] for r in rows) / len(rows)
    return [acc, sum(f) / 3] + f


def main():
    root = Path(sys.argv[1]); ref = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    hdr = f'{"":22s} {"n":>5s} {"acc":>6s} {"macro":>6s} {"ACC":>6s} {"N_ACC":>6s} {"NEI":>6s}'
    tags = sorted({p.name[3:].rsplit('_f', 1)[0] for p in root.glob('cv_*_f*') if (p / 'oof.jsonl').exists()}
                  | {p.name[6:].rsplit('_s', 1)[0] for p in root.glob('final_*_s*')})
    print('CROSS-VALIDATED (train, 2141 citations)\n' + hdr)
    if ref:
        rows = sum((rd(ref / f'cv_nli_f{k}/oof.jsonl') for k in range(3)), [])
        print(f'{"reference DeBERTa":22s} {len(rows):5d} ' + ' '.join(f'{x:6.3f}' for x in scores(rows)))
    for t in tags:
        fs = [root / f'cv_{t}_f{k}/oof.jsonl' for k in range(3)]
        if all(f.exists() for f in fs):
            rows = sum((rd(f) for f in fs), []); m = scores(rows)
            print(f'{t:22s} {len(rows):5d} ' + ' '.join(f'{x:6.3f}' for x in m) +
                  ('   PASSES GATE' if m[1] >= 0.580 and m[3] >= 0.513 else ''))
    print('\nTEST (606 citations), mean ± sd over seeds\n' + hdr)
    for t in tags:
        runs = [rd(p / 'ours_20r_test.jsonl') for p in sorted(root.glob(f'final_{t}_s*')) if (p / 'ours_20r_test.jsonl').exists()]
        if runs:
            cols = list(zip(*[scores(r) for r in runs]))
            sd = lambda c: statistics.stdev(c) if len(c) > 1 else 0.
            print(f'{t + " (" + str(len(runs)) + " seeds)":22s} {len(runs[0]):5d} ' +
                  ' '.join(f'{statistics.mean(c):6.3f}' for c in cols) + '   sd macro %.3f' % sd(cols[1]))


main()
