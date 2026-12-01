#!/usr/bin/env python3
"""Compile every Citation Checker output into results/RESULTS.md, results/summary.json and figures.

    python compile_outputs.py --citeaudit PATH/TO/CiteAudit [--final-repo PATH/TO/citation-integrity] [--out results]

What it reads (each part is skipped, and reported as pending, if its files are missing):

  CiteAudit (team repo, labels ACCURATE / NOT_ACCURATE / NOT ENOUGH INFO)
    results/classification/v5/          reference DeBERTa-v3 NLI classifier: CV out-of-fold + 3 test seeds
    results/classification/release/     released checkpoint, seeds 0-2 and the soup
    results/classification/v10/         backbone sweep from citeaudit_run.sh backbones   (new runs)
    results/multivers_arms/             MultiVerS on paper / ours / gold evidence         (new runs)
    results/retrieval/v10/              reranker depth 60 / 100 / frozen encoder         (new runs)

  citation-integrity (final repo, labels ACCURATE / NOT_ACCURATE / IRRELEVANT)
    runs/*-local/**/metrics.json        reruns from final_repo_run.sh                    (new runs)

To add the CARC results, unzip citeaudit_results.zip inside the CiteAudit folder and
final_repo_results.zip inside the citation-integrity folder, then run this script again.
Every classification number is recomputed from stored predictions; nothing is copied by hand
except the published paper targets and the retrieval rows marked "reported".
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

L = ['ACCURATE', 'NOT_ACCURATE', 'NOT ENOUGH INFO']
GATE_MACRO, GATE_NACC = 0.580, 0.513

# Published targets (Sarol et al. 2024) and the team's reproduction, from CiteAudit's README.
PAPER = {'acc': 0.59, 'macro': 0.52, 'ACC': 0.69, 'N_ACC': 0.43, 'NEI': 0.42}
PAPER_REPRO = {'acc': 0.584, 'macro': 0.524, 'ACC': 0.692, 'N_ACC': 0.426, 'NEI': 0.455}
# Retrieval on test as reported in CiteAudit's README (pooled Recall@k, MRR cut at 20).
RETRIEVAL_REPORTED = {
    'Paper (published)':                 {'Recall@1': .09, 'Recall@5': .28, 'Recall@10': .40, 'Recall@20': .53, 'MRR': .32},
    'BM25 only':                         {'Recall@1': .080, 'Recall@5': .220, 'Recall@10': .319, 'Recall@20': .444, 'MRR': .257, 'AllGold@20': .290},
    'BM25 + MonoT5 (paper pipeline)':    {'Recall@1': .100, 'Recall@5': .298, 'Recall@10': .422, 'Recall@20': .529, 'MRR': .323, 'AllGold@20': .372},
    'BM25 + PubMedBERT (ours)':          {'Recall@1': .119, 'Recall@5': .385, 'Recall@10': .523, 'Recall@20': .638, 'MRR': .365, 'AllGold@20': .493},
}
BACKBONE_NAMES = {
    'nli_roberta': 'RoBERTa-large-MNLI', 'nli_bart': 'BART-large-MNLI', 'nli_xenc': 'DeBERTa-v3-large cross-encoder NLI',
    'deb_fresh': 'DeBERTa-v3-large (new head)', 'bio_base': 'BiomedBERT-base (new head)',
    'bio_large': 'BiomedBERT-large (new head)', 'biolink': 'BioLinkBERT-large (new head)', 'scibert': 'SciBERT (new head)',
}
COLS = ['acc', 'macro', 'ACC', 'N_ACC', 'NEI']


def rd(p):
    return [json.loads(x) for x in open(p, encoding='utf8') if x.strip()]


def scores(rows, labels=L):
    f = []
    for c in labels:
        tp = sum(r['gold'] == c and r['prediction'] == c for r in rows)
        fp = sum(r['gold'] != c and r['prediction'] == c for r in rows)
        fn = sum(r['gold'] == c and r['prediction'] != c for r in rows)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.)
    acc = sum(r['gold'] == r['prediction'] for r in rows) / len(rows)
    return dict(zip(COLS, [acc, sum(f) / len(f)] + f))


def mean_sd(list_of_dicts):
    out = {k: statistics.mean(d[k] for d in list_of_dicts) for k in COLS}
    out['sd_macro'] = statistics.stdev([d['macro'] for d in list_of_dicts]) if len(list_of_dicts) > 1 else 0.
    out['n_seeds'] = len(list_of_dicts)
    return out


def fmt_row(name, m, n=None, extra=''):
    cells = [name] + ([str(n)] if n is not None else []) + [f'{m[k]:.3f}' for k in COLS]
    return '| ' + ' | '.join(cells) + ' |' + extra


def table_header(with_n=True):
    h = ['System'] + (['n'] if with_n else []) + ['Accuracy', 'Macro-F1', 'ACCURATE F1', 'NOT ACCURATE F1', 'NEI F1']
    return '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h)


# ----------------------------------------------------------------------------- CiteAudit parts
def reference(ca):
    v5 = ca / 'results/classification/v5'
    if not (v5 / 'cv_nli_f0/oof.jsonl').exists():
        return None
    cv_rows = sum((rd(v5 / f'cv_nli_f{k}/oof.jsonl') for k in range(3)), [])
    seeds = [scores(rd(p / 'ours_20r_test.jsonl')) for p in sorted(v5.glob('final_nli_s*'))
             if (p / 'ours_20r_test.jsonl').exists()]
    rel = ca / 'results/classification/release'
    release = {p.name.replace('preds_', ''): scores(rd(p / 'ours_20r_test.jsonl'))
               for p in sorted(rel.glob('preds_*')) if (p / 'ours_20r_test.jsonl').exists()}
    return {'cv': scores(cv_rows), 'cv_n': len(cv_rows), 'test_seeds': mean_sd(seeds) if seeds else None,
            'release': release}


def backbones(ca):
    root = ca / 'results/classification/v10'
    if not root.exists():
        return None
    tags = sorted({p.name[3:].rsplit('_f', 1)[0] for p in root.glob('cv_*_f*')} |
                  {p.name[6:].rsplit('_s', 1)[0] for p in root.glob('final_*_s*')})
    out = {}
    for t in tags:
        fs = [root / f'cv_{t}_f{k}/oof.jsonl' for k in range(3)]
        cv = scores(sum((rd(f) for f in fs), [])) if all(f.exists() for f in fs) else None
        runs = [scores(rd(p / 'ours_20r_test.jsonl')) for p in sorted(root.glob(f'final_{t}_s*'))
                if (p / 'ours_20r_test.jsonl').exists()]
        out[t] = {'cv': cv, 'cv_folds_done': sum(f.exists() for f in fs),
                  'test': mean_sd(runs) if runs else None,
                  'passes_gate': bool(cv and cv['macro'] >= GATE_MACRO and cv['N_ACC'] >= GATE_NACC)}
    return out


def multivers_arms(ca):
    root = ca / 'results/multivers_arms'
    if not root.exists():
        return None
    arms = defaultdict(list)
    for d in sorted(root.glob('*_s*')):
        tests = [p for p in d.glob('*test*.jsonl')]
        if tests:
            arms[d.name.rsplit('_s', 1)[0]].append(scores(rd(tests[0])))
    return {a: mean_sd(v) for a, v in arms.items()} or None


def reranker(ca):
    root = ca / 'results/retrieval/v10'
    if not root.exists():
        return None
    out = {}
    for p in sorted(root.glob('test_*.metrics.json')):
        m = json.load(open(p))['metrics']
        # The paper's (and CiteAudit README's) definitions: recall pooled over evidence sentences
        # (Recall@k_micro) and MRR over every citation (MRR_paper). Fall back to per-query means.
        row = {f'Recall@{k}': m.get(f'Recall@{k}_micro', m.get(f'Recall@{k}')) for k in (1, 5, 10, 20)}
        row['MRR'] = m.get('MRR_paper', m.get('MRR'))
        row['AllGold@20'] = m.get('AllGold@20')
        out[p.name[5:-len('.metrics.json')]] = {k: v for k, v in row.items() if v is not None}
    return out or None


# ----------------------------------------------------------------------------- final repo part
def final_repo(fr):
    if fr is None or not (fr / 'runs').exists():
        return None
    groups = defaultdict(list)
    for p in sorted((fr / 'runs').glob('*-local/**/metrics.json')):
        run = p.relative_to(fr / 'runs').parts[0]
        name = re.sub(r'(-s\d+)?-local$', '', run)
        m = json.load(open(p))
        pc = m.get('per_class', {})
        groups[name].append({'micro': m.get('micro_f1'), 'macro': m.get('macro_f1'),
                             **{k: pc.get(k, {}).get('f1') for k in ['ACCURATE', 'NOT_ACCURATE', 'IRRELEVANT']}})
    out = {}
    for name, rows in groups.items():
        keys = rows[0].keys()
        out[name] = {k: statistics.mean(r[k] for r in rows if r[k] is not None) for k in keys
                     if any(r[k] is not None for r in rows)}
        out[name]['n_runs'] = len(rows)
    return out or None


# ----------------------------------------------------------------------------- figures
def figures(out, ref, bb, rr):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed: skipping figures')
        return []
    INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
    SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
    made = []
    fig_dir = out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test macro-F1 by system (one measure, horizontal bars, baseline in gray)
    bars = [('Sarol et al. 2024 (reproduced)', PAPER_REPRO['macro'], '#9c9c9c')]
    if ref and ref['test_seeds']:
        bars.append(('DeBERTa-v3 NLI, 3-seed mean', ref['test_seeds']['macro'], SERIES[0]))
    if ref and 'soup' in ref['release']:
        bars.append(('Released model soup', ref['release']['soup']['macro'], SERIES[0]))
    for t, v in (bb or {}).items():
        if v['test']:
            bars.append((BACKBONE_NAMES.get(t, t), v['test']['macro'], SERIES[1]))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(bars) + 1.6))
    names, vals, cols = zip(*bars)
    y = range(len(bars))[::-1]
    ax.barh(list(y), vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f'{v:.3f}', va='center', fontsize=9, color=INK)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, max(vals) + 0.08)
    ax.set_xlabel('Macro-F1 on test (606 citations)')
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    legend = [Patch(color='#9c9c9c', label='Paper baseline'), Patch(color=SERIES[0], label='Team results (CiteAudit)')]
    if any(c == SERIES[1] for c in cols):
        legend.append(Patch(color=SERIES[1], label='New backbone runs (mean of seeds)'))
    ax.legend(handles=legend, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.4, -0.22), ncol=3)
    ax.set_title('Citation classification, test macro-F1', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); p = fig_dir / 'classification_test_macro_f1.png'; fig.savefig(p, dpi=200); plt.close(fig)
    made.append(p)

    # 2. Retrieval Recall@k
    ks = [1, 5, 10, 20]
    lines = {k: v for k, v in RETRIEVAL_REPORTED.items() if k != 'Paper (published)'}
    for name, m in (rr or {}).items():
        lines[f'PubMedBERT reranker, {name} (new)'] = m
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (name, m) in enumerate(lines.items()):
        ys = [m[f'Recall@{k}'] for k in ks]
        ax.plot(ks, ys, color=SERIES[i % 8], lw=2, marker='o', ms=5, label=name)
        ax.text(20.6, ys[-1], f'{ys[-1]:.3f}', va='center', fontsize=9, color=INK)
    ax.set_xticks(ks); ax.set_xlim(0, 23); ax.set_ylim(0, 0.75)
    ax.set_xlabel('k (sentences kept)'); ax.set_ylabel('Recall@k (test)')
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    ax.set_title('Evidence retrieval on test', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); p = fig_dir / 'retrieval_recall_at_k.png'; fig.savefig(p, dpi=200); plt.close(fig)
    made.append(p)

    # 3. Backbone sweep, CV macro-F1 against the pre-registered gate
    cv = [(BACKBONE_NAMES.get(t, t), v['cv']['macro']) for t, v in (bb or {}).items() if v['cv']]
    if cv:
        if ref:
            cv.append(('DeBERTa-v3 NLI (reference)', ref['cv']['macro']))
        cv.sort(key=lambda x: x[1])
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(cv) + 1.2))
        ax.barh(range(len(cv)), [v for _, v in cv], height=0.6,
                color=['#9c9c9c' if 'reference' in n else SERIES[0] for n, _ in cv])
        ax.axvline(GATE_MACRO, color=INK2, ls='--', lw=1)
        ax.text(GATE_MACRO + 0.004, -0.75, f'gate {GATE_MACRO}', fontsize=8, color=INK2)
        for i, (_, v) in enumerate(cv):
            ax.text(v - 0.006, i, f'{v:.3f}', va='center', ha='right', fontsize=9, color='white')
        ax.set_yticks(range(len(cv)), [n for n, _ in cv]); ax.set_xlim(0, max(max(v for _, v in cv), GATE_MACRO) + 0.06); ax.set_ylim(-1, len(cv) - 0.4)
        ax.set_xlabel('Cross-validated macro-F1 (train, 2,141 citations)')
        ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_title('Classifier backbone sweep', loc='left', fontsize=11, color=INK)
        fig.tight_layout(); p = fig_dir / 'backbone_sweep_cv.png'; fig.savefig(p, dpi=200); plt.close(fig)
        made.append(p)
    return made


# ----------------------------------------------------------------------------- report
def report(ref, bb, mv, rr, fr):
    o = ['# Citation Checker: compiled results', '',
         'Generated by `python compile_outputs.py`. Classification numbers are recomputed from the stored '
         'prediction files; the paper rows and the retrieval rows marked *reported* come from the '
         '[CiteAudit README](https://github.com/SapnilPatel/CiteAudit#results). Test split: 20 articles, 606 citations.', '']

    o += ['## 1. Classification on test', '', table_header(with_n=False),
          fmt_row('*Sarol et al. 2024, published*', PAPER),
          fmt_row('Sarol et al. 2024, reproduced (reported)', PAPER_REPRO)]
    if ref and ref['test_seeds']:
        t = ref['test_seeds']
        o.append(fmt_row(f'DeBERTa-v3 NLI, mean of {t["n_seeds"]} seeds (sd macro {t["sd_macro"]:.3f})', t))
    if ref:
        o.append(f'| *Cross-validated on train ({ref["cv_n"]} citations): DeBERTa-v3 NLI* | '
                 + ' | '.join(f'*{ref["cv"][k]:.3f}*' for k in COLS) + ' |')
    for k, v in (ref or {}).get('release', {}).items():
        o.append(fmt_row(f'Release {k}' + (' (published checkpoint)' if k == 's1' else ''), v))
    o.append('')

    o += ['## 2. Evidence retrieval on test', '',
          '| System | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | AllGold@20 |', '|---|---|---|---|---|---|---|']
    for name, m in RETRIEVAL_REPORTED.items():
        o.append(f'| {name} (reported) | ' + ' | '.join(f'{m[k]:.3f}' if k in m else '—' for k in
                                                         ['Recall@1', 'Recall@5', 'Recall@10', 'Recall@20', 'MRR', 'AllGold@20']) + ' |')
    if rr:
        for name, m in rr.items():
            o.append(f'| **Reranker {name} (new run)** | ' + ' | '.join(f'{m[k]:.3f}' if k in m else '—' for k in
                                                                       ['Recall@1', 'Recall@5', 'Recall@10', 'Recall@20', 'MRR', 'AllGold@20']) + ' |')
    else:
        o.append('| *Reranker depth 60 / 100 / frozen encoder* | *pending CARC run* | | | | | |')
    o.append('')

    o += ['## 3. Classifier backbone sweep (new runs)', '',
          f'Gate fixed in advance: CV macro-F1 >= {GATE_MACRO} and NOT ACCURATE F1 >= {GATE_NACC}. '
          'One seed is noisy by about ±0.015, so a pass is a lead, not a result.', '']
    if bb:
        o += ['**Cross-validated (train, 2,141 citations)**', '', table_header(with_n=False)]
        if ref:
            o.append(fmt_row('DeBERTa-v3 NLI (reference)', ref['cv']))
        for t, v in bb.items():
            if v['cv']:
                o.append(fmt_row(BACKBONE_NAMES.get(t, t), v['cv'], extra=' **passes gate**' if v['passes_gate'] else ''))
            else:
                o.append(f'| {BACKBONE_NAMES.get(t, t)} | *{v["cv_folds_done"]}/3 folds done* | | | | |')
        o += ['', '**Test (606 citations), mean over seeds**', '', table_header(with_n=False)]
        for t, v in bb.items():
            if v['test']:
                o.append(fmt_row(f'{BACKBONE_NAMES.get(t, t)} ({v["test"]["n_seeds"]} seeds, sd {v["test"]["sd_macro"]:.3f})', v['test']))
    else:
        o.append('*Pending: unzip `citeaudit_results.zip` into CiteAudit and rerun this script.*')
    o.append('')

    o += ['## 4. MultiVerS trained on different evidence (new runs)', '']
    if mv:
        o.append(table_header(with_n=False))
        for a, v in mv.items():
            o.append(fmt_row(f'MultiVerS, {a} evidence ({v["n_seeds"]} seeds)', v))
    else:
        o.append('*Pending: paper / ours / gold evidence arms from `citeaudit_run.sh multivers`.*')
    o.append('')

    o += ['## 5. Final repo reruns (citation-integrity, labels ACCURATE / NOT_ACCURATE / IRRELEVANT)', '',
          'Comparable only within this table, because the third label differs from CiteAudit\'s.', '']
    if fr:
        o += ['| Run | Runs | Micro-F1 | Macro-F1 | ACCURATE F1 | NOT ACCURATE F1 | IRRELEVANT F1 |', '|---|---|---|---|---|---|---|']
        for name, v in fr.items():
            o.append(f'| {name} | {v["n_runs"]} | ' + ' | '.join(
                f'{v[k]:.3f}' if v.get(k) is not None else '—' for k in ['micro', 'macro', 'ACCURATE', 'NOT_ACCURATE', 'IRRELEVANT']) + ' |')
    else:
        o.append('*Pending: unzip `final_repo_results.zip` into citation-integrity and rerun with `--final-repo`.*')
    o.append('')
    return '\n'.join(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--citeaudit', type=Path, required=True)
    ap.add_argument('--final-repo', type=Path)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ref, bb, mv = reference(a.citeaudit), backbones(a.citeaudit), multivers_arms(a.citeaudit)
    rr, fr = reranker(a.citeaudit), final_repo(a.final_repo)
    (a.out / 'RESULTS.md').write_text(report(ref, bb, mv, rr, fr) + '\n', encoding='utf8')
    json.dump({'reference_nli': ref, 'backbone_sweep': bb, 'multivers_arms': mv, 'reranker_v10': rr,
               'final_repo_reruns': fr, 'paper_published': PAPER, 'paper_reproduced': PAPER_REPRO,
               'retrieval_reported': RETRIEVAL_REPORTED}, open(a.out / 'summary.json', 'w'), indent=2)
    figs = figures(a.out, ref, bb, rr)
    status = {'reference': ref is not None, 'backbones': bb is not None, 'multivers arms': mv is not None,
              'reranker v10': rr is not None, 'final repo reruns': fr is not None}
    print('wrote', a.out / 'RESULTS.md', a.out / 'summary.json', *figs, sep='\n  ')
    print('found:', ', '.join(f'{k} {"yes" if v else "PENDING"}' for k, v in status.items()))


if __name__ == '__main__':
    main()
