#!/usr/bin/env python3
"""CPU-only follow-up to HANDOFF 6.1/6.3/6.5: do cheap, checkable features on top of the NLI
probabilities help where the NLI model is blind (numbers, attribution, citation structure)?

Features (all computed from the citing sentence and the 20 retrieved sentences, so a deployed
tool could compute them): NLI probs; marker counts; claim length; numeric-mismatch cues (share of
the claim's numbers that appear nowhere in the evidence; any number at all); attribution cue
(share of the top-5 evidence sentences that carry their own reference, e.g. "(12)", "[3]", "et al");
lexical overlap of claim with the top-5 evidence.

Protocol: out-of-fold NLI probs on train (v5 cv_nli_f*), grouped 3-fold CV by article over those
2141 citations for the stacker, then fit on all train and score test with the 3-seed averaged NLI
probs. Compared with NLI argmax under the same protocol; paired bootstrap over articles.
"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
L = ['ACCURATE', 'NOT_ACCURATE', 'NOT ENOUGH INFO']
NUM = re.compile(r'\d+(?:[.,]\d+)?')
REF = re.compile(r'\(\s*\d+(?:\s*[,–-]\s*\d+)*\s*\)|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]|et al')
TOK = re.compile(r'[a-z0-9]+')
rj = lambda p: [json.loads(l) for l in open(p, encoding='utf8')]


def feats(claim, sents):
    nums = set(NUM.findall(re.sub(r'<\|[a-z_]+\|>', ' ', claim)))
    ev = ' '.join(sents)
    ev_nums = set(NUM.findall(ev))
    miss = len(nums - ev_nums) / len(nums) if nums else 0.
    top = sents[:5]
    ref = np.mean([bool(REF.search(s)) for s in top]) if top else 0.
    ct = set(TOK.findall(claim.lower())); et = set(TOK.findall(' '.join(top).lower()))
    ov = len(ct & et) / max(len(ct), 1)
    return [claim.count('<|cit|>'), claim.count('<|multi_cit|>'), claim.count('<|other_cit|>'),
            np.log1p(len(claim)), len(nums) > 0, miss, ref, ov]


def load(target, split, probs, article):
    claims = rj(ROOT / f'data_train/target/{target}/claims_{split}.jsonl')
    corpus = {x['doc_id']: x['abstract'] for x in rj(ROOT / f'data_train/target/{target}/corpus.jsonl')}
    X, y, g, ids = [], [], [], []
    for c in claims:
        p = probs[c['id']]
        gold = next(iter(c['evidence'].values()))[0]['label'] if c.get('evidence') else 'NOT ENOUGH INFO'
        X.append([p[k] for k in L] + feats(c['claim'], corpus[c['cited_doc_ids'][0]]))
        y.append(L.index(gold)); g.append(article[c['id']]); ids.append(c['id'])
    return np.array(X, float), np.array(y), np.array(g), ids


def f1s(y, p):
    out = []
    for k in range(3):
        tp = ((y == k) & (p == k)).sum(); fp = ((y != k) & (p == k)).sum(); fn = ((y == k) & (p != k)).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if tp else 0.)
    return np.mean(out), (y == p).mean(), out


def boot(y, pa, pb, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); arts = np.unique(g); d = []
    idx = {a: np.where(g == a)[0] for a in arts}
    for _ in range(n):
        s = np.concatenate([idx[a] for a in rng.choice(arts, len(arts))])
        d.append(f1s(y[s], pa[s])[0] - f1s(y[s], pb[s])[0])
    return np.percentile(d, [2.5, 97.5])


def main():
    ctx = lambda s: {int(k): v['article'] for k, v in json.load(open(ROOT / f'data_train/context/{s}.json')).items()}
    oof = {r['id']: r['probs'] for k in range(3) for r in rj(ROOT / f'results/classification/v5/cv_nli_f{k}/oof.jsonl')}
    seeds = [{r['id']: r['probs'] for r in rj(ROOT / f'results/classification/v5/final_nli_s{s}/ours_20r_test.jsonl')} for s in range(3)]
    tp = {i: {k: np.mean([s[i][k] for s in seeds]) for k in L} for i in seeds[0]}
    Xtr, ytr, gtr, _ = load('ours_20r_train_cv', 'train', oof, ctx('train'))
    Xte, yte, gte, _ = load('ours_20r_test', 'test', tp, ctx('test'))
    arg = lambda X: X[:, :3].argmax(1)
    print(f'train {len(ytr)}, test {len(yte)}')
    models = {'LR (probs only)': (lambda: LogisticRegression(C=1, max_iter=2000, class_weight='balanced'), slice(0, 3)),
              'LR (+features)': (lambda: LogisticRegression(C=0.3, max_iter=4000, class_weight='balanced'), slice(0, None)),
              'GBM (+features)': (lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1., class_weight='balanced', random_state=0), slice(0, None))}
    m, a, f = f1s(ytr, arg(Xtr)); print(f'\nCV(train)  NLI argmax            macro {m:.3f} acc {a:.3f} F1 {np.round(f,3)}')
    m, a, f = f1s(yte, arg(Xte)); print(f'TEST       NLI argmax            macro {m:.3f} acc {a:.3f} F1 {np.round(f,3)}')
    res = {}
    for name, (mk, cols) in models.items():
        oofp = np.zeros(len(ytr), int)
        for tr, va in GroupKFold(3).split(Xtr, ytr, gtr):
            if cols.start == 0 and cols.stop is None:
                mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-6
            else:
                mu, sd = 0, 1
            mdl = mk().fit(((Xtr[tr] - mu) / sd)[:, cols], ytr[tr]); oofp[va] = mdl.predict(((Xtr[va] - mu) / sd)[:, cols])
        m, a, f = f1s(ytr, oofp); ci = boot(ytr, oofp, arg(Xtr), gtr)
        print(f'CV(train)  {name:20s} macro {m:.3f} acc {a:.3f} F1 {np.round(f,3)}  d macro vs argmax CI [{ci[0]:+.3f},{ci[1]:+.3f}]')
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        mdl = mk().fit(((Xtr - mu) / sd)[:, cols], ytr); pt = mdl.predict(((Xte - mu) / sd)[:, cols])
        m, a, f = f1s(yte, pt); ci = boot(yte, pt, arg(Xte), gte)
        print(f'TEST       {name:20s} macro {m:.3f} acc {a:.3f} F1 {np.round(f,3)}  d macro vs argmax CI [{ci[0]:+.3f},{ci[1]:+.3f}]')
        res[name] = {'cv': m}
if __name__ == '__main__':
    main()
