"""Export the blink-multilingual pieces the demo page runs in the browser:
int8 token vectors (PCA to 128 dims), per-row scales, tokenizer, and a small
topic classifier trained on every example question we have."""
import json, sys, pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from model2vec import StaticModel
DATA = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); K = int(sys.argv[3])
T = json.load(open(DATA/'topics.json')); O = json.load(open(DATA/'oos.json')); topics = list(T)
m = StaticModel.from_pretrained('minishlab/blink-multilingual-64M'); tok = m.tokenizer
E = np.asarray(m.embedding, dtype=np.float32); V = tok.get_vocab_size()
idx = np.arange(V) if m.token_mapping is None else np.asarray(m.token_mapping)[:V]
R = E[idx] * (1 if m.weights is None else np.asarray(m.weights, dtype=np.float32)[:V, None])
print('vocab', V, 'emb', E.shape, 'weights', m.weights is not None, 'mapping', m.token_mapping is not None, 'max_length', m.max_length, flush=True)
unk = tok.token_to_id('<unk>')
def ids(s, special):
    return [i for i in tok.encode(s, add_special_tokens=special).ids if i != unk]
sample = [a for k in topics for a in T[k]['anchors']][:60] + [q for k in topics for qs in T[k]['tests'].values() for q in qs][::9]
ref = m.encode(sample); ref /= np.linalg.norm(ref, axis=1, keepdims=True)
for special in (False, True):
    mine = np.stack([R[ids(s, special)].mean(0) for s in sample]); mine /= np.linalg.norm(mine, axis=1, keepdims=True)
    print('parity special=%s min cos %.5f' % (special, (mine*ref).sum(1).min()), flush=True)
# PCA + int8
mu = R.mean(0); C = np.cov(R[np.random.default_rng(0).choice(V, 60000, replace=False)].T); w, U = np.linalg.eigh(C); U = U[:, ::-1][:, :K]
P = ((R - mu) @ U).astype(np.float32); sc = (np.abs(P).max(1)/127).clip(1e-12).astype(np.float32)
Q = np.round(P/sc[:, None]).clip(-127, 127).astype(np.int8)
half = V//2
Q[:half].tofile(OUT/'emb_a.i8'); Q[half:].tofile(OUT/'emb_b.i8'); sc.tofile(OUT/'scale.f32')
tok.save(str(OUT/'tokenizer.json'))
Dq = Q.astype(np.float32)*sc[:, None]
def enc(xs):
    out = []
    for s in xs:
        ii = ids(s, False); v = Dq[ii].mean(0) if ii else np.zeros(K, np.float32); out.append(v/(np.linalg.norm(v)+1e-9))
    return np.stack(out)
X, y = [], []
for k in topics:
    for a in T[k]['anchors'] + [q for qs in T[k]['tests'].values() for q in qs]: X.append(a); y.append(topics.index(k))
Xe = enc(X); clf = LogisticRegression(C=10, max_iter=3000).fit(Xe, y)
pin = clf.predict_proba(Xe).max(1); pout = clf.predict_proba(enc([q for qs in O.values() for q in qs])).max(1)
print('train acc', (clf.predict(Xe) == np.array(y)).mean(), 'p(in) q10', np.quantile(pin, .1), 'p(oos) max', pout.max(), 'median', np.median(pout), flush=True)
json.dump({'topics': topics, 'kinds': {k: T[k]['kind'] for k in topics}, 'dim': K, 'vocab': V, 'half': int(half),
           'W': np.round(clf.coef_, 5).tolist(), 'b': np.round(clf.intercept_, 5).tolist(),
           'oos_probs': np.round(pout, 3).tolist(),
           'check': [{'text': s, 'ids': ids(s, False)[:40], 'vec': np.round(v, 5).tolist()} for s, v in zip(sample[:3], enc(sample[:3]))]},
          open(OUT/'model.json', 'w'), ensure_ascii=False)
print('files', {f.name: round(f.stat().st_size/1e6, 2) for f in OUT.iterdir()})
