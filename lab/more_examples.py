"""How much do extra example questions per topic help?
A) 6 TH+EN examples per topic (as shipped in the first test)
B) + half of the Thai/English paraphrases as extra examples (2-fold, tested on the other half)
C) + example questions in the 18 other languages (leave the tested language out)
Each with nearest-example matching and with a small trained classifier (logistic regression)."""
import json, sys, pathlib, collections
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from huggingface_hub import snapshot_download
DATA = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); MODELS = sys.argv[3:]
T = json.load(open(DATA/'topics.json')); topics = list(T)
def encoder(name):
    if name == 'e5small':
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')
        return lambda xs: m.encode(['query: '+x for x in xs], normalize_embeddings=True, batch_size=64)
    from model2vec import StaticModel
    m = StaticModel.from_pretrained({'blink64': 'minishlab/blink-multilingual-64M'}[name])
    return lambda xs: (lambda e: e/np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9))(m.encode(xs))
out = {}
for name in MODELS:
    enc = encoder(name)
    base = [(a, k) for k in topics for a in T[k]['anchors']]
    para = {k: T[k]['tests']['th'] + T[k]['tests']['en'] for k in topics}
    other = {(k, l): q for k in topics for l, qs in T[k]['tests'].items() if l not in ('th', 'en') for q in qs}
    cache = {}
    def E(xs):
        miss = [x for x in xs if x not in cache]
        if miss:
            for x, v in zip(miss, enc(miss)): cache[x] = v
        return np.stack([cache[x] for x in xs])
    def judge(train, tests):
        X = E([a for a, _ in train]); y = np.array([topics.index(k) for _, k in train])
        Q = E([q for q, _ in tests]); want = np.array([topics.index(k) for _, k in tests])
        S = Q @ X.T; nn = np.array([y[S[i].argmax()] for i in range(len(Q))])
        clf = LogisticRegression(C=10, max_iter=2000).fit(X, y); lr = clf.predict(Q)
        return float((nn == want).mean()*100), float((lr == want).mean()*100)
    res = {}
    # A: base only, th/en paraphrases + other langs
    thn = [(q, k) for k in topics for q in para[k]]
    res['A_thEN_paraphrase'] = judge(base, thn)
    res['A_other_langs'] = judge(base, [(q, k) for (k, l), q in other.items()])
    # B: 2-fold with half the paraphrases added
    f = [[], []]
    for k in topics:
        for i, q in enumerate(para[k]): f[i % 2].append((q, k))
    b = [judge(base + f[1-j], f[j]) for j in (0, 1)]
    res['B_thEN_paraphrase'] = tuple(np.mean(b, 0))
    res['B_other_langs'] = judge(base + thn, [(q, k) for (k, l), q in other.items()])
    # C: add examples in the other 18 languages, test each language on its own questions
    per = collections.defaultdict(list)
    langs = sorted({l for _, l in other})
    for L in langs:
        extra = [(q, k) for (k, l), q in other.items() if l != L]
        tests = [(q, k) for (k, l), q in other.items() if l == L]
        per[L] = judge(base + thn + extra, tests)
    res['C_per_lang'] = {L: {'nearest': round(v[0]), 'classifier': round(v[1])} for L, v in per.items()}
    res['C_other_langs_mean'] = tuple(np.mean(list(per.values()), 0))
    out[name] = res
    print(name, json.dumps({k: (v if isinstance(v, dict) else [round(x, 1) for x in v]) for k, v in res.items()}, ensure_ascii=False), flush=True)
(OUT/'more_examples.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
