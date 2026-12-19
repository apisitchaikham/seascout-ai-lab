"""Topic matching test for the Sea Scout in-app helper (typed questions).
Each model maps a question to one of the topics in data/topics.json, using the
Thai + English example questions (anchors) as the only knowledge.
Writes results/text_<model>.json with per-language accuracy, out-of-scope
rejection, speed and size."""
import json, os, sys, time, statistics, collections, pathlib
import numpy as np

DATA = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
WHICH = sys.argv[3:]
T = json.load(open(DATA/'topics.json')); O = json.load(open(DATA/'oos.json'))
topics = list(T)
anchors = [(k, a) for k in topics for a in T[k]['anchors']]
tests = [(k, lang, q) for k in topics for lang, qs in T[k]['tests'].items() for q in qs]
oos = [(lang, q) for lang, qs in O.items() for q in qs]

def dir_mb(p):
    p = pathlib.Path(p); return round(sum(f.stat().st_size for f in p.rglob('*') if f.is_file())/1e6, 1)

def evaluate(name, score_fn, size_mb, note=''):
    """score_fn(list[str]) -> array [n, len(anchors)] of scores."""
    t0 = time.time(); S = np.asarray(score_fn([q for _, _, q in tests])); batch_s = time.time()-t0
    So = np.asarray(score_fn([q for _, q in oos]))
    def topic_scores(S):
        out = np.full((S.shape[0], len(topics)), -1e9)
        for j, (k, _) in enumerate(anchors):
            i = topics.index(k); out[:, i] = np.maximum(out[:, i], S[:, j])
        return out
    TS, TO = topic_scores(S), topic_scores(So)
    pred = TS.argmax(1); best = TS.max(1); best_o = TO.max(1)
    ok = np.array([topics[p] == k for p, (k, _, _) in zip(pred, tests)])
    per = collections.defaultdict(lambda: [0, 0])
    for o, (_, lang, _) in zip(ok, tests): per[lang][0] += int(o); per[lang][1] += 1
    # threshold sweep: answered-and-correct vs out-of-scope rejected
    sweep = []
    for th in np.quantile(np.concatenate([best, best_o]), np.linspace(0, 1, 41)):
        sweep.append({'thr': float(th), 'correct_answered': int((ok & (best >= th)).sum()),
                      'wrong_answered': int((~ok & (best >= th)).sum()), 'oos_rejected': int((best_o < th).sum())})
    # single-question latency
    lat = []
    for _, _, q in tests[:: max(1, len(tests)//60)]:
        t = time.perf_counter(); score_fn([q]); lat.append((time.perf_counter()-t)*1000)
    mistakes = [{'lang': l, 'q': q, 'want': k, 'got': topics[p]} for (k, l, q), p, o in zip(tests, pred, ok) if not o]
    res = {'model': name, 'note': note, 'size_mb': size_mb, 'n': len(tests),
           'accuracy': round(float(ok.mean())*100, 1),
           'per_lang': {l: {'ok': a, 'n': b, 'pct': round(100*a/b)} for l, (a, b) in per.items()},
           'oos_n': len(oos), 'sweep': sweep, 'latency_ms_median': round(statistics.median(lat), 2),
           'mistakes': mistakes}
    (OUT/f'text_{name}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"{name}: {res['accuracy']}%  size {size_mb} MB  {res['latency_ms_median']} ms/q  " +
          ' '.join(f"{l}:{v['pct']}" for l, v in res['per_lang'].items()), flush=True)

from huggingface_hub import snapshot_download
A = [a for _, a in anchors]

if 'shimmer' in WHICH:
    from model2vec.sparse import SparseStaticModel
    p = snapshot_download('minishlab/shimmer-multilingual')
    m = SparseStaticModel.from_pretrained(p)
    D = m.encode_document(A)
    evaluate('shimmer', lambda qs: (m.encode_query(qs) @ D.T).toarray(), dir_mb(p), 'sparse, anchors as separate docs')
    # one document per topic (all anchors joined)
    Dj = m.encode_document([' . '.join(T[k]['anchors']) for k in topics])
    global_anchors = anchors
    def joined(qs):
        s = (m.encode_query(qs) @ Dj.T).toarray()
        return np.repeat(s, 6, axis=1)  # every anchor of a topic shares the topic score
    evaluate('shimmer_joined', joined, dir_mb(p), 'sparse, one doc per topic')

def dense(name, repo, prefix='', st=False):
    p = snapshot_download(repo, allow_patterns=None if st else ['*.json', '*.safetensors', '*.txt', '*.model'])
    if st:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(p, device='cpu'); enc = lambda xs: m.encode([prefix+x for x in xs], normalize_embeddings=True, batch_size=64)
    else:
        from model2vec import StaticModel
        m = StaticModel.from_pretrained(p); enc = lambda xs: (lambda e: e/np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9))(m.encode(xs))
    E = enc(A)
    evaluate(name, lambda qs: enc(qs) @ E.T, dir_mb(p))
    return enc, E

if 'blink' in WHICH: dense('blink64', 'minishlab/blink-multilingual-64M')
if 'potion' in WHICH: dense('potion128', 'minishlab/potion-multilingual-128M')
if 'e5small' in WHICH: dense('e5small', 'intfloat/multilingual-e5-small', 'query: ', st=True)

if 'blinkvar' in WHICH:
    from model2vec import StaticModel
    from model2vec.sparse import SparseStaticModel
    p = snapshot_download('minishlab/blink-multilingual-64M', allow_patterns=['*.json', '*.safetensors', '*.txt'])
    m = StaticModel.from_pretrained(p); E0 = np.asarray(m.embedding, dtype=np.float32).copy(); V, d = E0.shape
    print('blink embedding', E0.shape, 'normalize', getattr(m, 'normalize', None), flush=True)
    C = np.cov(E0[np.random.default_rng(0).choice(V, min(V, 60000), replace=False)].T); w, U = np.linalg.eigh(C); U = U[:, ::-1]
    def run(name, E, mb):
        m.embedding = E
        enc = lambda xs: (lambda e: e/np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9))(m.encode(xs))
        EA = enc(A); evaluate(name, lambda qs: enc(qs) @ EA.T, mb)
        return enc, EA
    def q8(E):
        s = np.abs(E).max(1, keepdims=True)/127; return (np.round(E/s.clip(1e-12)).clip(-127, 127)*s).astype(np.float32)
    run('blink_int8_256d', q8(E0), round(V*d/1e6, 1))
    for k in (128, 64):
        P = (E0 - E0.mean(0)) @ U[:, :k]
        run(f'blink_int8_{k}d', q8(P.astype(np.float32)), round(V*k/1e6, 1))
    # hybrid: blink (int8 256d) + shimmer, scores z-normalised per question
    encb, EB = run('blink_int8_256d_again', q8(E0), round(V*d/1e6, 1))
    sm = SparseStaticModel.from_pretrained(snapshot_download('minishlab/shimmer-multilingual')); SD = sm.encode_document(A)
    def hyb(qs):
        a = encb(qs) @ EB.T; b = (sm.encode_query(qs) @ SD.T).toarray()
        z = lambda x: (x - x.mean(1, keepdims=True))/x.std(1, keepdims=True).clip(1e-9)
        return z(a) + 0.5*z(b)
    evaluate('hybrid_blink_shimmer', hyb, round(V*d/1e6 + 33.8, 1))
