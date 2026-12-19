"""Topic matchers shared by the speech test (and later the demo)."""
import numpy as np
from huggingface_hub import snapshot_download

def load(name, T, extra_anchors=None):
    topics = list(T); anchors = [(k, a) for k in topics for a in T[k]['anchors'] + (extra_anchors or {}).get(k, [])]
    A = [a for _, a in anchors]; col = np.array([topics.index(k) for k, _ in anchors])
    if name == 'shimmer':
        from model2vec.sparse import SparseStaticModel
        m = SparseStaticModel.from_pretrained(snapshot_download('minishlab/shimmer-multilingual'))
        D = m.encode_document(A); score = lambda qs: (m.encode_query(qs) @ D.T).toarray()
    else:
        if name == 'e5small':
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')
            enc = lambda xs: m.encode(['query: '+x for x in xs], normalize_embeddings=True, batch_size=64)
        else:
            from model2vec import StaticModel
            m = StaticModel.from_pretrained({'blink64': 'minishlab/blink-multilingual-64M', 'potion128': 'minishlab/potion-multilingual-128M'}[name])
            enc = lambda xs: (lambda e: e/np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9))(m.encode(xs))
        E = enc(A); score = lambda qs: enc(qs) @ E.T
    def predict(qs):
        S = np.asarray(score(qs)); out = np.full((S.shape[0], len(topics)), -1e9)
        for t in range(len(topics)): out[:, t] = S[:, col == t].max(1)
        return [topics[i] for i in out.argmax(1)]
    return predict
