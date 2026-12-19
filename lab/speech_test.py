"""Transcribe the spoken test questions with Whisper (faster-whisper), then
send the text to the topic matcher. Reports word/character error and, more
important, how often the app still picks the right topic."""
import json, sys, time, pathlib, collections
import numpy as np
from faster_whisper import WhisperModel
import soundfile as sf
AUD = pathlib.Path(sys.argv[1]); DATA = pathlib.Path(sys.argv[2]); OUT = pathlib.Path(sys.argv[3]); SIZE = sys.argv[4]; MATCH = sys.argv[5]
OUT.mkdir(parents=True, exist_ok=True)
idx = json.load(open(AUD/'index.json')); T = json.load(open(DATA/'topics.json')); topics = list(T)
WL = {'fil': 'tl'}
asr = WhisperModel(SIZE, device='cpu', compute_type='int8', cpu_threads=4)
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import matcher
MATCHERS = {n: matcher.load(n, T) for n in MATCH.split(',')}
def cer(a, b):
    a, b = a.replace(' ', ''), b.replace(' ', ''); d = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(ca != cb))
    return d[len(b)]/max(1, len(a))
res = {}
for cond in ('clean', 'noisy'):
    rows = []; t0 = time.time()
    for it in idx:
        segs, _ = asr.transcribe(sf.read(AUD/f"{it['i']:04d}_{cond}.wav", dtype="float32")[0], language=WL.get(it['lang'], it['lang']), beam_size=1, vad_filter=False)
        txt = ''.join(s.text for s in segs).strip()
        rows.append({**it, 'heard': txt, 'cer': round(cer(it['q'].lower(), txt.lower()), 3)})
    res[cond] = {'sec': round(time.time()-t0), 'rows': rows, 'by_matcher': {}}
    for name, match in MATCHERS.items():
        preds = match([r['heard'] or '-' for r in rows]); typed = match([r['q'] for r in rows])
        per = collections.defaultdict(lambda: {'n': 0, 'topic_ok': 0, 'typed_ok': 0, 'cer': []})
        for r, pr, tp in zip(rows, preds, typed):
            r['got_'+name] = pr; g = per[r['lang']]; g['n'] += 1; g['topic_ok'] += pr == r['topic']; g['typed_ok'] += tp == r['topic']; g['cer'].append(r['cer'])
        pl = {l: {'n': g['n'], 'topic_pct': round(100*g['topic_ok']/g['n']), 'typed_pct': round(100*g['typed_ok']/g['n']),
                  'cer_pct': round(100*float(np.mean(g['cer'])))} for l, g in per.items()}
        tot = round(100*np.mean([pr == r['topic'] for pr, r in zip(preds, rows)]), 1)
        res[cond]['by_matcher'][name] = {'topic_pct': tot, 'per_lang': pl}
        print(SIZE, cond, name, tot, ' '.join(f"{l}:{v['topic_pct']}/{v['cer_pct']}" for l, v in pl.items()), flush=True)
(OUT/f'speech_{SIZE}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
