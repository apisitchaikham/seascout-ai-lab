"""Make spoken versions of the test questions with neural TTS voices, plus a
noisy copy (wind/engine-like noise at about 10 dB SNR). Testing only: real
voices at sea will be harder than synthetic ones."""
import asyncio, json, sys, pathlib, subprocess
import numpy as np, soundfile as sf
import edge_tts
DATA = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
V = {'th':'th-TH-PremwadeeNeural','en':'en-US-GuyNeural','ja':'ja-JP-NanamiNeural','zh':'zh-CN-YunxiNeural','vi':'vi-VN-NamMinhNeural',
     'id':'id-ID-ArdiNeural','ko':'ko-KR-SunHiNeural','es':'es-ES-AlvaroNeural','my':'my-MM-ThihaNeural','km':'km-KH-PisethNeural',
     'ms':'ms-MY-YasminNeural','fil':'fil-PH-AngeloNeural','pt':'pt-BR-FranciscaNeural','de':'de-DE-ConradNeural','fr':'fr-FR-DeniseNeural',
     'it':'it-IT-DiegoNeural','nl':'nl-NL-ColetteNeural','pl':'pl-PL-MarekNeural','tr':'tr-TR-EmelNeural'}
T = json.load(open(DATA/'topics.json'))
items = [(k, l, q) for k in T for l, qs in T[k]['tests'].items() for q in qs]
rng = np.random.default_rng(7)
def noise(n, sr):
    w = np.cumsum(rng.standard_normal(n)); w -= np.convolve(w, np.ones(sr//10)/(sr//10), 'same')  # brown-ish wind
    t = np.arange(n)/sr; hum = sum(np.sin(2*np.pi*f*t+rng.uniform(0, 6)) for f in (48, 96, 144))  # engine hum
    z = w/np.std(w) + 0.5*hum/np.std(hum); return z/np.std(z)
async def one(i, k, l, q, sem):
    async with sem:
        mp3 = OUT/f'{i:04d}.mp3'
        for _ in range(3):
            try: await edge_tts.Communicate(q, V[l]).save(str(mp3)); break
            except Exception as e: print('retry', i, e); await asyncio.sleep(2)
        wav = OUT/f'{i:04d}_clean.wav'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(mp3), '-ac', '1', '-ar', '16000', str(wav)], check=True)
        x, sr = sf.read(wav); x = x/ (np.std(x)+1e-9) * 0.1
        nz = noise(len(x), sr) * 0.1 / (10**(10/20))
        sf.write(OUT/f'{i:04d}_noisy.wav', (x+nz).clip(-1, 1), sr); mp3.unlink()
async def main():
    sem = asyncio.Semaphore(8)
    await asyncio.gather(*[one(i, k, l, q, sem) for i, (k, l, q) in enumerate(items)])
    json.dump([{'i': i, 'topic': k, 'lang': l, 'q': q} for i, (k, l, q) in enumerate(items)], open(OUT/'index.json', 'w'), ensure_ascii=False)
asyncio.run(main())
print('clips', len(items))
