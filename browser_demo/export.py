"""python browser_demo/export.py 1024 96 <site>/public/demos/reservoir-lm works
Export the attention-enhanced readout as int8 (per-row scales) + a JSON manifest for the browser."""
import sys, json, numpy as np, torch
N, H, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
tag = sys.argv[4]; sd = torch.load(f'browser_demo/ro_ae_{N}_{H}_{tag}.pt')
meta = json.load(open(f'browser_demo/res_{N}_{H}_{tag}.json'))
blob = bytearray(); tensors = {}
def add(name, arr, quant):
    global blob
    arr = np.ascontiguousarray(arr, np.float32)
    while len(blob) % 4: blob += b'\0'
    if quant:  # per output row
        s = np.abs(arr).max(1, keepdims=True) / 127 + 1e-12
        q = np.clip(np.round(arr / s), -127, 127).astype(np.int8)
        off = len(blob); blob += q.tobytes(); while_pad = (-len(blob)) % 4; blob += b'\0' * while_pad
        soff = len(blob); blob += s.astype(np.float32).ravel().tobytes()
        tensors[name] = dict(shape=list(arr.shape), q=off, scale=soff)
    else:
        off = len(blob); blob += arr.ravel().tobytes()
        tensors[name] = dict(shape=list(arr.shape), f=off)
for k in ('g1', 'g2', 'p', 'c'):
    add(k + '.w', sd[k + '.weight'].numpy(), True)
    if k + '.bias' in sd:
        add(k + '.b', sd[k + '.bias'].numpy(), False)
open(f'{out}/weights.bin', 'wb').write(bytes(blob))
import os
lin = f'browser_demo/res_{N}_0_{tag}.json'
meta.update(H=H, tensors=tensors, bytes=len(blob), val_bpc=meta['val_nats'] / np.log(2))
if os.path.exists(lin):
    meta['linear_bpc'] = json.load(open(lin))['val_nats'] / np.log(2)
meta.pop('corpus', None)
json.dump(meta, open(f'{out}/meta.json', 'w'))
print('wrote', len(blob), 'bytes')
