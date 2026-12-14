# Browser demo: a reservoir language model that writes Shakespeare

The live demo on [fekoester.github.io/projects/reservoir-language-model](https://fekoester.github.io/projects/reservoir-language-model/)
runs this model in the browser, one character at a time.

- **Reservoir (never trained):** 1,024 leaky tanh units, 16 random connections each, spectral radius 0.95,
  leak rates log-spaced in [0.02, 1] (memory from 1 to about 50 characters). It is generated from a seed with
  mulberry32, which the browser reproduces bit for bit, so no reservoir weights are shipped.
- **Readout (trained):** the attention-enhanced readout of this repository, h = W(r) r with W(r) generated from the
  reservoir state, in a low-rank form W(r) = G(r) P (hidden size 96, 1.1M weights), then a linear classifier.
- **Data:** `data/shakespeare.txt` without the edition headers and rare symbols (`make_corpus.py`: 9.0M characters,
  67 symbols). The last 3 % (the end of the alphabetical play list and the poems) is held out.
- **Training:** the reservoir runs on the fly over 512 parallel streams; AdamW, one-cycle lr 2e-3, 2 epochs, CPU.

| readout on the same reservoir | trained weights | held-out loss |
|---|---|---|
| linear (softmax), 1 epoch | 69k | 2.29 nats (3.30 bpc) |
| attention-enhanced, hidden 96, 2 epochs | 1.1M | **1.60 nats (2.31 bpc)** |

The browser loads the readout as int8 with one scale per row (1.2 MB); the next-character distribution differs from
the float model by a KL divergence of about 3e-4 nats.

```bash
python browser_demo/make_corpus.py
python browser_demo/train_stream.py 1024 96 2 browser_demo/works.txt works   # ~1 h on 2 CPU threads
python browser_demo/train_stream.py 1024 0 1 browser_demo/works.txt works    # linear baseline
python browser_demo/export.py 1024 96 <out dir> works                         # weights.bin + meta.json
```

These numbers are on a different split and setup from the paper (Phys. Rev. Applied 26, 024051) and are not
comparable with it.
