# goodnight report

```
goodnight: experiments/sandbox/live_learning/confirm/train_relation_encoder.py

WARN
  2 trainable parameters never got a gradient: the layer runs every step, but nothing uses its output
    0.model.pooler.dense.bias
    0.model.pooler.dense.weight
    they stay at their initial values; fine unless you use that output later, as with a pooler your own pooling skips

UNSEEN
  Not checked: data tail (no DataLoader fed the training steps)
  short epoch: needs a DataLoader to cut epochs short
  overfit one batch: needs a DataLoader, or goodnight.batch(x, y) in your loop
  The run's length is unknown: pass --steps N for an ETA and the checkpoint risk

goodnight protected your files: 4 writes redirected

Checked 50 optimizer steps in 1m29s (startup 9s); probes: baseline, LR margin 0.25x, LR margin 1x, LR margin 2x; Python: /home/kael/relic/.venv/bin/python.
Safe to sleep.
```
