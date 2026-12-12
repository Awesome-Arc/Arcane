"""route_stats.py ROUTES.i32 [ROUTES.i32 ...]: what a speculative check of k tokens touches (tests/route_stats output,
int32 [tokens][visits][8]): distinct experts against k separate steps, tokens per expert, and how concentrated
the picks are per visit (share of picks taken by the most-used 10% / 25% of the 128 experts)."""
import sys
import numpy as np

NU, NE = 8, 128
runs = []
for p in sys.argv[1:]:
    a = np.fromfile(p, dtype=np.int32)
    nv = 48
    runs.append(a.reshape(-1, nv, NU))
print(f"{sum(len(r) for r in runs)} tokens from {len(runs)} traces")
for k in (2, 4, 8):
    distinct, hist = [], np.zeros(k + 1)
    for r in runs:
        for w in range(0, len(r) - k + 1, k):
            win = r[w:w + k]  # [k][visits][8]
            for v in range(win.shape[1]):
                c = np.bincount(win[:, v].ravel(), minlength=NE)
                c = c[c > 0]
                distinct.append(len(c))
                hist += np.bincount(c, minlength=k + 1)[:k + 1]
    d = np.mean(distinct)
    tiles = hist[1:] / hist[1:].sum()
    pairs = hist[1:] * np.arange(1, k + 1)
    print(f"k={k}: {d:5.1f} distinct experts a visit ({100 * d / (k * NU):.0f}% of {k * NU} pairs); experts by tokens served "
          + " ".join(f"{i}:{100 * t:.0f}%" for i, t in enumerate(tiles, 1))
          + f" | pairs on experts with >= 2 tokens: {100 * pairs[1:].sum() / pairs.sum():.0f}%")
all_ = np.concatenate(runs)
top10, top25 = [], []
for v in range(all_.shape[1]):
    c = np.sort(np.bincount(all_[:, v].ravel(), minlength=NE))[::-1]
    top10.append(c[:13].sum() / c.sum())
    top25.append(c[:32].sum() / c.sum())
print(f"picks taken by the most-used 13 / 32 experts of a visit: {100 * np.mean(top10):.0f}% / {100 * np.mean(top25):.0f}%"
      f" (uniform: 10% / 25%); range over visits {100 * min(top25):.0f}-{100 * max(top25):.0f}% for 32")
