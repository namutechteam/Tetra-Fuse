# Ensemble-subset sweep file (`all1023.csv`) — what it is, how the reproduction package uses it, how to regenerate it

`recompute_data/all1023.csv` has one row per non-empty uniform-mean subset of the
10 base models (2¹⁰−1 = 1,023 rows). Each subset is scored on both validation and
the held-out TDC test split, in the matched-seed (**within**) and seed-averaged
(**cross**) tracks:

| column | meaning |
|---|---|
| `combo_key` | comma-joined member list (the subset) |
| `k` | subset size (number of members) |
| `val_within`, `val_cross` | mean norm_score on **validation**, within / cross track |
| `test_within`, `test_cross` | mean norm_score on **held-out test**, within / cross track |
| `val_comb`, `test_comb` | `within + cross` on validation / test |

It backs the budget analysis: `val_comb` is the selection criterion for the
deployable frontier and `test_within` the score that frontier attains, so together
they produce Table S10 and Figure 6. `val_within` and `val_cross` separately give
the two track columns of the ensemble-size sweep in Table S2.

---

## A. Regenerate `all1023.csv` from the released predictions

`all1023.csv` is shipped as a result file, but is fully closed over the 10
`predictions/*.parquet` — regenerate it deterministically with:

```bash
cd paper_release
python code/make_all1023.py        # -> data/recompute_data/all1023.csv (1023 rows, ~40 min single-core)
```

`make_all1023.py` uses the same scoring conventions as `code/repro/engine.py`
(`metric` / `norm_pct` / `merge_uniform`), so it reproduces the shipped
`all1023.csv` — the `predictions -> script -> csv` closure, no GPU, no network, no
randomness (running it twice gives identical output).

---

## B. How the reproduction package uses it (deterministic, no GPU)

`all1023.csv` is loaded once by `repro.engine.sweep()`, which adds a canonical member
key and each subset's encoder-forward-pass count. Two analyses consume it:

- **ensemble-size sweep** (`repro.tables_si.s2`, Table S2) — the top-20 mean validation
  norm_score per k on each track, and the marginal gain per added member;
- **deployable frontier** (`repro.tables_si.s10`, Table S10 and Figure 6) — within each
  inference budget, `val_comb` picks the subset and `test_within` is the score it
  attains, against the `test_within` maximum as the test-label upper bound.

Everything else in the paper is computed from `predictions/` directly rather than from
this file.

Stand-alone (only `all1023.csv`, no figure rendering):

```bash
cd paper_release
python - <<'PY'
import pandas as pd
from scipy.stats import spearmanr, kendalltau
D = "data/recompute_data"
a = pd.read_csv(f"{D}/all1023.csv")

# --- ensemble-size sweep: top-20 mean validation norm_score per k ---
def top20(col): return {k: round(a[a.k==k].nlargest(min(20,(a.k==k).sum()), col)[col].mean(),4)
                        for k in range(1,11)}
tw, tc = top20("val_within"), top20("val_cross")
print("k-sweep (top-20 mean validation norm_score):")
for k in range(1,11):
    # combined marginal = within marginal + cross marginal (matches Table S2)
    dm = round((tw[k]-tw[k-1]) + (tc[k]-tc[k-1]),4) if k>1 else None
    print(f"  k={k:2d}  within={tw[k]:.4f}  cross={tc[k]:.4f}  comb_marg={dm}")
# the combined marginal gain turns negative after k=6; the paper stops at k=5,
# where the gain (0.0108) is the last one above the 0.01 threshold.

# --- validation -> test rank reliability ---
for name, vc, tc_ in [("within","val_within","test_within"),
                      ("cross","val_cross","test_cross"),
                      ("combined","val_comb","test_comb")]:
    rho = spearmanr(a[vc], a[tc_])[0]; tau = kendalltau(a[vc], a[tc_])[0]
    print(f"{name:9s} rho={rho:.4f} tau={tau:.4f}  (n={len(a)})")
PY
```
