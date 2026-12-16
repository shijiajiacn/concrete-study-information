# Addendum to PREREG_v11_EXT.md: MERF retraining

Written 2026-12-12 after the F1, T2 and R3 results were known and after the author approved
installing MERF 1.0 (the version recorded in v5), before any MERF retraining was run. Its
SHA-256 is recorded in `collaboration/DECISIONS.csv` (V11-PREREG-ADD) before execution.

MERF (random forest with 300 trees + study random intercept) is about 50-100 times slower
per fit than GPBoost, so the MERF arm uses a pre-declared subset:

- R3-MERF: k = 3 only; repetitions 0-4; all five study-disjoint folds; draws 0-4 of the R3
  draw sequence (identical seeds, so the calibration records are the first five R3 draws).
  Base, B, HGP, HGB retrained and GPBoost retrained are recomputed on exactly this subset
  so that every comparison is paired.
- T2-MERF: primary cutoff only, k = 3, all 20 draws, same calibration records as T2.
- MERF configuration: the (min_samples_leaf, max_iterations) pair most often selected by v5
  nested CV for that corpus; random_state 20261009.
- Reported quantities: MERF retrained MSE; HGP - MERF_retrain and GPBoost_retrain -
  MERF_retrain with 2,000 whole-study bootstrap intervals; share of the GPBoost-retrain gain.
  No success threshold; results are reported whatever their sign.
- Reproduction check: one saved v5 MERF random-split cell (RACclean, repetition 0, fold 0)
  was refitted with the installed package; maximum absolute prediction difference 0.31 MPa,
  attributed to differing scikit-learn versions.
