# Pre-specification of v11 extension analyses (F1, T2, R3)

Written 2026-12-12 before any of the three analyses was run. Its SHA-256 is recorded in
`collaboration/DECISIONS.csv` (row V11-PREREG) before execution. All results are reported
whatever their direction. Data, base-model configuration (HGB: 200 iterations, learning rate
0.06, 15 leaves, L2 = 1, seed 20261009), preprocessing (training-only median imputation and
standardization) and the two-component residual model (training-only block REML, v10 code)
are unchanged. Study-equal aggregation follows the locked v8 order (study x repetition, then
repetition, then study). Uncertainty: 2,000 whole-study cluster bootstrap resamples.
v4-v10 files are read only; outputs go to `v11_working/results/`.

## F1 Label-free forecast of represented-study accuracy

Question: can training-only variance components and the positions (not labels) of
same-study records forecast the matched accuracy reached when a study is represented?

- Rows: matched excluded-mates rows of v7, all 20 repetitions, HGB and RF.
- Forecasts per row: F_A = tau0^2 + tau1^2 + sigma^2; F_B = saved scalar theory risk (v7);
  F_HGP = posterior predictive variance of the two-component model given the mates'
  positions. No target or mate label enters a forecast.
- Observed: A, B, HGP, C of the same learner, C_MERF and C_GPBoost (saved v5 predictions).
  C* = the smaller of observed study-equal C_MERF and C_GPBoost (GPBoost on its common rows).
- F1-1 (calibration): |F_HGP / HGP - 1| <= 0.20 in each of the four corpora (HGB).
- F1-2 (represented-study forecast): max over corpora of |F_HGP / C* - 1| is smaller than the
  same quantity for the scalar forecast F_B, and is <= 0.25.
- F1-3 (strata): Spearman correlation between F_HGP and observed HGP over corpus x m-bin
  cells (HGB) >= 0.8.
- F1-4 (learner replication): F1-1 holds for RF.

## T2 Chronological (future-study) validation

Question: do the conclusions hold for studies published after the training studies?

- Dated studies only. Primary cutoff year Y: the year for which the share of dated studies
  published after Y is closest to 30%. Sensitivity cutoffs: closest to 20% and to 40%.
  Training = year <= Y; future = year > Y. BCCD, SCM and RACclean are confirmatory; AACclean
  (8 future studies at most) is exploratory.
- Internal estimates on the training period only, averaged over five repetitions: random
  5-fold CV MSE and study-disjoint 5-fold CV MSE (v5 balanced study assignment).
- Future base MSE: HGB trained on the whole training period, evaluated on future studies.
- T2-1: on each confirmatory corpus, |log(CV / future MSE)| is smaller for study-disjoint CV
  than for random CV (record-weighted and study-equal both reported; record-weighted primary).
- Calibration on future studies with >= 6 records, k in {1, 3, 5}, 20 random draws, nested
  draws, evaluation rows exclude mixtures identical to a calibration record. Methods: base,
  scalar BLUP (B), two-component correction (HGP) with REML on training-period study-disjoint
  out-of-fold residuals, HGB retrained with the k records of every future study added, and
  GPBoost (boosting + study random intercept, modal configuration selected by v5 nested CV for
  that corpus) retrained with the same records.
- T2-2: HGP < base at k = 3 with a bootstrap interval excluding zero, each confirmatory corpus.
- T2-3: HGP - B at k = 3 reported with interval.
- T2-4: HGP - HGB_retrain and HGP - GPBoost_retrain at k in {1, 3, 5}, reported without a
  success threshold.

## R3 Retraining at equal target information

Question: given the same k target-study records, does correcting a frozen study-disjoint
model match retraining with those records?

- All four corpora, 20 repetitions x 5 v5 study-disjoint folds. Frozen base = saved v5 HGB
  study-fold predictions; HGP parameters = v10 training-only REML; B parameters = v6.
- Test studies with >= 6 records; k in {1, 3, 5}; 10 nested random draws per study; all
  eligible test studies of a fold are calibrated simultaneously in one retraining.
- Methods: base, B, HGP, HGB retrained on training + calibration records (no study
  identifier), GPBoost retrained on the same records with a study random intercept (modal v5
  configuration). MERF is not retrained because its package is unavailable in this
  environment; saved random-split MERF results remain in the matched comparison.
- R3-1: HGP - HGB_retrain at each k, study-equal, with interval.
- R3-2: HGP - GPBoost_retrain at each k, study-equal, with interval. No success threshold;
  the result is reported whatever its sign.
