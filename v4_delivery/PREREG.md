# Prospective execution protocol for task brief v3

Date: 2026-10-20. This is a local, timestamped analysis plan, not public preregistration. Earlier BCCD and AAC results were already exposed. No v4 P1–P3 predictions existed when this file was frozen. The source manuscript remains `manuscript_validated_v3_20261020`.

## Decisions made before outcome evaluation

We adopt the proposed study-concentration penalty as a testable method, not an established performance improvement. All original identities retain their response-independent-weight assumptions. Hyperparameters selected using responses make the final procedure response adaptive; the fixed-weight identity is therefore motivation, not an exact risk formula for the full selected algorithm.

The QP minimizes `(d'w)^2 + lambda1*w'w + lambda2*w'Gw` on the nonnegative simplex of the nearest 50 training records. Lambda values multiply the square of the median of these 50 distances, with a floor of 1e-12. Positive lambda1 guarantees uniqueness. At lambda2=0 this is a distance/record-concentration QP, not uniform kNN. As lambda2 tends to infinity study totals become equal only among studies represented in the candidate set. Uniform 10-NN is an explicit comparator, not generally a finite-grid QP solution. Include a separately tuned lambda2=0 QP as a mechanism control. Group CV minimizes empirical MSE and provides no theorem that true risk or its upper bound must decrease.

The fixed-coefficient bound dominates uniform kNN only if both weights belong to the same candidate simplex and the same, valid coefficients are used. A separate comparison on that simplex checks this numerical property; it is not a guarantee about selected coefficients or unknown Lipschitz constants.

## Data and provenance gate

BCCD: the supplied D28.csv, dataset BCCD, existing cols24, expected 3351 records/241 source labels. AAC: the same 700 positive reported 28-day cube responses with known Ref. as v3, 52 labels. Thirteen formulation mass features are zero-filled as specified in the task, three curing descriptors are training-fold-median imputed. No row is selected using model performance. The zero rule is a harmonization assumption; missing total water or aggregate mass is not in general scientifically equivalent to zero. Preserve old-rule results as a sensitivity comparison, never silently replace history.

Search external sources before fitting them: at least 300 records, 20 genuine bibliographic source groups, strength and binder/water/aggregate masses, clear academic-use license and traceable DOI. No inferred grouping from mixtures or row order. All candidates, failures, licenses, downloads and hashes are recorded. No external dataset may enter evaluation until its exact feature mapping, selection, target geometry, missingness handling and source-overlap audit are added to a timestamped data-admission appendix. The appendix cannot change this protocol's tests.

Exclude confirmed derived subsets and remove exact shared source DOIs from the training corpus for cross-corpus P2. Within-corpus BCCD P1 retains the original cohort, with a separate source-exclusion sensitivity if overlap is found. A corpus with unresolved cross-corpus provenance is exploratory, not independent confirmation. This already applies to AAC: only 28/52 labels were DOI-resolved in v3. Do not pretend that zero detected overlaps proves no overlap. Lack of two admissible external datasets is reported as an unmet confirmation requirement.

## P1 endpoints and design

Seed base 20261009; repeats 0..19. Outer study folds use the v3 random-study-order greedy record-balancing algorithm (five folds); record folds use shuffled KFold(5) with the same seed. All paired methods share each outer partition. Inner GroupKFold(5), even for outer record-split comparisons. All imputation/scaling, group sizes, distance scales and model fitting use inner training data only. Choose pooled validation record MSE; ties choose the first registered configuration. All-missing training columns use zero fallback and retain dimensionality.

SA-kNN: ten nearest neighbors with per-source quota m in [10,5,3,2,1] (baseline first for ties); search all available training rows until ten are found. If the quota makes ten impossible, use all eligible neighbors and record their count. Baseline uniform 10-NN.

SA-QP: K=min(50,n_train), lambda1 in [0.1,1,10], lambda2 in [0,0.1,1,10]. Baseline uniform 10-NN; separate mechanism comparator is the best lambda2=0 candidate selected within the same inner CV. Save q, r, weighted distance, feasibility and optimization residuals. Full budget 20 repeats. Only if measured QP cost exceeds 12 hours may its repeat count be reduced to 10; log the benchmark and amendment before production, keep all already computed outcomes. No other method may be reduced.

SA-RF: base 300 trees, minimum leaf 3, remaining original sklearn defaults and seed; weights n_group^(-alpha), alpha in [0,0.5,1], normalized to average 1. Study-bootstrap variant draws S studies with replacement for each tree, uses all their records with multiplicities and otherwise the same tree settings. Treat weighted and study-bootstrap variants as separate registered methods.

SA-HGB: original max_iter=200, learning_rate=.06, max_leaf_nodes=15, l2_regularization=1, early_stopping=False; normalized n_group^(-alpha), alpha in [0,0.5,1]. Baseline alpha=0. Mixed-effects/tree competitor attempted only with verified package/API; installation failure is retained and does not authorize silently calling another model GPBoost.

Main endpoint is baseline squared error minus selected-method squared error, in MPa², averaged over repeats per record then records. Record-weighted bootstrap: sample original studies with replacement 2000 times, include all their cached losses and recompute the record-weighted ratio of sums. This is conditional on fitted models and observed corpora, not a full retraining bootstrap. Do not treat 20 repeated splits as 20 independent samples.

Report ordinary paired percentile 95% intervals and simultaneous Bonferroni intervals over the five P1 families (SA-kNN, SA-QP, weighted RF, cluster RF, weighted HGB). The original nominal-interval success criterion is shown verbatim; any confirmatory claim that "at least one works" additionally requires the simultaneous interval to exclude zero. External success requires the same method to have positive gains in two provenance-admissible external corpora. Without them the full P1 criterion cannot pass. Also report RMSE, study-equal sqrt(mean study MSE), R² and number of positive repeats; random-split costs and q/r/distance changes are secondary.

## P2

Use fixed baseline kNN/RF/HGB random-fold out-of-fold errors and geometry, not the outer study prediction errors, to build input features. One outcome unit is a single bibliographic study in one outer repeat; its target is that study's mean squared error under study-disjoint training. Average repeats before cross-corpus reporting or cluster the original study.

Features: log(random-fold MSE + 1e-6), mean W, SD W, mean q, mean nearest-neighbor distance, log study record count, log total record count, log total study count, sum(n_j²)/n. Positive distance features are not mechanically comparable across descriptor systems; report this limitation. Raw MSE has MPa² units throughout.

Meta-models: Ridge(alpha=1) on standardized inputs and log target MSE; HGB(max_iter=100,max_leaf_nodes=7,l2_regularization=10,early_stopping=False), log target, monotone increasing only for random MSE and distance, other signs unconstrained. No target-corpus tuning. Baselines random MSE and old T4 extrapolation (only where its needed fit is defined on training data).

Cross-corpus is primary; perform BCCD-to-external and leave-one-corpus-out with source-disjoint admission. Within-corpus cached-label GroupKFold is exploratory because underlying OOF models share responses; do not claim independent nested deployment validation from it. A fully isolated nested variant must refit base models inside each outer meta-training partition before being so described.

Success: macro-average over external corpora of mean absolute relative error <= .20 and <= half naive error for the same model/corpus. Denominator max(observed MSE,1e-6), report sensitivity excluding no records and the tiny-denominator count.

## P3

Outer whole-study folds as P1, 20 repeats, alpha=.05. Choose the SA family using only inner training CV, never pooled outer performance. HGB evaluated separately. Randomly partition outer-training groups with fixed seed: calibration count max(19,ceil(.25*S_train)), provided >=10 proper-training groups remain; otherwise report insufficient groups and infinite intervals. Fit and select point model and difficulty model on proper-training groups only. No recalibration on test outcomes.

Difficulty fit uses proper-training GroupKFold OOF absolute residuals; Ridge(alpha=1) predicts log(abs residual+1e-3) from q, weighted distance, maximum study weight (not true test-study W, which is zero), and point prediction. Standardization training-only; positive scale exp(clipped prediction [-10,10]).

Primary calibration samples one record uniformly per calibration study. Use rank ceil((S_cal+1)*.95) in the augmented score list with +infinity. Group-max scores are sensitivity; one-sample scores guarantee marginal coverage for a uniformly sampled new exchangeable study and record, not conditional coverage in every study. Random-record and unstandardized grouped split conformal are matched comparators. Replicate the supplied group CV+ implementation on identical data, document its precise score weighting and coverage claim; do not use old saved widths from different splits as a comparison.

Success requires equal-study coverage in [.93,.97] AND mean width <=.85 times matched CV+ on BCCD and >=one admitted external corpus. Record coverage also reported; add study-cluster intervals for coverage. Infinite widths remain in reporting and fail efficiency. Twenty repeats are not independent study samples.

## A and stopping rules

Secondary variance recovery only after P1–P3: surfaces 30-NN, strongly regularized HGB, and source-centered-response smoother; tau² in [0,60,200]; 100 simulations per cell permitted by brief; use each of the other two surfaces to calibrate zero-null offset and gain. At tau²=0 relative bias is undefined: report absolute bias and interval inclusion of zero separately, never apply 15% of zero. At positive tau² require absolute bias <.15*tau² and 90–98% coverage for every declared cell. No real-data variance-identification claim without all checks.

Report failed, unsupported, unavailable and not-yet-run endpoints separately. A pending endpoint is not a negative experimental result. No new grids, datasets or subgroup selection after inspection to obtain significance. Full manuscript rebuild follows completed verified evidence; intermediate reports are explicitly labeled.
