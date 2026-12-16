"""Build the manuscript only from complete, independently checked result tables."""
from study_models import *
import json,re,shutil
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])+'\n'
def fmt(v):return f'{float(v):.2f}'
def main():
    primary=pd.read_csv(ROOT/'results/P1_summary.csv')
    for name in ['BCCD','AAC','RAC']:
        assert len(primary[primary.dataset==name])==10, 'P1 incomplete'
    assert json.loads((ROOT/'results/P1_independent_verification.json').read_text())['passed']
    assert json.loads((ROOT/'results/P2_P3_independent_verification.json').read_text())['passed']
    p3=pd.read_csv(ROOT/'results/P3_summary.csv')
    assert set(p3.dataset)=={'BCCD','AAC','RAC'},'P3 incomplete'
    A=pd.read_csv(ROOT/'results/A_summary.csv')
    controls=pd.read_csv(ROOT/'results/P1_QP_control.csv')
    study=primary[primary.protocol=='study'];b=study[study.dataset=='BCCD'].set_index('family')
    source=SOURCE_V3/'paper'
    old=(source/'manuscript_validated_v3.md').read_text(encoding='utf-8')
    title=old.splitlines()[0]
    introduction=old[old.index('# 1 Introduction'):old.index('# 2 Theory')]
    introduction=introduction[:introduction.index('We develop a study-weight framework')]
    introduction+=(
        'Recent concrete studies examine composition-based leakage in multi-split evaluation [47], '
        'external benchmarking of TabPFN [48], and multi-dataset strength inference [49]. These are '
        'relevant checks on the adequacy of ordinary random validation. Our focus is the distinct '
        'contribution of bibliographic sources to each prediction, the trade-off between source concentration '
        'and distance, and the separate provenance requirement for independent external confirmation. '
        'Convex optimization of linear estimators has established minimax precedents [51]; the novelty '
        'claim here is limited to the study-concentration formulation motivated by the risk identity '
        'and its controlled tests in literature-compiled concrete data, not quadratic programming itself.\n\n'
        'Duplicate-aware nested evaluation is also used in adaptive mixing [52], and a directly related '
        'concrete study already combines bibliographic study-disjoint evaluation with cross-publication '
        'duplicate linkage [53]. Grouped validation alone is therefore not our novelty claim. '
        'Our source-penalty formulation and penalty-free control address an additional prediction mechanism; '
        'our unresolved provenance and feature-duplicate sensitivity do not replace a complete '
        'specimen-linkage audit.\n\n'
        'We test source-aware nearest-neighbour quotas and a convex weight penalty alongside established '
        'source reweighting and cluster bootstrap forests. Nested source-disjoint evaluation distinguishes '
        'relative improvements from the absolute accuracy of a strong ordinary baseline. Validation-gap '
        'prediction, hierarchical calibration [50], and cross-surface variance recovery are prespecified '
        'falsification checks. Negative and unavailable endpoints remain part of the evidence.\n\n')
    theory=old[old.index('# 2 Theory'):old.index('# 3 Data')]
    theory+=r"""
## 2.5 Study aware weights for new study prediction

For the nearest 50 available training records, let $d_i$ denote feature distance
and let $G_{ik}=1\{j_i=j_k\}$. The proposed weights minimize

$$
(d^\top w)^2+s\lambda_1 w^\top w+s\lambda_2 w^\top G w,
\qquad w\geq0,\quad {\bf1}^\top w=1,
$$

where $s=\max\{\operatorname{median}(d)^2,10^{-12}\}$. Positive $\lambda_1$
makes the quadratic form strictly convex, hence the minimizer is unique.
The Karush–Kuhn–Tucker conditions are
$2Qw+\nu{\bf1}-\mu=0$, primal feasibility, $\mu\geq0$ and $\mu_iw_i=0$.
For an active set $A$, $w_A=Q_{AA}^{-1}{\bf1}/({\bf1}^\top Q_{AA}^{-1}{\bf1})$,
provided all active weights and excluded-coordinate dual inequalities are valid.

With $S_c$ represented candidate sources, $q=\sum_jW_j^2\geq1/S_c$.
As $\lambda_2$ grows, source totals approach equality among these candidates,
not among sources outside the neighbourhood. Setting $\lambda_2=0$ leaves
distance and record-concentration penalties; it does not reproduce uniform
10NN. A separately tuned zero-source-penalty comparator therefore isolates
the incremental contribution of the source penalty.

For a fixed Lipschitz constant and valid variance coefficients, squared bias
is bounded by $L^2(d^\top w)^2$. Minimization orders this upper bound on a
common candidate simplex. It does not order actual prediction risks, and
response-based hyperparameter selection does not preserve the exact
response-independent-weight identity for the full selected procedure.
The quota method is a distinct nonnegative smoother with at most $m$ neighbours
per source; it trades lower source concentration for potentially greater
distance. Neither formulation identifies the latent study variance.

"""
    methods=r"""
# 3 Data and evaluation design

## 3.1 Corpora and provenance

BCCD contains 3,351 positive 28-day strength records from 241 bibliographic
sources, with the same 24 input descriptors and target harmonization as the
validated preceding analysis [40,41]. AAC contains 700 reported positive
28-day cube strengths from 52 sources [46]. Thirteen formulation mass
features are zero-filled and three curing descriptors are imputed inside
training folds. Zero filling follows the declared harmonization assumption;
unreported water or aggregate mass is not necessarily absent. The earlier
AAC encoding is retained as a sensitivity analysis rather than silently erased.

RAC contains 1,736 publisher-harmonized 28-day cube-equivalent strengths from
116 sources (DOI 10.17632/3xvfyycp8d.1). Eleven published mixture and aggregate
property predictors are used. Source identifiers are restored only from
explicitly merged workbook cells. All rows, including 87 publisher-flagged
outliers, remain in the primary analysis. The source label and outlier flag
are not predictors.

Crossref matching rules were written and hashed before the continuation audit,
after interim outcomes were already observed. AAC has 21 unresolved source
citations representing 33.43% of records; RAC has 42 representing 49.25%.
Exact DOI and author/year/title comparisons did not establish complete
independence. These corpora are exploratory extensions, not two independent
confirmations. The continuation's 30% unresolved-record threshold was absent
from the original analysis plan and is not retroactively treated as preregistered.

RAC has 112 members of 55 exactly matching predictor groups; 47 groups cross
source labels and 23 contain differing strengths. Matching predictors do not
alone prove duplicate experiments. A disclosed post-interim sensitivity keeps
the first original row per predictor group, leaving 1,679 records, and reruns
kNN and the HGB baseline selected before this sensitivity.

UHPC lacks row-level bibliographic labels. HVFA table extraction yields only
101 rows from ten displayed sources with all required masses, specimen codes
and positive 28-day strengths; this fails the fixed 300-record/20-source gate.
NDT feature eligibility could not be verified because original-file access
failed. None is added selectively after outcome inspection.

## 3.2 Frozen nested evaluation

The locally timestamped PREREG.md was frozen before v4 predictions; it is not
a public registry submission. Earlier BCCD/AAC evidence was already known.
Twenty repeats use five shared outer folds for both source-disjoint and
random-record protocols. Source folds randomize source order and greedily
balance record counts. Five inner GroupKFold partitions choose pooled
validation MSE even when the outer split is by records. Imputation, scaling,
source counts and models are fitted on each inner training partition.

Source quotas are selected from 10,5,3,2,1. QP uses the nearest 50 records,
$\lambda_1\in\{0.1,1,10\}$ and $\lambda_2\in\{0,0.1,1,10\}$.
Uniform 10NN and separately tuned $\lambda_2=0$ weights are explicit comparators.
Weighted RF and HGB use source-size weights $n_j^{-\alpha}$ with
$\alpha\in\{0,0.5,1\}$, normalized to average one. RF uses 300 trees and
minimum leaf size three. HGB uses 200 iterations, learning rate 0.06,
15 leaves, L2=1 and no early stopping. Cluster RF samples complete sources
with replacement for each of 300 trees. Reweighting and source bootstrap
are established tools, not newly invented learning algorithms.

QP solves use quadprog, OSQP and a feasible active-set fallback, with
$10^{-10}I$ numerical jitter. Every solution is checked against the original
objective for primal feasibility, stationarity, dual feasibility and
complementarity to $10^{-8}$. Legacy SLSQP cells lack saved weights and were
archived and recomputed rather than asserted equivalent. All 20 repeats
are retained. A GPBoost random-intercept competitor uses a fixed
implementation specification documented in the supplement; it is not an
exhaustively tuned competitor.

## 3.3 Estimands and uncertainty

P1 is baseline squared error minus selected-method squared error, averaged
over repeats per original record and then over records. Two thousand
bootstrap resamples draw original sources and recompute the record-weighted
ratio. Ordinary 95% and five-family Bonferroni 99% intervals are reported.
These intervals condition on the fitted predictions and observed corpora;
they do not include full pipeline retraining uncertainty. Twenty overlapping
repeated splits are not twenty independent samples. Absolute RMSE is the
mean of the repeat-specific RMSEs. Study-equal RMSE and R² are reported
separately. The full external criterion requires the same method to improve
in two provenance-admissible external corpora.

## 3.4 Validation gap and prediction intervals

P2 predicts source-disjoint source MSE using fixed-baseline random-fold errors
and geometry, source size and corpus size/concentration. Standardized
Ridge(alpha=1) and a prespecified monotone HGB predict log MSE without
target-corpus tuning. RF/HGB use fixed 10NN geometry covariates as proxies,
not extracted tree weights. Cross-corpus results remain exploratory until
provenance is resolved; cached within-corpus meta-validation is not presented
as a fully nested deployment experiment.

P3 divides each outer training cohort into proper-training and calibration
sources. Calibration uses at least 19 sources and leaves at least ten for
proper training. SA family and hyperparameters are chosen only by inner
proper-training grouped validation. HGB is evaluated separately.
A training-only Ridge difficulty model predicts log absolute OOF residual
from concentration, distance, maximum source mass and point prediction.
kNN/QP use their actual weights; trees use a declared 10NN geometry proxy.

One uniformly selected record per calibration source supplies the primary
score. The quantile is the ceiling of $(S_{\rm cal}+1)0.95$ in the score list
augmented by infinity. Group-max, pooled-record calibration and unscaled
source calibration are reported as matched sensitivities. The guarantee is
marginal for an exchangeable new source and record, not conditional within
every source. The original ten-source-fold, record-weighted CV+ implementation
is refitted on current outer partitions using its original LGBM specification.
Its base learner and training sample size differ from split-conformal SA/HGB;
width differences therefore do not isolate calibration alone.

P3 success requires study-equal coverage 0.93–0.97 and mean width at most
0.85 of the refitted CV+ comparator on BCCD and an admissible external corpus.
Source-cluster coverage intervals accompany record coverage and width.

## 3.5 Secondary variance recovery

Known-truth recovery uses fixed observed covariates, three mean surfaces
(30NN, strongly regularized HGB and source-centered 30NN), study variances
0,60,200 MPa² and the original record variances 20,80 MPa². One hundred
simulations per cell are used. Each other surface supplies an independently
simulated zero-null slope offset and positive-variance gain. All four
original paired-regression specifications are retained. Transformed
bootstrap intervals condition on estimated calibration constants, so they
do not incorporate calibration-estimation uncertainty. Zero variance uses
absolute bias and zero inclusion; relative bias is undefined.

"""
    results='# 4 Results\n\n## 4.1 Relative improvement and absolute performance\n\n'
    results+='**Table 1. Source-disjoint P1 results.** Positive MSE gain favours the source-aware method. Intervals are five-family simultaneous intervals; all rows contain 20 repeats.\n\n'
    results+=table(['Corpus','Method','MSE gain','99% interval','Baseline RMSE','SA RMSE'],
                   [[r.dataset,r.family,fmt(r.mse_gain),f'[{fmt(r.simultaneous_low)}, {fmt(r.simultaneous_high)}]',
                     fmt(r.baseline_RMSE),fmt(r.selected_RMSE)] for _,r in study[study.dataset!='RACdedup'].iterrows()])
    q=controls[(controls.dataset=='BCCD')&(controls.protocol=='study')].iloc[0]
    results+=f"""
On BCCD, the quota smoother reduces MSE by {b.loc['kNN','mse_gain']:.2f} MPa²
and the QP by {b.loc['QP','mse_gain']:.2f} MPa² relative to uniform 10NN.
Against the separately tuned zero-source-penalty QP, the incremental gain is
{q.mse_gain_over_lambda2_zero:.2f} MPa² (nominal 95% interval
[{q.ci_low:.2f}, {q.ci_high:.2f}]); this control is essential for interpreting
the source penalty. Cluster RF also improves its ordinary RF comparator.
Ordinary HGB nevertheless remains more accurate in absolute BCCD RMSE
({b.loc['HGB','baseline_RMSE']:.2f} MPa) than the study-aware smoothers or cluster RF.
Neither ordinary sample reweighting variant supports a universal improvement.
Complete study-equal RMSE, R², random-record costs and QP controls appear in
the supplement.

![Paired P1 improvements](../figures/P1_gains.png)

**Figure 1. Relative improvements under source-disjoint evaluation.**
Bars show paired mean gains and simultaneous intervals. External-corpus
bars describe exploratory cohorts, not established independent replications.

![Absolute prediction errors](../figures/P1_absolute.png)

**Figure 2. Absolute source-disjoint RMSE.** Relative improvement over a weak
baseline is distinguished from the lowest absolute error.

## 4.2 Mechanism and robustness

Quota kNN reduces source concentration while increasing distance and keeping
record concentration fixed. Its deterioration under random-record splits
is consistent with losing the same-source covariance term in the identity.
It is not a proof of that mechanism, because distance and approximation bias
also change. The QP control comparison supports an incremental penalty
effect on BCCD; external controls are reported irrespective of direction.

![Concentration and distance changes](../figures/P1_mechanism.png)

**Figure 3. Geometry changes.** Changes in source concentration, record
concentration and weighted distance are secondary empirical mechanisms.
Hyperparameter selection does not preserve response-independent inference.

The RAC duplicate-feature sensitivity is reported alongside, not instead
of, the full cohort. Provenance remains unresolved even after removing
matching feature rows. The GPBoost run contains one reproducible native
failure in AAC; no complete AAC comparison is inferred from 99 folds.
Its fixed specification is not evidence about the best achievable GPBoost
performance. Its compressed predictions indicate substantial underfitting;
these results do not establish superiority over competently tuned
mixed-effects tree models.

## 4.3 Validation gap prediction and hierarchical intervals

The prespecified kNN validation-gap predictor does not meet the numerical
success criterion; the RF/HGB extensions and all negative comparisons are
reported in the supplement. No feature or learner retuning was used to
rescue this endpoint.

**Table 2. Primary hierarchical calibration and matched CV+ results.**
Coverage is study-equal; width is record-mean MPa. External results remain exploratory.

"""
    selected=p3[p3.method.isin(['SA_source_sample_scaled','HGB_source_sample_scaled','original_LGBM_record_weighted_group_CVplus'])]
    results+=table(['Corpus','Method','Coverage','Width','Width/CV+'],
                   [[r.dataset,r.method.replace('_source_sample_scaled','').replace('original_LGBM_record_weighted_group_CVplus','CV+'),f'{r.study_coverage:.3f}',fmt(r.mean_width),f'{r.width_ratio_CVplus:.3f}'] for _,r in selected.iterrows()])
    passed=selected[selected.method!='original_LGBM_record_weighted_group_CVplus']
    results+=f'\n{int(passed.meets_numeric_threshold.sum())} of {len(passed)} primary model/corpus combinations meet both numerical coverage and width thresholds. The full independent-external P3 criterion remains unmet because source admissibility is unresolved.\n\n'
    results+='## 4.4 Variance diagnostics and identification limits\n\n'
    results+='**Table 3. Archived model-dependent diagnostics.** These earlier analyses are not newly rerun estimates of a common identified parameter.\n\n'
    results+=table(['Diagnostic','MPa²'],[['Matched-mixture scatter','2.25'],['Within-source variogram intercept','14.04'],['Between-source variogram intercept','264.87'],['Difference of intercepts','250.83'],['GP source component','89.46'],['GP component after source withholding','22.58'],['Cross-fitted residual component','128.87']])
    results+='\n**Table 4. Archived paired-regression half-slopes.** These are descriptive associations, not identified study variances.\n\n'
    results+=table(['Specification','Half-slope MPa²','Bootstrap interval'],[['M1 record','176.21','[90.76, 284.88]'],['M1 study-equal','184.77','[118.39, 270.07]'],['M2 record','257.62','[27.53, 390.57]'],['M2 study-equal','146.81','[-61.55, 233.81]']])
    pos=A[A.tau2>0];allpass=bool(pos.passes_positive.all())
    results+=f'\nThe cross-surface extension meets its numerical bias/coverage criterion in {int(pos.passes_positive.sum())}/{len(pos)} positive-variance cells. Overall numerical recovery is {"supported conditionally" if allpass else "not supported"}. Calibration uncertainty is omitted from transformed intervals, further limiting any identification claim. Archived semivariograms, GP analyses, learning curves, difficulty scores, all-age results and 360 identity checks are retained in the supplement and explicitly labelled historical.\n\n'
    discussion=r"""
# 5 Discussion and conclusions

The strongest defensible contribution is the connection between source
concentration, a convex smoother penalty and controlled new-source tests.
The BCCD result extends beyond kNN to a cluster bootstrap forest, but does
not establish that a source-aware method is the best practical learner.
Ordinary HGB remains the stronger BCCD absolute baseline. Tree reweighting
and bootstrap algorithms are established techniques; their empirical role
cannot support a claim of algorithmic invention.

The three manuscript scenarios proposed in the continuation brief are not
exhaustive: a tree method can pass the main-corpus simultaneous interval
while external source admissibility remains unmet. That is the present
evidential limitation. We therefore report partial support without forcing
an externally confirmed narrative or falsely claiming that only smoothers
improve. Positive external point estimates are not independent confirmation.

The main mechanism test is the penalty-free QP control, together with
concentration, distance and record-concentration measurements. Comparisons
with uniform kNN alone would conflate source penalization with ordinary
distance weighting. The risk identity is exact only for response-independent
weights under its stochastic assumptions; fitted trees, selected penalties
and correlated compositions do not automatically inherit that statement.

Repeated splits quantify variation across partitions of the observed
corpora, not variation across independently collected databases. Bootstrap
intervals condition on cached predictions. Missing source citations, possible
cross-paper specimen reuse, harmonization assumptions, different descriptor
systems and source-size imbalance limit transportability. A bibliography
DOI match checks published identity, not specimen independence.

Hierarchical calibration addresses a different question from point-error
reduction. One sampled score per source targets a uniformly sampled new
exchangeable source and record. It does not guarantee each-source coverage.
The empirical CV+ comparator pools records and uses a different base learner
and training amount; width differences cannot be attributed solely to the
new calibration rule. Tree difficulty proxies and conditional calibration
constants in variance recovery are additional limitations.

The study-weight framework yields testable improvements in selected
new-source comparisons and an explicit account of their costs. It does
not identify latent study variance from regression slopes, establish
universal model superiority, or complete independent external confirmation.
These distinctions are part of the result.

# Data and code availability

BCCD is distributed under CC BY-NC 4.0 at DOI 10.5281/zenodo.18080351;
AAC under CC BY 4.0 at DOI 10.5281/zenodo.7805018; RAC under CC BY 4.0 at
DOI 10.17632/3xvfyycp8d.1. Source records, download timestamps, original file
hashes and derived-cohort rules are retained in the reproducibility package.
RAC and candidate downloads and the continuation metadata audit took place
on 20 October 2026; BCCD/AAC source-file provenance is retained from the
preceding package rather than assigned a fabricated new download date.
Repository: [[TO FILL]].

# Author information and declarations

Authors and affiliations: [[TO FILL]]. Funding: [[TO FILL]].
Author contributions: [[TO FILL]]. Competing interests: [[TO FILL]].

"""
    abstract=f"""## Abstract

Literature-compiled concrete data can reward models for retaining observations
from the test publication. A study-weight risk identity motivates neighbourhood
quotas and a convex source-concentration penalty, evaluated by nested
source-disjoint validation. On 3,351 BCCD records from 241 sources, twenty
fivefold repetitions yield MSE reductions of {b.loc['kNN','mse_gain']:.2f} and
{b.loc['QP','mse_gain']:.2f} MPa² for quota kNN and penalized weights relative to
uniform 10NN; both five-family simultaneous intervals exclude zero. A source
bootstrap forest also improves ordinary RF, but ordinary histogram boosting
retains lower absolute RMSE ({b.loc['HGB','baseline_RMSE']:.2f} MPa).
Lower source concentration, greater distance and random-split deterioration
are consistent with the proposed trade-off without proving its causal
decomposition. AAC and RAC provide exploratory extensions because bibliographic
independence remains unresolved. Validation-gap prediction fails its kNN
criterion; hierarchical interval and variance-recovery checks delimit further
claims. The evidence partially supports study-aware prediction while separating
relative improvements, practical model ranking and latent-variance identification.

**Keywords:** concrete strength; source-disjoint validation; study concentration;
quadratic programming; hierarchical prediction; provenance

"""
    references=old[old.index('# References'):]
    metadata=json.loads((ROOT/'results/reference_verification.json').read_text(encoding='utf-8'))
    accepted=metadata[:3]+[metadata[3]['candidates'][0],metadata[4]['candidates'][0]]
    for number,ref in enumerate(accepted,47):
        authors=', '.join(v.get('family','') for v in ref.get('authors',[]))
        year=ref['published']['date-parts'][0][0]
        references+=f"\n{number}. {authors} ({year}). {ref['title'][0]}. https://doi.org/{ref['doi']}\n"
    extra=json.loads((ROOT/'results/reference_continuation.json').read_text(encoding='utf-8'))
    direct=extra['candidates'][0]
    assert direct['title'][0]=='Study-Disjoint Machine Learning for Concrete Compressive Strength'
    for number,ref in [(52,extra['verified_frontiers']),(53,direct)]:
        authors=', '.join(v.get('family','') for v in ref.get('author',[]))
        year=ref['published']['date-parts'][0][0]
        references+=f"\n{number}. {authors} ({year}). {ref['title'][0]}. https://doi.org/{ref['DOI']}\n"
    paper=ROOT/'paper';paper.mkdir(exist_ok=True)
    (paper/'manuscript_v4.md').write_text(title+'\n\n'+abstract+introduction+theory+methods+results+discussion+references,encoding='utf-8')
    supplement='# Supplementary evidence for study aware concrete strength prediction\n\n'
    supplement+='This supplement preserves complete outcomes, implementation limitations and archived analyses. Historical results are not labelled rerun.\n\n'
    for heading,filename in [('Full P1 results','P1_summary.csv'),('Absolute model performance','P1_absolute_performance.csv'),
                             ('QP penalty control','P1_QP_control.csv'),('Geometry changes','P1_mechanism.csv'),
                             ('GPBoost complete corpora','GPBoost_summary.csv'),
                             ('Hierarchical calibration','P3_summary.csv'),('Cross surface recovery','A_summary.csv')]:
        d=pd.read_csv(ROOT/'results'/filename)
        # Full machine-readable wide tables are linked; compact printable selections.
        supplement+=f'\n## {heading}\n\nThe complete table is supplied as `results/{filename}`.\n\n'
        if filename=='P1_absolute_performance.csv':
            supplement+=table(['Corpus','Split','Family','Variant','RMSE','Study RMSE','R²'],
                              [[r.dataset,r.protocol,r.family,r.method,fmt(r.RMSE),fmt(r.study_RMSE),f'{r.R2:.3f}'] for _,r in d.iterrows()])
    for family in ['knn','RF','HGB']:
        d=pd.read_csv(ROOT/'results'/f'P2_{family}_summary.csv')
        supplement+=f'\n## P2 {family}\n\n'+table(['Transfer','Target','Model','Relative error','Naive error'],
                         [[r['mode'],r.target,r.meta_model,f'{r.relative_error:.3f}',f'{r.naive_relative_error:.3f}'] for _,r in d.iterrows()])
    supplement+='\n## Execution and provenance disclosures\n\n'+(ROOT/'EXECUTION_DETAILS_RESUME.md').read_text(encoding='utf-8')+'\n'+(ROOT/'CANDIDATE_CLOSURE.md').read_text(encoding='utf-8')
    moved=(old[old.index('## 4.3 Variance components'):old.index('## 4.5 Paired associations')]+
           old[old.index('## 5.2 Compositional geometry'):old.index('## 5.4 Conclusions')])
    moved=moved.replace('../figures/','../../manuscript_validated_v3_20261020/figures/')
    supplement+='\n# Archived analyses moved from the preceding main text\n\nThe following source text and figure numbers are historical. They are not rerun v4 estimates and do not replace current AAC/P3 results.\n\n'+moved
    archive=(source/'supplementary_validated_v3.md').read_text(encoding='utf-8')
    archive=archive.replace('../figures/','../../manuscript_validated_v3_20261020/figures/')
    supplement+='\n# Archived preceding supplement\n\nThe following is retained historical evidence. Its AAC encoding and old calibration widths are not substituted for current results.\n\n'+archive
    (paper/'supplementary_v4.md').write_text(supplement,encoding='utf-8')
    (paper/'highlights_v4.md').write_text('\n'.join([
        '- A source-concentration penalty follows from a conditional-risk identity.',
        '- Nested source-disjoint tests separate relative gains from absolute accuracy.',
        '- Ordinary HGB remains the stronger absolute BCCD baseline.',
        '- Unresolved provenance limits external confirmation.',
        '- Negative calibration and identification evidence is retained.'])+'\n',encoding='utf-8')
    (paper/'cover_letter_v4.md').write_text(f"""Dear Editor,

We submit “{title.lstrip('# ')}” for consideration in [[TO FILL]].
The manuscript connects bibliographic source contributions to a risk identity
and tests the resulting concentration penalty using nested source-disjoint
evaluation. It distinguishes improvements over matched comparators from
absolute model superiority and reports unresolved external provenance,
negative checks and a failed competitor cell transparently.

The contribution is a theory-guided formulation and controlled evidence,
not a claim that source reweighting, cluster bootstrap or quadratic programming
are new algorithms. The manuscript makes no identified latent-variance claim.
Authors, affiliations, funding and repository information require completion.

Corresponding author: [[TO FILL]]
""",encoding='utf-8')
    print('Built v4 Markdown from complete verified tables')
if __name__=='__main__':main()
