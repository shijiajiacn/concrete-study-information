# Prospective operational source audit (continuation)

Created 2026-10-20, before this continuation's Crossref matching. P1 interim
outcomes have already been inspected; this is not an outcome-blind admission rule.
The original PREREG.md and its hash remain authoritative.

Query unresolved AAC and RAC citations using Crossref query.bibliographic,
retain the first five results and raw responses. Normalize titles by Unicode
normalization, lowercase, and alphanumeric tokens; compare with SequenceMatcher.
Accept title similarity >=0.90; alternatively >=0.80 with exact normalized
first-author surname, publication year and journal. Missing citation fields
cannot satisfy the alternative condition. Retain unresolved or ambiguous ties;
never infer a DOI from the top search rank alone. Extract quoted AAC titles
and RAC titles preceding [J]/[D]; other unstructured titles need manual review.

Compare normalized resolved DOIs across BCCD, AAC and RAC. For unresolved
citations compare first-author surname, year and title similarity >=0.80,
recording such matches as potential overlap for review, not resolved identity.

The continuation brief proposes <=30% unresolved records as an operational
admission threshold. This threshold was absent from the frozen plan. Therefore
report it descriptively only; satisfying it does NOT automatically establish
independent confirmation under the original stricter unresolved-provenance gate.
Known overlap is reported with exclusion sensitivity. The original BCCD P1
cohort remains fixed. P2 removes known shared DOI sources from training before
any source-disjoint claim. Unresolved provenance remains exploratory.

RAC duplicate sensitivity keeps the first original workbook row in each exact
11-feature duplicate set, regardless of outcomes; report conflicting strengths
and sources within sets. Evaluate kNN and HGB (the strongest completed BCCD
ordinary baseline), explicitly a post-interim sensitivity, not a new
confirmatory selection or a replacement for primary results. Retain the same
20 repetitions, folds, tuning grids and source partition algorithm.

Do not search for new datasets. HVFA and NDT are the only pending candidates.
