# Study information and random-split optimism in concrete strength prediction

Code, analysis tables, pre-specified analysis plans and summary results for the manuscript

> **Random splits overstate accuracy on future studies in concrete strength prediction: the role of study information**
> F. Tan, R. Liu, G. Sun, Z. Xiao, R. Yan, J. Shi (manuscript under review).

The study uses four public compilations of concrete compressive strength (BCCD, SCM, AACclean, RACclean) and asks how much of the accuracy obtained under random splitting comes from information about the source study. It compares study-disjoint predictions, a scalar study-offset correction (BLUP), a local residual-field correction (hierarchical Gaussian process, HGP) and retrained learners with and without study random effects (HGB, RF, MERF, GPBoost), and it adds chronological validation on later-published studies.

## Repository layout

The analysis was carried out in stages. Each stage directory keeps the relative paths used by its code, so the scripts run without modification from the repository root.

| Directory | Content | Used for |
| --- | --- | --- |
| `v4_delivery/` | Analysis tables for BCCD, AAC and RAC; base model code (`study_models.py`, `run_p1.py`, …); first analysis plan | Data, Online Resource 1 (S1–S4) |
| `v5_delivery/` | SCM table, source-resolved row lists for AACclean and RACclean, admission records; repeated random and study-disjoint cross-validation (`run_cells.py`) | Saved predictions of all learners |
| `v6_delivery/` | Variance estimation and scalar calibration (`run_primary.py`, `run_secondary.py`) | Training-only variance components, calibration curves |
| `v7_delivery/` | Matched-record diagnostics, training-size matching, metadata and conversion analyses (`run_matched.py`, `filtered_matched.py`, `run_metadata.py`, …) | Scalar recovery ratios, robustness controls, publication years |
| `v8_delivery/evidence/` | Summary tables used by the figures | Fig. 2 |
| `v9_working/` | Extensions on saved predictions (`run_extensions_v9.py`) | Online Resource 1 |
| `v10_working/` | Two-component residual model fitted by block REML, matched and calibration benchmarks (`run_hgp_matched_v10.py`, `run_hgp_calibration_v10.py`), theory checks | HGP results, variance components |
| `v11_working/` | Selection of calibration mixtures, matched comparison with MERF and GPBoost, chronological validation, retraining with the same target records, figure scripts and figures | Tables 3–6, Figs. 1–6 |

Each stage contains its analysis plan (`PREREG*.md`) and the SHA-256 file that locked it before execution where applicable. The manuscript explains which analyses were pre-specified and which were post hoc. Summary results are in each stage's `results/` folder; cell-level prediction caches are distributed separately (see below).

## Data

| Corpus | File | Source | Licence |
| --- | --- | --- | --- |
| BCCD | `v4_delivery/inputs/v3/source_package/reproducibility/data/D28.csv` (rows with `dataset == "BCCD"`) | Li Z, Yang K, He Q, Gong K (2026) Blended cement concrete database. Zenodo. https://doi.org/10.5281/zenodo.18080351 | CC BY-NC 4.0 |
| SCM | `v5_delivery/data/SCM.csv`, `SCM_schema.json` | Liu W, Mo H, Lee CK (2025) A global dataset of SCM-blended concrete and its properties. Mendeley Data. https://doi.org/10.17632/npwgdyy4np.1 | CC BY 4.0 |
| AAC / AACclean | `v4_delivery/data/AAC_fixed.csv`, `v5_delivery/data/AACclean_rows.json` | Moreno Torres B, Völker C, Firdous R (2023) An alkali-activated concrete dataset for sustainable building materials. Zenodo. https://doi.org/10.5281/zenodo.7805018 | CC BY 4.0 |
| RAC / RACclean | `v4_delivery/data/RAC.csv`, `v5_delivery/data/RACclean_rows.json` | Zhang M, Liu J, Chen Y, Wang Y, Kang B, Lu D (2026) Databases for synergistic multi-performance optimization of recycled aggregate concrete using explainable machine learning and NSGA-III. Mendeley Data. https://doi.org/10.17632/3xvfyycp8d.1 | CC BY 4.0 |

`D28.csv` also contains 425 rows of the UCI concrete compressive strength data (Yeh 1998), which are excluded from all analyses. The derived tables keep the licence of their parent data; see [DATA_LICENSE.md](DATA_LICENSE.md). Please cite the original datasets when using these files.

## Prediction caches

The v9–v11 analyses reuse saved predictions and variance estimates from earlier stages (263 MB in 11,655 small files). They are provided as `prediction_caches.zip` in the GitHub release of this repository. Unzip it in the repository root; the files land in `v5_delivery/results/cells/`, `v6_delivery/results/cells/`, `v6_delivery/results/variance/` and `v7_delivery/results/matched/`. Check the archive against `prediction_caches.zip.sha256`.

## Reproducing the v11 analyses

```bash
python -m pip install -r requirements.txt
# unzip prediction_caches.zip in the repository root, then:
cd v11_working/analysis
python eb_ed_design.py      # selection of calibration mixtures and interval coverage
python ec_ed_matched.py     # matched comparison with MERF, GPBoost and nearest mates
python t2_temporal.py       # chronological validation
python r3_retrain.py        # retraining with the same target records
python merf_arm.py          # MERF retraining subset
python f1_forecast.py       # label-free accuracy forecast
cd ../code
python build_figures_v11.py
python build_fig1_fig6_v11.py
```

Results are written to `v11_working/results/` and figures to `v11_working/figures/`; the committed versions are those reported in the manuscript. On a desktop computer the retraining scripts (`r3_retrain.py`, `merf_arm.py`) took about 20–30 minutes each and the other scripts one to two minutes. Random seeds are derived from fixed strings, so reruns reproduce the reported numbers up to library-version differences.

Earlier stages can be rerun from the analysis tables with the scripts in their `code/` folders, in stage order; the full runs take days on a single machine.

## Environment

Python 3.11 with numpy, pandas, scipy, scikit-learn, gpboost and merf (versions in `requirements.txt`).

## Licence

Data: see [DATA_LICENSE.md](DATA_LICENSE.md). Code: the authors will add a code licence on publication; until then, please contact the corresponding author for reuse.

## Contact

Jiajia Shi, School of Transportation and Civil Engineering, Nantong University (shijj@ntu.edu.cn).
