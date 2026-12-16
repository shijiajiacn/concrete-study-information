"""Read-only source audit; writes only v4_delivery, never fits a model."""
from pathlib import Path
import sys, json, hashlib, urllib.request, datetime, traceback
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
sys.path.insert(0, str(BASE / "task_brief_v2_validation/.analysis_env"))
import numpy as np
import pandas as pd
SRC = BASE / "manuscript_validated_v3_20261020"
if not SRC.is_dir():SRC=ROOT/'inputs/v3'
MASS = ['OPC (kg/m3)','FA (kg/m3)','GGBFS (kg/m3)','SF (kg/m3)','MK (kg/m3)','Other SCM (kg/m3)','Coarse aggregate (kg/m3)','Fine aggregate (kg in 1m3 mix)','Total Na2SiO3 (kg in 1m3 of mix)','Total NaOH (kg in 1m3 mix)','Additional water (kg in 1m3 mix)','Superplasticizer (kg in 1m3 mix)','Total water (in solutions + additional) (kg in 1m3 mix)']
DESCRIPTORS = ['Initial curing time (day) ','Initial curing temp (C)','Final curing temp (C)']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def num(x): return pd.to_numeric(x.astype(str).str.strip().str.replace(',', '.', regex=False), errors='coerce')
def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
def main():
    raw = pd.read_csv(SRC/'downloads/AAC.csv', sep=';', encoding='latin1', low_memory=False)
    y = num(raw['28-d Cubic compressive strength (MPa)'])
    valid = y.notna() & (y > 0) & raw['Ref.'].notna()
    x = raw.loc[valid, MASS+DESCRIPTORS].apply(num)
    audit = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 raw_rows=len(raw), retained_rows=int(valid.sum()),
                 studies=int(raw.loc[valid,'Ref.'].nunique()),
                 missing=x.isna().sum().astype(int).to_dict(),
                 all_precursors_missing=int(x[MASS[:6]].isna().all(axis=1).sum()),
                 source_sha256=sha(SRC/'downloads/AAC.csv'),
                 caution='Zero encoding follows the requested harmonization assumption, not a universal inference that every unreported mass was absent.')
    x[MASS] = x[MASS].fillna(0)
    x['source_study_id'] = raw.loc[valid, 'Ref.'].astype(str)
    x['strength_cube_eq'] = y[valid]
    x['original_row'] = raw.index[valid]
    (ROOT/'data').mkdir(parents=True, exist_ok=True)
    x.to_csv(ROOT/'data/AAC_fixed.csv', index=False)
    dump(ROOT/'results/AAC_missingness_audit.json', audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
if __name__ == '__main__': main()
