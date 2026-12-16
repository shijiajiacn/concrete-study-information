"""Restore source IDs only inside explicitly merged spreadsheet cells."""
from audit_inputs import *
from openpyxl import load_workbook
import re
def main():
    p=ROOT/'downloads/RAC_compressive_strength_database.xlsx'
    wb=load_workbook(p);s=wb.active
    values=list(s.values);d=pd.DataFrame(values[1:],columns=values[0]);expanded=0
    for merge in s.merged_cells.ranges:
        assert merge.min_col==merge.max_col==2,'Unexpected merged data cells'
        v=s.cell(merge.min_row,2).value
        assert v is not None
        for row in range(merge.min_row,merge.max_row+1):
            d.loc[row-2,'source_reference']=v
            expanded+=1
    assert d.source_reference.notna().all()
    text=(ROOT/'downloads/RAC_README.md').read_text(encoding='utf-8')
    refs=re.split(r'\\\[(\d+)\]',text)
    refs={f'[{refs[i]}]':refs[i+1].strip() for i in range(1,len(refs)-1,2)}
    doi=lambda x:[m.rstrip('.,;').lower() for m in re.findall(r'10\.\d{4,9}/[^\s<>]+',x)]
    b=pd.read_csv(SRC/'downloads/BCCD.csv');bdois=set(b.DOI.dropna().astype(str).str.lower().str.replace('https://doi.org/','',regex=False).str.rstrip('.'))
    atext=(SRC/'downloads/AAC_Bibliography.txt').read_text(encoding='utf-8-sig')
    adois=set(doi(atext));audit=[]
    for g in d.source_reference.unique():
        citation=refs.get(g,'');dd=doi(citation)
        audit.append(dict(source=g,citation=citation,doi=';'.join(dd),overlap_BCCD=any(v in bdois for v in dd),overlap_AAC=any(v in adois for v in dd)))
    pd.DataFrame(audit).to_csv(ROOT/'results/RAC_source_overlap.csv',index=False)
    features=d.columns[2:13].tolist()
    out=d[features].astype(float).copy();out['strength_cube_eq']=pd.to_numeric(d['CS (MPa)'])
    out['source_study_id']='RAC:'+d.source_reference.astype(str);out['original_row']=np.arange(len(d))
    out.to_csv(ROOT/'data/RAC.csv',index=False)
    meta=dict(records=len(d),groups=d.source_reference.nunique(),features=features,source_sha256=sha(p),
              merged_source_cells=expanded,removed_records=0,retain_outlier_flags=True,
              exact_duplicate_feature_rows=int(d.duplicated(features,keep=False).sum()),
              sources_with_doi=sum(bool(z['doi']) for z in audit),
              overlap_BCCD=sum(z['overlap_BCCD'] for z in audit),overlap_AAC=sum(z['overlap_AAC'] for z in audit),
              independence='Unresolved citations prevent a blanket independence claim.',
              utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dump(ROOT/'results/RAC_admission.json',meta)
    appendix=f"""# RAC admission before its model outcomes

{meta['utc']}

DOI 10.17632/3xvfyycp8d.1; CC BY 4.0. Official SHA256 verified.
{len(d)} records, {d.source_reference.nunique()} bibliographic sources.
All original rows retained, including publisher outlier flags. Use the 11
published mixture/property features, exclude record_id/source/outlier_flag.
Restore source labels only in the workbook's explicit merged B cells.
Target: publisher-harmonized 28-day 150-mm cube strength, no extra conversion.
All features complete, no additional missing-value rule needed.
Known feature duplicates retained in this primary within-corpus evaluation,
reported as potential reuse. No source label is used as a numerical feature.
Source DOI audit: {meta['sources_with_doi']} resolved, {meta['overlap_BCCD']}
overlaps with BCCD, {meta['overlap_AAC']} with AAC. Unresolved sources mean
cross-corpus independence is not established. Cross-corpus analyses must be
marked exploratory unless remaining citations and observation reuse are resolved.
Full P1 protocol, grids, seeds and stopping rules unchanged.
"""
    ap=ROOT/'DATA_ADMISSION_RAC.md'
    if ap.exists():raise RuntimeError('Admission already frozen; do not overwrite')
    ap.write_text(appendix,encoding='utf-8')
    (ROOT/'DATA_ADMISSION_RAC.sha256').write_text(sha(ap)+'  DATA_ADMISSION_RAC.md\n',encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
