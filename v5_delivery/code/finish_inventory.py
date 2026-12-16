from common import *
import difflib,urllib.request
v4=BASE/'v4_delivery';rows=[]
old=pd.read_csv(v4/'data_inventory.csv').fillna('')
for _,r in old.iterrows():
    if r.dataset in ['BCCD','AAC','RAC','UHPC','HVFA','IIT','NDT']:
        rows.append(dict(dataset=r.dataset,doi=r.doi,license=r.license,status='v4 context preserved: '+r.status,rows=r.rows,sources=r.groups,reason=r.reason))
quick=json.loads((ROOT/'results/candidate_quick_inspection.json').read_text(encoding='utf-8'))
downloads=json.loads((ROOT/'results/discovery_downloads.json').read_text(encoding='utf-8'))
source=json.loads((ROOT/'results/source_cell_inspection.json').read_text(encoding='utf-8'))
meta=json.loads((v4/'results/BCCD_bibliographic_metadata.json').read_text(encoding='utf-8'))+pd.read_csv(ROOT/'results/provenance_v5.csv',keep_default_na=False).to_dict('records')
nf=[s for s in source if s['dataset']=='NFRC'][0];pairs=[]
from audit_data import norm
for title in nf['labels']:
    for b in meta:
        sim=difflib.SequenceMatcher(None,norm(title),norm(b.get('title',''))).ratio() if b.get('title') else 0
        if sim>=.9:pairs.append(dict(title=title,other_dataset=b['dataset'],other_doi=b.get('doi',''),other_title=b.get('title',''),similarity=sim))
dump(ROOT/'results/NFRC_overlap_screen.json',pairs)
nflag=len({e['title'] for e in pairs});remain=22-nflag
reason=f'534 rows and22 supplied source labels in actual merged cells; {nflag} source labels conservatively flagged by title overlap with BCCD/AAC/RAC, leaving at most{remain} eligible sources, below20.'
if remain>=20:reason='534 rows /22 merged source labels; bibliographic resolution and overlap review not complete. Not admitted; not run, rather than rejected on an unverified size claim.'
frc=next(r for r in quick if r['dataset']=='FRC' and r['cohort']=='primary')
rows.extend([
dict(dataset='FRC',doi='10.17632/545xsxk8h7.1',license='CC BY4.0',status='excluded',rows=frc['rows'],sources=frc['sources'],reason='Only227 target-observed primary-experimental records. Review-tabulated and derived rows do not establish original independent experimental sources; do not count483 advertised rows as eligible.'),
dict(dataset='NFRC',doi='10.17632/7chtgrwkv3.1',license='CC BY4.0',status='excluded' if remain<20 else 'not_admitted_pending_provenance',rows=534,sources=remain,reason=reason)])
schema=json.loads((ROOT/'data/SCM_schema.json').read_text(encoding='utf-8'))
rows.append(dict(dataset='SCM',doi='10.17632/npwgdyy4np.1',license='CC BY4.0',status='admitted_new_external_with_residual_provenance_uncertainty',rows=schema['rows'],sources=schema['groups'],reason='Explicit workbook source merging; DOI/Crossref/fuzzy overlap screen; 28day cylinder MPa. Unresolved references in comparator corpora prevent complete overlap exclusion.'))
for name in ['AACclean','RACclean']:
    x,y,g=load(name);rows.append(dict(dataset=name,doi='10.5281/zenodo.7805018' if name=='AACclean' else '10.17632/3xvfyycp8d.1',license='CC BY4.0',status='admitted_resolved_subset_already_outcome_exposed',rows=len(y),sources=len(np.unique(g)),reason='No identified cross-corpus source overlap; residual unresolved-source uncertainty. Not untouched confirmation.'))
for r in rows:
    ds=[q for q in downloads if q['dataset']==r['dataset']];r['downloads']=json.dumps(ds,ensure_ascii=False)
    r['audit_utc']=utc()
    if ds:r['license_original_text']='CC BY 4.0';r['download_date_UTC']='2026-10-21'
pd.DataFrame(rows).to_csv(ROOT/'data_inventory_v5.csv',index=False)
for name in ['FRC','NFRC']:
    note=ROOT/f'DATA_ADMISSION_{name}.md';assert not note.exists()
    r=next(r for r in rows if r['dataset']==name)
    note.write_text(f"# {name} admission decision\n\nUTC {utc()}. Status {r['status']}. {r['reason']}\n\nDOI {r['doi']}. Publisher license original text: CC BY4.0. Downloaded2026-10-21. No models run. Raw SHA256 and URLs in results/discovery_downloads.json. Source-cell evidence in results/source_cell_inspection.json; target availability in results/candidate_quick_inspection.json.\n",encoding='utf-8')
    note.with_suffix('.sha256').write_text(sha(note)+'  '+note.name+'\n',encoding='utf-8')
print('NFRC upper bound sources',remain,'SCM',schema,flush=True)
