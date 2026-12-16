from common import *
import urllib.request,urllib.parse,re,unicodedata,difflib,concurrent.futures

def norm(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',str(s)).lower()))
def get(url):return json.load(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (source audit)'}),timeout=35))
def resolve(e):
    if e.get('doi'):return e
    cache=ROOT/'downloads/crossref';cache.mkdir(exist_ok=True)
    p=cache/(e['dataset']+'_'+hashlib.sha256(e['citation'].encode()).hexdigest()[:12]+'.json')
    try:
        if not p.exists():dump(p,get('https://api.crossref.org/works?'+urllib.parse.urlencode({'query.bibliographic':e['citation'],'rows':5})))
        matches=[]
        for m in json.loads(p.read_text(encoding='utf-8'))['message']['items']:
            title=' '.join(m.get('title',[]));sim=difflib.SequenceMatcher(None,norm(e['title']),norm(title)).ratio() if e['title'] else 0
            au=(m.get('author') or [{}])[0].get('family','');year=str((m.get('published',{}).get('date-parts') or [['']])[0][0])
            journal=' '.join(m.get('container-title',[]))
            author=norm(e['author'])==norm(au);sameyear=str(e['year'])==year
            # Exact journal text in supplied citation is required for the lower branch.
            journalmatch=bool(journal and norm(journal) in norm(e['citation']))
            if sim>=.9 or (sim>=.8 and author and sameyear and journalmatch):matches.append((sim,m['DOI'].lower(),title))
        matches.sort(reverse=True);e['v5_candidates']=json.dumps(matches)
        if matches and (len(matches)==1 or matches[0][0]>matches[1][0]+.01):e.update(doi=matches[0][1],match='v5 Crossref threshold',similarity=matches[0][0])
    except Exception as ex:e['v5_error']=repr(ex)
    return e

def main():
    lock();v4=BASE/'v4_delivery'
    old=pd.read_csv(v4/'results/provenance_resolved.csv',keep_default_na=False)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:entries=list(pool.map(resolve,old.to_dict('records')))
    bmeta=json.loads((v4/'results/BCCD_bibliographic_metadata.json').read_text(encoding='utf-8'))
    compare=entries+bmeta;pairs=[]
    for e in entries:
        e['v5_overlap']=False
        for b in compare:
            if e['dataset']==b['dataset']:continue
            exact=bool(e['doi'] and e['doi']==b.get('doi'))
            sim=difflib.SequenceMatcher(None,norm(e['title']),norm(b.get('title',''))).ratio() if e['title'] and b.get('title') else 0
            # Conservative exclusions do not turn uncertain translated titles into proven duplicates.
            fuzzy=sim>=.9 or (sim>=.8 and norm(e['author'])==norm(b.get('author','')) and str(e['year'])==str(b.get('year','')))
            if exact or fuzzy:
                e['v5_overlap']=True;pairs.append(dict(dataset=e['dataset'],source=e['source'],other_dataset=b['dataset'],other_doi=b.get('doi',''),similarity=sim,exact=exact))
    pd.DataFrame(entries).to_csv(ROOT/'results/provenance_v5.csv',index=False);dump(ROOT/'results/overlap_v5.json',pairs)
    for name in ['AAC','RAC']:
        d=pd.read_csv(v4/f'data/{"AAC_fixed" if name=="AAC" else name}.csv')
        accepted={e['source'] for e in entries if e['dataset']==name and e['doi'] and not e['v5_overlap']}
        ii=np.flatnonzero(d.source_study_id.astype(str).isin(accepted)).tolist();groups=d.iloc[ii].source_study_id.nunique()
        data=ROOT/f'data/{name}clean_rows.json';dump(data,ii)
        note=ROOT/f'DATA_ADMISSION_{name}clean.md'
        assert not note.exists()
        txt=f'''# {name} resolved-source subset admission

Frozen UTC {utc()} before this subset's model execution. Parent data and outcomes were already exposed in v4. These are not previously untouched data.

Rows {len(ii)}; source labels {groups}. Eligibility by size: {len(ii)>=300 and groups>=20}. Keep only a resolved DOI and no exact or conservatively flagged fuzzy cross-corpus bibliographic overlap. Source labels are supplied citations, never inferred from mixes. Detailed decisions: results/provenance_v5.csv; overlap candidates: results/overlap_v5.json. Lower Crossref threshold requires author/year/journal agreement; otherwise title similarity>=.90. Newly queried responses are retained in downloads/crossref.

Other corpora still have unresolved citations, so complete source independence cannot be proved. Treat this as a qualified resolved-source replication and do not call it a new untouched confirmation. Cross-corpus identical-observation reuse is not completely ruled out by DOI matching alone.

Feature/target/missing-data rules identical to v4. Source data SHA256 {sha(v4/f'data/{"AAC_fixed" if name=="AAC" else name}.csv')}. Selected zero-based row list SHA256 {sha(data)}. License CC BY4.0. Dataset DOI {'10.5281/zenodo.7805018' if name=='AAC' else '10.17632/3xvfyycp8d.1'}. v4 original download dates remain in its inventory; this is a filtered copy of those downloads, not a new download.
'''
        note.write_text(txt,encoding='utf-8');note.with_suffix('.sha256').write_text(sha(note)+'  '+note.name+'\n',encoding='utf-8')
        print(name,len(ii),groups,flush=True)
    inspections=[]
    for name,file in [('NFRC','NFRC_dataset.xlsx'),('SCM','SCM_SCM-based concrete.xlsx')]:
        path=ROOT/'downloads'/file;book=pd.ExcelFile(path)
        for sheet in book.sheet_names:
            frame=pd.read_excel(path,sheet_name=sheet)
            inspections.append(dict(dataset=name,sheet=sheet,shape=frame.shape,columns=list(map(str,frame.columns)),preview=frame.head(5).fillna('').astype(str).to_dict('records')))
    frc=pd.read_csv(ROOT/'downloads/FRC_frc_materials_master.csv')
    for kind,d in [('all',frc),('primary',frc[frc.provenance_flag=='primary'])]:
        valid=d[pd.to_numeric(d.compressive_strength_MPa,errors='coerce').notna()]
        inspections.append(dict(dataset='FRC',cohort=kind,rows=len(d),target_rows=len(valid),target_sources=valid.source_doi.nunique()))
    dump(ROOT/'results/candidate_inspection.json',inspections);print(json.dumps(inspections,ensure_ascii=True)[:12000],flush=True)
if __name__=='__main__':main()
