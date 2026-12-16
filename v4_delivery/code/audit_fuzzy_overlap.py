from audit_provenance_resume import *
import concurrent.futures
def fetch(identifier):
    directory=ROOT/'downloads/crossref_BCCD';directory.mkdir(exist_ok=True)
    p=directory/(hashlib.sha256(identifier.encode()).hexdigest()+'.json')
    try:
        if p.exists():v=json.loads(p.read_text(encoding='utf-8'))
        else:
            req=urllib.request.Request('https://api.crossref.org/works/'+urllib.parse.quote(identifier,safe=''),headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=25) as response:v=json.load(response)
            dump(p,v)
        m=v['message']
        return dict(doi=identifier,title=' '.join(m.get('title',[])),
                    author=(m.get('author') or [{}])[0].get('family',''),
                    year=str((m.get('published',{}).get('date-parts') or [['']])[0][0]),dataset='BCCD')
    except Exception as e:return dict(doi=identifier,error=repr(e),dataset='BCCD',title='',author='',year='')
def main():
    b=pd.read_csv(SRC/'downloads/BCCD.csv');ids=sorted({doi(v) for v in b.DOI.dropna()}-{''})
    with concurrent.futures.ThreadPoolExecutor(4) as pool:metadata=list(pool.map(fetch,ids))
    dump(ROOT/'results/BCCD_bibliographic_metadata.json',metadata)
    external=pd.read_csv(ROOT/'results/provenance_resolved.csv',keep_default_na=False)
    comparison=metadata+external.to_dict('records');pairs=[]
    for e in external.to_dict('records'):
        if e['doi']:continue
        for v in comparison:
            if v['dataset']==e['dataset']:continue
            author=norm(str(v.get('author','')))==norm(str(e['author']))
            year=str(v.get('year',''))==str(e['year'])
            similarity=difflib.SequenceMatcher(None,norm(e['title']),norm(v.get('title',''))).ratio() if e['title'] and v.get('title') else 0
            if author and year and similarity>=.8:
                pairs.append(dict(dataset=e['dataset'],source=e['source'],other_dataset=v['dataset'],other_doi=v.get('doi',''),
                                  similarity=similarity,status='potential overlap; manual review required'))
    dump(ROOT/'results/provenance_fuzzy_overlap.json',dict(bccd_dois=len(ids),metadata_available=sum(bool(v['title']) for v in metadata),
                                                         potential_matches=pairs,remaining_limit='Missing metadata and translated citations can conceal overlap.'))
    print('Fuzzy overlap audit finished',len(pairs))
if __name__=='__main__':main()
