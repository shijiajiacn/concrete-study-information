from common import *
import shutil
records=[]
for p in sorted((ROOT/'results/cells').glob('*.npz')):
    # Only trusted, locally generated benchmark files; preserve originals.
    with np.load(p,allow_pickle=True) as v:payload={k:v[k] for k in v.files}
    if payload['group'].dtype.kind=='O':
        archive=ROOT/'results/benchmark_legacy_pickle'/p.name;archive.parent.mkdir(exist_ok=True)
        assert not archive.exists();shutil.copy2(p,archive)
        before=payload['group'].copy();payload['group']=payload['group'].astype(str);assert np.array_equal(before,payload['group'])
        tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(p)
        records.append(dict(file=p.name,original_sha256=sha(archive),canonical_sha256=sha(p),only_change='group object dtype to Unicode; numeric arrays unchanged'))
dump(ROOT/'results/benchmark_cache_canonicalization.json',records)
