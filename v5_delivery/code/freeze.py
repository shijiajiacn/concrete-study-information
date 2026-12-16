from pathlib import Path
import hashlib, json, datetime
R=Path(__file__).resolve().parents[1]
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    assert not (R/'PREREG_v5.sha256').exists(), 'Already frozen'
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    h=digest(R/'PREREG_v5.md')
    (R/'PREREG_v5.sha256').write_text(h+'  PREREG_v5.md\n',encoding='utf-8')
    v4=R.parent/'v4_delivery'
    snap={str(p.relative_to(v4)):digest(p) for p in v4.rglob('*') if p.is_file()}
    (R/'v4_preservation_snapshot.json').write_text(json.dumps(snap,indent=2),encoding='utf-8')
    (R/'protocol_freeze.json').write_text(json.dumps(dict(utc=stamp,sha256=h,v4_files=len(snap)),indent=2),encoding='utf-8')
    (R/'SESSION_LOG.md').write_text('# v5 execution log\n\n'+stamp+' Frozen local preregistration before implementation checks or new model runs. v4 snapshot captured.\n',encoding='utf-8')
    print(stamp,h,len(snap))
