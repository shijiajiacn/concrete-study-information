from common import *
snap=json.loads((ROOT/'v4_preservation_snapshot.json').read_text(encoding='utf-8'));changed=[]
for name,h in snap.items():
    p=BASE/'v4_delivery'/name
    if not p.exists() or sha(p)!=h:changed.append(name)
assert lock()
admissions=[]
for p in ROOT.glob('DATA_ADMISSION_*.sha256'):
    note=p.with_suffix('.md');admissions.append(dict(file=note.name,passed=sha(note)==p.read_text().split()[0]))
dump(ROOT/'results/v4_preservation_audit.json',dict(utc=utc(),checked=len(snap),changed=changed,passed=not changed,prereg_hash=lock(),admissions=admissions))
assert not changed,changed
assert all(a['passed'] for a in admissions)
print('Preserved',len(snap),'original v4 files; prereg/admission hashes valid.',flush=True)
