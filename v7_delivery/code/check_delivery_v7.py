from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
inventory=json.loads((R/'input_preservation_baseline.json').read_text(encoding='utf-8'))['files']
bad=[]
for i,(name,expected) in enumerate(inventory.items()):
 p=R.parent/name
 if not p.exists() or sha(p)!=expected:bad.append(name)
 if (i+1)%5000==0:print('Protected inputs checked',i+1,flush=True)
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checked=len(inventory),mismatches=bad,passed=not bad)
(R/'input_preservation_final.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out),flush=True)
assert not bad
assert sha(R/'PREREG_v7.md')==(R/'PREREG_v7.sha256').read_text().split()[0]
for name in ['independent_matched_audit','independent_extension_summary_audit']:
 assert json.loads((R/'results'/f'{name}.json').read_text())['passed']
for name in ['matched_HGB_RF','matched_kNN_MERF','metadata','N4','N5','conversion','size']:
 d=json.loads((R/f'status_{name}.json').read_text());assert d['completed']==d['total'] and not d['errors']
print('Numerical completion, preregistration lock and independent audit flags verified.',flush=True)
