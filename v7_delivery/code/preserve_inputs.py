from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
old=json.loads((R.parent/'v6_delivery/input_preservation_baseline.json').read_text())['files']
files={};bad=[]
for i,(name,expected) in enumerate(old.items()):
 p=R.parent/name;actual=sha(p) if p.exists() else None
 if actual!=expected:bad.append(name)
 files[name]=actual
 if (i+1)%2000==0:print('Checked protected inputs',i+1,flush=True)
for folder in ['v6_delivery','claude_pilot_v7']:
 for p in (R.parent/folder).rglob('*'):
  if p.is_file():files[str(p.relative_to(R.parent))]=sha(p)
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,prior_inventory_mismatches=bad)
(R/'input_preservation_baseline.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(dict(files=len(files),mismatches=bad)),flush=True)
assert not bad
