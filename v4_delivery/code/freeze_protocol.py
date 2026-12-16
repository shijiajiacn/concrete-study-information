from pathlib import Path
import hashlib,json,datetime
R=Path(__file__).resolve().parents[1]
p=R/'PREREG.md'
h=hashlib.sha256(p.read_bytes()).hexdigest()
lock=R/'PREREG.sha256'
if lock.exists():
    assert lock.read_text().split()[0]==h,'Protocol changed after freeze'
else:
    lock.write_text(h+'  PREREG.md\n',encoding='utf-8')
    (R/'protocol_freeze.json').write_text(json.dumps({
        'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'sha256':h,'public_preregistration':False,
        'preexisting_v4_results':['AAC_missingness_audit.json (no model evaluation)']
    },indent=2),encoding='utf-8')
print(h)
