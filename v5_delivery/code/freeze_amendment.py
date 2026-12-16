from common import *
p=ROOT/'PREREG_v5_AMENDMENT.md';h=sha(p)
assert not (ROOT/'amendment_freeze.json').exists()
(ROOT/'PREREG_v5_AMENDMENT.sha256').write_text(h+'  '+p.name+'\n',encoding='utf-8')
dump(ROOT/'amendment_freeze.json',dict(utc=utc(),sha256=h,prereg_sha=lock()))
