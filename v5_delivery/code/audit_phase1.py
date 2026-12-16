from common import *
import subprocess,importlib.metadata as md
versions={}
for package in ['numpy','pandas','scipy','scikit-learn','quadprog','gpboost','merf','threadpoolctl']:
    try:versions[package]=md.version(package)
    except Exception as ex:versions[package]=repr(ex)
dump(ROOT/'results/environment.json',dict(python=sys.version,executable=sys.executable,versions=versions,MERF_install='pip --target v5_delivery/.competitor_env --no-deps merf; successful PyPI wheel1.0 install2026-10-21',utc=utc()))
# CLI/subprocess smoke test reads an existing benchmark cache, no new fitting.
v=subprocess.run([sys.executable,str(ROOT/'code/run_cells.py'),'--cell',json.dumps(['BCCD',0,'study','HGB',0])],capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
assert v.returncode==0,(v.returncode,v.stdout,v.stderr)
assert json.loads(v.stdout.strip().splitlines()[-1])['cached']
dump(ROOT/'results/runner_smoke.json',dict(utc=utc(),passed=True,stdout=v.stdout))
files=[ROOT/'PREREG_v5.md',ROOT/'PREREG_v5_AMENDMENT.md',ROOT/'THEORY_v5.md',ROOT/'data_inventory_v5.csv',*list((ROOT/'code').glob('*.py')),*list((ROOT/'data').glob('*')),*list(ROOT.glob('DATA_ADMISSION_*'))]
dump(ROOT/'manifest_phase1_sha256.json',dict(utc=utc(),phase='protocol_theory_implementation_admissions',files={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}))
with (ROOT/'SESSION_LOG.md').open('a',encoding='utf-8') as log:
    log.write('\n'+utc()+' Phase1: theorem/zero-limit/GPBoost synthetic gates passed, five independent final-fit checks passed. SCM admitted1134rows110sources before modeling. AACclean466/31, RACclean881/74. FRC excluded227 primary target records; NFRC excluded9 resolved sources. Native per-cell isolation implemented without changing fitting algorithms. Background launcher PID is in launcher.pid; it waits for the full nested MERF benchmark before freezing the budget and starting production. All inferential endpoints remain pending.\n')
print(json.dumps(versions),flush=True)
