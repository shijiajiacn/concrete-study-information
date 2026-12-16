"""Resumable completion hook for this authorized run, not a scheduled automation."""
from pathlib import Path
import sys,json,time,subprocess,datetime,traceback
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
STAGES=['matched_HGB_RF','matched_kNN_MERF','metadata','N5','conversion','N4','size']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def snapshot():
 out={}
 for s in STAGES:
  try:out[s]=read(R/f'status_{s}.json')
  except(FileNotFoundError,json.JSONDecodeError):out[s]={'phase':'not_available'}
 return out
def write(name,obj):
 p=R/name;t=p.with_suffix('.json.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def main():
 while True:
  stages=snapshot();finished=all(x.get('phase') in ['complete','finished_with_errors'] for x in stages.values());errors={k:v.get('errors') for k,v in stages.items() if v.get('errors')}
  write('status_overall.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase='running_numerical' if not finished else 'numerical_workers_finished',stages=stages,errors=errors,manuscript='pending; no v7 final manuscript exists',input_inventory_files=30937))
  if finished:break
  time.sleep(30)
 if errors:raise RuntimeError('Worker errors remain; no final completion claimed')
 for script in ['predict_size_only.py','summarize_matched.py','summarize_extensions.py','filtered_matched.py','verify_matched_independent.py','audit_summary_points.py','write_progress.py']:
  result=subprocess.run([sys.executable,'-X','utf8','-B',str(R/'code'/script)],cwd=R,capture_output=True,text=True,encoding='utf-8',errors='replace')
  (R/f'final_{script}.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
  if result.returncode:raise RuntimeError(script+' failed; inspect its log')
 write('status_overall.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase='numerical_outputs_complete_review_and_manuscript_pending',stages=snapshot(),errors={},manuscript='pending agent interpretation, complete independent audits, authoring and rendered page review; not a final deliverable'))
 print('Numerical outputs complete; manuscript and delivery checks remain.',flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  (R/'finalizer_error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
