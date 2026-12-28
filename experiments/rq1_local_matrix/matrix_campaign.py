"""Frozen speed-first RQ1 matrix; independent of archived v1/v2 campaigns."""
import fcntl,json,statistics,subprocess,time,sys,platform,importlib.metadata
from datetime import datetime,timezone
from pathlib import Path
from rq1.common import CACHE,HERE,REPORTS,atomic,append,read,digest,file_hash,api
from rq1.runtime import Runtime,URL,snapshot
from rq1.runner import verify_artifacts,recover
from rq1.tasks import load_items,prompt,score
from speed_screen import ROSTER,guard

MODELS=['lfm2_8b_a1b','lfm3_1_7b','amalia9b','qwen35_4b_inst','phi4_mini','gemma4_e4b','ministral3_3b','gemma4_26b_a4b','qwen35_9b_inst','llama31_8b','gptoss_20b']
ADDITIONAL_MODELS={'amalia9b':'hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M'}
BENCHES=['humaneval_plus','gsm8k','longbench_qasper','longbench_multinews','ifeval']
STATE=REPORTS/'matrix_progress.json'

def now():return datetime.now(timezone.utc).isoformat()

def selected(b):
    items=load_items(b)
    if b=='gsm8k':
        ids=read(HERE/'budget_selection.json')[b]['item_ids']; assert len(ids)==300
        byid={x['item_id']:x for x in items};items=[byid[i] for i in ids]
    assert len(items)=={'humaneval_plus':164,'gsm8k':300,'longbench_qasper':200,'longbench_multinews':200,'ifeval':541}[b]
    return items

def publish(s):
    s['updated_at']=now();atomic(STATE,s)

def aggregate(c,records):
    scored=[r for r in records if r.get('score') is not None]
    times=[r['latency_seconds'] for r in records if r.get('latency_seconds') is not None]
    c.update(completed=len(records),score_percent=100*statistics.mean(r['score'] for r in scored) if scored else None,mean_latency_seconds=statistics.mean(times) if times else None,capped=sum(r.get('terminal',{}).get('done_reason')=='length' for r in records),backend_errors=sum(r.get('generation_status')!='ok' for r in records))

def main():
    guard();verify_artifacts()
    parent_protocol_file=REPORTS/'matrix_parent_v2_protocol_20261125.json'
    parent_progress_file=REPORTS/'matrix_parent_v2_progress_20261125.json'
    if parent_protocol_file.exists() and parent_progress_file.exists():
        baseline_protocol=read(parent_protocol_file);baseline_progress=read(parent_progress_file)
    else:
        baseline_protocol=read(REPORTS/'matrix_protocol.json');baseline_progress=read(REPORTS/'matrix_progress.json')
        if baseline_protocol.get('name')!='rq1-matrix-model-expansion-v2' or baseline_progress.get('status')!='complete' or baseline_progress.get('protocol_sha256')!=baseline_protocol.get('protocol_sha256'):
            raise RuntimeError('Expected complete 10-model parent matrix before AMALIA extension')
        atomic(parent_protocol_file,baseline_protocol);atomic(parent_progress_file,baseline_progress)
    validation=read(REPORTS/'scorer_validation.json')
    if not validation['passed']:raise RuntimeError('Scorers not validated')
    for filename in ['rq1/tasks.py','rq1/sandbox.py','sandbox/evaluate_one.py']:
        if validation['implementation_sha256'][filename]!=file_hash(HERE/filename):raise RuntimeError('Scorer changed since validation')
    if validation['sandbox_image_id']!=read(CACHE/'sandbox.lock.json')['image_id']:raise RuntimeError('Sandbox image not validated')
    tags={x['name']:x for x in api(URL+'/api/tags')['models']};roster=dict(ROSTER);roster.update(ADDITIONAL_MODELS)
    models={m:{'id':m,'tag':roster[m],'digest':tags[roster[m]]['digest']} for m in MODELS}
    inherited_models=set(baseline_protocol['models'])
    if not inherited_models.issubset(MODELS):raise RuntimeError('Parent protocol contains models outside the expanded roster')
    screen_results=read(REPORTS/'speed_screen_results.json')
    conditional_ids={'inkling2mini_26b','gemma4_26b_a4b'}
    conditional_models={}
    for mid in conditional_ids:
        result=screen_results['models'].get(mid,{'decision':'not_measured'})
        decision=result.get('decision','not_measured')
        conditional_models[mid]=f"{decision}; median {result.get('median_decode_tokens_per_second')} tokens/s; p95 {result.get('p95_total_seconds')} s"
        if (mid in MODELS)!=(decision=='pass'):
            raise RuntimeError('Conditional model roster disagrees with frozen speed gate: '+mid)
    for m in inherited_models:
        if baseline_protocol['models'].get(m)!=models[m] or baseline_protocol['identities'].get(m)!=snapshot(models[m]):
            raise RuntimeError('Cannot inherit baseline: model/runtime identity changed for '+m)
    items={b:selected(b) for b in BENCHES}
    if any((baseline_protocol[k]!=v) for k,v in [('context',8192),('cap',2048),('temperature',0),('seed',42)]):
        raise RuntimeError('Cannot inherit baseline: benchmark generation conditions changed')
    for b,a in items.items():
        if baseline_protocol['items'][b]['sha256']!=digest(a):raise RuntimeError('Cannot inherit baseline: item selection changed for '+b)
    for f in ['rq1/worker.py','rq1/tasks.py','rq1/common.py','rq1/runner.py','rq1/sandbox.py','sandbox/evaluate_one.py']:
        if baseline_protocol['code'][f]!=file_hash(HERE/f):raise RuntimeError('Cannot inherit baseline: benchmark implementation changed in '+f)
    codefiles=['matrix_campaign.py','speed_screen.py','rq1/speed_runtime.py','rq1/worker.py','rq1/tasks.py','rq1/common.py','rq1/runner.py','rq1/sandbox.py','sandbox/evaluate_one.py','requirements.lock','sandbox/requirements.lock']
    protocol={'name':'rq1-matrix-model-expansion-v3-amalia','parent_protocol_sha256':baseline_protocol['protocol_sha256'],'selection_sha256':digest({'inherited_models':sorted(inherited_models),'added_models':ADDITIONAL_MODELS}),'speed_screen_protocol_sha256':screen_results['protocol_sha256'],'speed_screen_results_sha256':file_hash(REPORTS/'speed_screen_results.json'),'speed_screen_evidence_sha256':file_hash(REPORTS/'model_speed_screen_20261123.json'),'runtime_diagnostics_sha256':file_hash(REPORTS/'model_expansion_events_20261123.jsonl'),'inherited_models':sorted(inherited_models),'models':models,'identities':{m:snapshot(v) for m,v in models.items()},'datasets_sha256':digest(read(CACHE/'datasets.manifest.json')),'items':{b:{'ids':[i['item_id'] for i in a],'sha256':digest(a)} for b,a in items.items()},'code':{p:file_hash(HERE/p) for p in codefiles},'context':8192,'cap':2048,'temperature':0,'seed':42,'thinking':'low for gptoss; false otherwise','max_active_seconds':120*3600,'sandbox':read(CACHE/'sandbox.lock.json'),'python':platform.python_version(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
    key=digest(protocol);directory=CACHE/'matrix'/key;directory.mkdir(parents=True,exist_ok=True)
    atomic(directory/'protocol.json',protocol);atomic(REPORTS/'matrix_protocol.json',dict(protocol,protocol_sha256=key))
    for f in codefiles:
        dest=directory/'implementation'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((HERE/f).read_bytes())
    cells={m+'/'+b:{'status':'pending','completed':0,'total':len(items[b])} for m in MODELS for b in BENCHES}
    for m in inherited_models:
        for b in BENCHES:
            old=baseline_progress['cells'][m+'/'+b]
            if old['status']!='complete' or old['completed']!=old['total']:
                raise RuntimeError('Cannot inherit incomplete baseline cell: '+m+'/'+b)
            cells[m+'/'+b]=dict(old,inherited_from=baseline_protocol['protocol_sha256'])
    s={'status':'running','protocol_sha256':key,'current':None,'phase':'preflight','inherited_from':baseline_protocol['protocol_sha256'],'conditional_models':conditional_models,'screened_models':{},'cells':cells}
    clock=directory/'active_clock.json';previous=read(clock)['seconds'] if clock.exists() else 0;start=time.monotonic()
    def tick():
        elapsed=previous+time.monotonic()-start;atomic(clock,{'seconds':elapsed})
        if elapsed>120*3600-1200:raise RuntimeError('Active execution budget reached; partial results preserved')
    with (CACHE/'inference.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rt=None
        try:
            # Restore all cell summaries before publishing a resumed campaign.
            for name,c in s['cells'].items():
                f=directory/(name.replace('/','__')+'.jsonl')
                if c.get('inherited_from') and not f.exists():continue
                records=recover(f);aggregate(c,records)
                if len(records)==c['total']:c['status']='complete'
            publish(s)
            for m in MODELS:
                if all(s['cells'][m+'/'+b]['status']=='complete' for b in BENCHES):continue
                guard();rt=Runtime(models[m],8192)
                if rt.identity!=protocol['identities'][m]:raise RuntimeError('Model identity changed')
                rt.load()
                for b in BENCHES:
                    name=m+'/'+b;c=s['cells'][name]
                    if c['status']=='complete':continue
                    s.update(current=name,phase='generation');c['status']='running';publish(s)
                    journal=directory/(name.replace('/','__')+'.jsonl');records=recover(journal);done={r['item_id'] for r in records}
                    if not done<=set(protocol['items'][b]['ids']):raise RuntimeError('Unexpected journal item')
                    for item in items[b]:
                        if item['item_id'] in done:continue
                        guard();tick();s.update(phase='generation',current_item=item['item_id']);publish(s)
                        render,context,stop=prompt(b,item);rendered,count,removed=rt.fit(render,context,2048)
                        if rendered is None:raise RuntimeError('Prompt cannot fit without changing task')
                        result=rt.generate(rendered,2048,stop)
                        atomic(directory/'last_attempt.json',{'cell':name,'item_id':item['item_id'],'rendered_prompt':rendered,'result':result})
                        if result['generation_status']!='ok':raise RuntimeError('Generation failed: '+str(result.get('error')))
                        if result['terminal'].get('prompt_eval_count')!=count:raise RuntimeError('Native prompt token count mismatch')
                        guard();s['phase']='scoring';publish(s)
                        scored=score(b,item,result['raw_response'])
                        row=dict(result,**scored,item_id=item['item_id'],protocol_sha256=key,input_tokens=count,context_removed_chars=removed,original_input_tokens=rt.original_prompt_tokens,timestamp=now(),rendered_prompt_sha256=digest(rendered),max_output_tokens=2048)
                        append(journal,row);records.append(row);done.add(item['item_id']);aggregate(c,records);tick();publish(s)
                        print(name,len(records),'/',len(items[b]),row['score'],flush=True)
                    c['status']='complete';publish(s)
                rt.unload();rt=None
            s.update(status='complete',phase='finished',current=None);publish(s)
        except BaseException as exc:
            s.update(status='stopped',error=f'{type(exc).__name__}: {exc}');publish(s);raise
        finally:
            if rt is not None:rt.unload()
            tick()

if __name__=='__main__':main()
