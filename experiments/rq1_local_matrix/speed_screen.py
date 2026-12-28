"""Resumable operational screen; separate from quality benchmarks and their locks.
Run with the suite venv, on AC: python speed_screen.py [--models id ...].
Models must already be installed. Missing/unsupported candidates stay unmeasured.
"""
import argparse
import fcntl
import math
import statistics
import subprocess
from pathlib import Path
from rq1.common import CACHE, HERE, REPORTS, api, append, atomic, digest, disk_check, file_hash, read, rows
from rq1.runtime import Runtime, URL

ROSTER = [
    ('lfm2_8b_a1b', 'hf.co/LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M'),
    ('lfm3_1_7b', 'lfm3:1.7b-q4_K_M'),
    ('llama31_8b', 'llama3.1:8b-instruct-q4_K_M'),
    ('qwen3_4b_inst', 'hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M'),
    ('qwen35_4b_inst', 'qwen3.5:4b-q4_K_M'),
    ('qwen35_9b_inst', 'qwen3.5:9b-q4_K_M'),
    ('gptoss_20b', 'gpt-oss:20b'),
    ('gemma4_e4b', 'gemma4:e4b-it-q4_K_M'),
    ('gemma4_26b_a4b', 'gemma4:26b-a4b-it-q4_K_M'),
    ('inkling2mini_26b', 'hf.co/ggml-org/Inkling-2-Mini-GGUF:IQ4_NL'),
    ('ministral3_3b', 'hf.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M'),
    ('phi4_mini', 'phi4-mini:3.8b-q4_K_M'),
    ('lfm25_26b', 'LiquidAI/lfm2.5-2.6b:q4_k_m'),
]
TASKS = {
    'summary': 'Summarize the operational situation in 80 to 100 words. Mention delays and the next action. Do not list every record.',
    'extract': 'Return only a JSON object with keys first_record, last_record and delayed_records. Give record IDs for the first two and the count for the last.',
    'plan': 'Write a practical three-step plan for handling the delayed records. Use 80 to 100 words in total.',
}

def cases():
    out = []
    for repeat in range(2):
        for tier, count in [('short', 30), ('long', 120)]:
            document = '\n'.join(f'Record {i:03d}: warehouse Lisbon; shipment of {10+i} units; status {"delayed" if i%5==0 else "ready"}; next review Monday; owner team {i%3+1}.' for i in range(1,count+1))
            for task, instruction in TASKS.items():
                key = f'{repeat}:{tier}:{task}'
                # Distinct prefix limits reuse of long prompt caches across trials.
                prompt = f'Trial identifier {key}.\n{instruction}\nUse only these records:\n{document}'
                out.append({'item_id':key, 'tier':tier, 'task':task, 'repeat':repeat, 'prompt':prompt})
    return out

def guard():
    disk_check()
    power = subprocess.check_output(['pmset', '-g', 'batt'], text=True)
    if 'AC Power' not in power:
        raise RuntimeError('AC power required: speed screen paused')
    return power

def percentile95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None

def summarize(records):
    valid = [r for r in records if r.get('valid')]
    rates = [r['decode_tokens_per_second'] for r in valid]
    latencies = [r['latency_seconds'] for r in valid]
    complete = len(records) == len(cases()) and len(valid) == len(records)
    visible = all(r.get('raw_response','').strip() for r in valid)
    uncapped = all(r.get('terminal',{}).get('done_reason') != 'length' for r in valid)
    median = statistics.median(rates) if rates else None
    p95 = percentile95(latencies)
    return {'requests':len(records), 'valid_requests':len(valid),
            'median_decode_tokens_per_second':median, 'p95_total_seconds':p95,
            'median_first_visible_seconds':statistics.median([r['ttft_seconds'] for r in valid if r.get('ttft_seconds') is not None]) if any(r.get('ttft_seconds') is not None for r in valid) else None,
            'all_responses_visible':visible if complete else None,
            'all_responses_uncapped':uncapped if complete else None,
            'decision': ('pass' if median >= 20 and p95 <= 30 and visible and uncapped else 'fail_this_configuration') if complete else 'incomplete_or_invalid',
            'tiers':{tier:{'p95_total_seconds':percentile95([r['latency_seconds'] for r in valid if r['tier']==tier]), 'input_tokens':[r['input_tokens'] for r in valid if r['tier']==tier]} for tier in ['short','long']}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=[m[0] for m in ROSTER])
    parser.add_argument('--prepare-only', action='store_true')
    args=parser.parse_args()
    protocol={'schema_version':1, 'purpose':'Operational screening only, not quality benchmark scores',
              'environment':{'hardware':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(), 'memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True)), 'macos':subprocess.check_output(['sw_vers','-productVersion'],text=True).strip(), 'ollama_version':api(URL+'/api/version')['version']},
              'roster':ROSTER, 'cases':cases(), 'context':8192, 'output_cap':2048,
              'temperature':0, 'seed':42, 'reasoning':'Native Ollama renderer; think=low for gpt-oss and think=false for all other screened candidates. Any reasoning returned by the runtime remains included in measured latency and generated-token throughput. Empty or capped responses cannot pass.',
              'gate':{'median_decode_tokens_per_second_min':20, 'p95_total_seconds_max':30, 'require_complete_visible_uncapped':True},
              'caveats':['Only 12 requests: empirical nearest-rank p95 is the maximum, not a precise tail estimate.', 'Identical text across models; exact native input token counts differ.', 'Warm residency with distinct prompt prefixes; first model load reported separately.', 'Operational eligibility does not establish answer correctness.', 'GPU residency is reported from Ollama, not assumed to equal total system RAM.'],
              'code':{name:file_hash(HERE/name) for name in ['speed_screen.py','rq1/speed_runtime.py','rq1/worker.py','rq1/common.py','plan.json']}}
    protocol_id=digest(protocol)
    directory=CACHE/'speed_screen'/protocol_id
    directory.mkdir(parents=True,exist_ok=True)
    atomic(directory/'protocol.json',protocol)
    atomic(REPORTS/'speed_screen_protocol.json',dict(protocol,protocol_sha256=protocol_id))
    tags={m['name']:m for m in api(URL+'/api/tags')['models']}
    selected=[(mid,tag) for mid,tag in ROSTER if not args.models or mid in args.models]
    if args.prepare_only:
        print({'protocol':protocol_id,'installed':[mid for mid,tag in selected if tag in tags], 'missing':[tag for mid,tag in selected if tag not in tags]})
        return
    guard()
    with (CACHE/'inference.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for mid,tag in selected:
            guard()
            if tag not in tags:
                append(directory/'events.jsonl',{'model_id':mid,'status':'missing','tag':tag})
                continue
            model={'id':mid,'tag':tag,'digest':tags[tag]['digest']}
            journal=directory/(mid+'.jsonl')
            records=rows(journal) if journal.exists() else []
            if any(r['model_digest']!=model['digest'] for r in records):
                raise RuntimeError('Model changed during screen: '+mid)
            done={r['item_id'] for r in records}
            if len(done)!=len(records):raise RuntimeError('Duplicate screening trial')
            if len(done)==len(cases()):continue
            rt=None
            try:
                rt=Runtime(model,8192)
                identity_path=directory/(mid+'_identity.json')
                if identity_path.exists() and read(identity_path)!=rt.identity:
                    raise RuntimeError('Runtime/template identity changed: '+mid)
                atomic(identity_path,rt.identity)
                rt.load()
                guard()
                warm=rt.generate(rt.render('Reply with the single word Ready.'),32)
                if warm['generation_status']!='ok':raise RuntimeError('Warmup failed: '+str(warm.get('error')))
                append(directory/'events.jsonl',{'model_id':mid,'status':'loaded','load_seconds':rt.load_seconds,'warmup':warm})
                for case in cases():
                    if case['item_id'] in done:continue
                    guard()
                    rendered=rt.render(case['prompt']); count=len(rt.tokenize(rendered))
                    if count+2048+32>8192:raise RuntimeError('Screen prompt exceeds context; no truncation allowed')
                    result=rt.generate(rendered,2048)
                    power=subprocess.check_output(['pmset','-g','batt'],text=True)
                    terminal=result['terminal']; duration=terminal.get('eval_duration',0)
                    rate=terminal.get('eval_count',0)*1e9/duration if duration else None
                    gpu_bytes=sum(m.get('size_vram',0) for m in result['telemetry']['running_after'].get('models',[]))
                    valid=result['generation_status']=='ok' and terminal.get('prompt_eval_count')==count and rate is not None and 'AC Power' in power and gpu_bytes>0
                    row=dict(result,**{k:v for k,v in case.items() if k!='prompt'},model_digest=model['digest'],input_tokens=count,decode_tokens_per_second=rate,valid=valid,power_after=power,gpu_resident_bytes=gpu_bytes)
                    append(journal,row);records.append(row)
                    atomic(directory/(mid+'_summary.json'),summarize(records))
                    print(mid,case['item_id'],round(result['latency_seconds'],2),rate,valid,flush=True)
                    if not valid:raise RuntimeError('Invalid trial; see raw journal')
                atomic(directory/(mid+'_summary.json'),summarize(records))
            except Exception as exc:
                append(directory/'events.jsonl',{'model_id':mid,'status':'error','error':f'{type(exc).__name__}: {exc}'})
                print(mid,str(exc),flush=True)
                guard()  # Power/disk loss stops the entire screen.
            finally:
                if rt is not None:rt.unload()
    summary={mid:read(directory/(mid+'_summary.json')) if (directory/(mid+'_summary.json')).exists() else {'decision':'not_measured'} for mid,_ in ROSTER}
    atomic(REPORTS/'speed_screen_results.json',{'protocol_sha256':protocol_id,'raw_directory':str(directory),'models':summary})

if __name__=='__main__':main()
