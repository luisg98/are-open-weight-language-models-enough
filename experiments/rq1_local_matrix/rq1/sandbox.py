import json,subprocess,tempfile,shutil,uuid
from pathlib import Path
from .common import HERE,CACHE,REPORTS,atomic,read,file_hash,disk_check


def build():
    disk_check(512*1024**2)
    from .runner import verify_artifacts
    verify_artifacts()
    base_ref=read(CACHE/'sandbox.lock.json')['base_digest'] if (CACHE/'sandbox.lock.json').exists() else 'python:3.12-slim'
    subprocess.run(['docker','pull',base_ref],check=True)
    base=json.loads(subprocess.check_output(['docker','image','inspect',base_ref]))[0]['RepoDigests'][0]
    context=CACHE/'sandbox_build';context.mkdir(exist_ok=True)
    shutil.copytree(CACHE/'upstream/evalplus/evalplus',context/'evalplus',dirs_exist_ok=True)
    shutil.copy(HERE/'sandbox/evaluate_one.py',context/'evaluate_one.py')
    shutil.copy(HERE/'sandbox/requirements.lock',context/'requirements.lock')
    (context/'Dockerfile').write_text(f'FROM {base}\nRUN pip install --no-cache-dir --require-hashes -r /dev/null\nCOPY requirements.lock /opt/requirements.lock\nRUN pip install --no-cache-dir --require-hashes -r /opt/requirements.lock\nCOPY evalplus /opt/evalplus\nCOPY evaluate_one.py /opt/evaluate_one.py\nUSER 65534:65534\nWORKDIR /tmp\nENTRYPOINT ["python", "-I", "/opt/evaluate_one.py"]\n')
    subprocess.run(['docker','build','-t','rq1-evalplus:v1',str(context)],check=True)
    image=json.loads(subprocess.check_output(['docker','image','inspect','rq1-evalplus:v1']))[0]['Id']
    lock={'image_id':image,'base_digest':base,'worker_sha256':file_hash(HERE/'sandbox/evaluate_one.py'),'requirements_sha256':file_hash(HERE/'sandbox/requirements.lock')}
    atomic(CACHE/'sandbox.lock.json',lock);atomic(REPORTS/'sandbox.lock.json',lock)
    return lock


def command(image,name):
    return ['docker','run','--rm','-i','--name',name,'--network','none','--read-only','--cap-drop','ALL',
            '--security-opt','no-new-privileges','--memory','2g','--cpus','1','--pids-limit','128',
            '--user','65534:65534','--tmpfs','/tmp:rw,noexec,nosuid,size=256m','--env','HOME=/tmp',image]


def evaluate(item,code):
    lock=read(CACHE/'sandbox.lock.json')
    if lock['worker_sha256']!=file_hash(HERE/'sandbox/evaluate_one.py') or lock['requirements_sha256']!=file_hash(HERE/'sandbox/requirements.lock'):raise RuntimeError('Sandbox worker changed; rebuild/revalidate')
    validated=read(REPORTS/'sandbox_validation.json')
    if not validated['passed'] or validated['image_id']!=lock['image_id']:raise RuntimeError('Sandbox not validated')
    name='rq1-'+uuid.uuid4().hex
    try:
        p=subprocess.run(command(lock['image_id'],name),input=json.dumps({'item':item,'code':code}),capture_output=True,text=True,timeout=600)
        if p.returncode:raise RuntimeError('Sandbox scorer failed: '+p.stderr[-2000:])
        return json.loads(p.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {'score':0.,'parsed_answer':None,'base':0.,'plus':0.,'local_watchdog_timeout':True}
    finally:
        subprocess.run(['docker','rm','-f',name],capture_output=True)


def validate():
    lock=read(CACHE/'sandbox.lock.json');name='rq1-isolation-'+uuid.uuid4().hex
    cmd=command(lock['image_id'],name)
    cmd[-1:-1]=['--entrypoint','python']
    probe='import os,socket,json; print(json.dumps({"uid":os.getuid(),"route":open("/proc/net/route").read(),"workspace":os.path.exists("/Users"),"caps":next(x for x in open("/proc/self/status") if x.startswith("CapEff"))}));\ntry: open("/opt/write_probe","w"); raise RuntimeError("writable root")\nexcept PermissionError: pass\nexcept OSError as e: assert e.errno==30'
    p=subprocess.run(cmd+['-I','-c',probe],capture_output=True,text=True,timeout=30,check=True)
    result=json.loads(p.stdout.splitlines()[0]);assert result['uid']!=0 and not result['workspace'] and len(result['route'].splitlines())==1
    assert int(result['caps'].split(':')[1].strip(),16)==0
    atomic(REPORTS/'sandbox_validation.json',{'passed':True,'image_id':lock['image_id'],'checks':result})
    return result
