"""Executed ONLY in an isolated container, never on the host."""
import sys,json
sys.path.insert(0,'/opt')
from evalplus.eval import untrusted_check,PASS
from evalplus.gen.util import trusted_exec

def main():
    payload=json.load(sys.stdin);item=payload['item'];code=payload['code'];result={}
    for kind in ['base','plus']:
        inputs=item[kind+'_input']
        expected,elapsed=trusted_exec(item['prompt']+item['canonical_solution'],inputs,item['entry_point'],record_time=True)
        status,details=untrusted_check('humaneval',code,inputs,item['entry_point'],expected,item['atol'],elapsed,fast_check=False)
        result[kind]=float(status==PASS)
        result[kind+'_status']=status
    result['plus_only']=result['plus']
    result['plus']=float(bool(result['base'] and result['plus_only']))
    print(json.dumps({'score':result['plus'],'parsed_answer':None,**result}))

if __name__=='__main__':main()
