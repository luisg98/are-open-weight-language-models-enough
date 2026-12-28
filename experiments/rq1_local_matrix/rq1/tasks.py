import ast
import contextlib
import io
import re
import sys
import random
import importlib.util
from functools import lru_cache
from .common import CACHE,HERE,read,rows,file_hash


def load_items(benchmark,split='test'):
    entry=read(CACHE/'datasets.manifest.json')['datasets'][benchmark][split]
    path=CACHE/entry['path']
    if file_hash(path)!=entry['sha256']:raise ValueError('Dataset hash mismatch')
    result=rows(path)
    if len(result)!=entry['count'] or len({x['item_id'] for x in result})!=len(result):raise ValueError('Dataset count/ID mismatch')
    return result


@lru_cache(None)
def mmlu_functions():
    path=CACHE/'upstream/mmlu_pro/evaluate_from_local.py'
    tree=ast.parse(path.read_text())
    names={'format_cot_example','extract_answer','extract_again','extract_final'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(tree.body)!=len(names):raise ValueError('Upstream MMLU function layout changed')
    env={'re':re,'choices':list('ABCDEFGHIJ')}
    exec(compile(tree,str(path),'exec'),env)
    return env


@lru_cache(None)
def gsm_config():
    import yaml
    return yaml.safe_load((CACHE/'upstream/lm_eval/lm_eval/tasks/gsm8k/gsm8k-cot.yaml').read_text())


def prompt(benchmark,item):
    if benchmark=='ifeval':return lambda _:item['prompt'],None,None
    if benchmark=='gsm8k':
        config=gsm_config();examples=config['fewshot_config']['samples']
        text='\n\n'.join('Q: '+r['question']+'\nA: '+r['target'] for r in examples)+'\n\nQ: '+item['question']+'\nA:'
        return lambda _:text,None,config['generation_kwargs']['until']
    if benchmark=='mmlu_pro':
        examples=[x for x in load_items(benchmark,'validation') if x['category']==item['category']][:5]
        if len(examples)!=5:raise ValueError('Expected five subject exemplars')
        def clean(x):return dict(x,options=[o for o in x['options'] if o!='N/A'])
        fn=mmlu_functions()['format_cot_example']
        text=(CACHE/'upstream/mmlu_pro/cot_prompt_lib/initial_prompt.txt').read_text().replace('{$}',item['category'])+'\n'
        text+=''.join(fn(clean(x),including_answer=True) for x in examples)+fn(clean(item),including_answer=False)
        return lambda _:text,None,None
    if benchmark.startswith('longbench_'):
        key='qasper' if benchmark.endswith('qasper') else 'multi_news'
        template=read(CACHE/'upstream/longbench/LongBench/config/dataset2prompt.json')[key]
        return lambda context:template.format(context=context,input=item.get('input','')),item['context'],None
    if benchmark=='humaneval_plus':
        text='Complete the Python function. Return only the completed Python code.\n\n'+item['prompt']
        return lambda _:text,None,None
    if benchmark=='ruler':return lambda _:item['input'],None,None
    raise ValueError(benchmark)


@lru_cache(None)
def longbench_metrics():
    p=CACHE/'upstream/longbench/LongBench/metrics.py'
    spec=importlib.util.spec_from_file_location('rq1_longbench_metrics',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def extract_code(raw):
    try:ast.parse(raw);return raw
    except SyntaxError:
        match=re.fullmatch(r'\s*```(?:python)?[ \t]*\r?\n(.*?)\r?\n```\s*',raw,re.S)
        return match.group(1) if match else raw


def score(benchmark,item,raw):
    if benchmark=='mmlu_pro':
        with contextlib.redirect_stdout(io.StringIO()):parsed=mmlu_functions()['extract_answer'](raw)
        valid=parsed in list('ABCDEFGHIJ')[:len([o for o in item['options'] if o!='N/A'])] if parsed else False
        return {'score':float(valid and parsed==item['answer']),'parsed_answer':parsed,'unparseable':not valid}
    if benchmark=='gsm8k':
        cfg=gsm_config()
        target=item['answer'].split('####')[-1].strip()
        def normalize(s):
            for pattern in cfg['metric_list'][0]['regexes_to_ignore']:s=re.sub(pattern,'',s)
            return s.lower().strip()
        match=re.search(cfg['filter_list'][0]['filter'][0]['regex_pattern'],raw)
        strict=match.group(1) if match else None
        matches=re.findall(cfg['filter_list'][1]['filter'][0]['regex_pattern'],raw)
        flex=next((x for x in matches[-1] if x),None) if matches else None
        return {'score':float(strict is not None and normalize(strict)==normalize(target)),
                'parsed_answer':strict,'flexible_extract':float(flex is not None and normalize(flex)==normalize(target))}
    if benchmark=='ifeval':
        sys.path.insert(0,str(CACHE/'upstream/ifeval'))
        import nltk
        nltk.data.path.insert(0,str(CACHE/'nltk_data'))
        from langdetect import DetectorFactory
        from instruction_following_eval import evaluation_lib as lib
        random.seed(42);DetectorFactory.seed=42
        inp=lib.InputExample(**{k:item[k] for k in ['key','instruction_id_list','prompt','kwargs']})
        strict=lib.test_instruction_following_strict(inp,{item['prompt']:raw})
        random.seed(42)
        loose=lib.test_instruction_following_loose(inp,{item['prompt']:raw})
        return {'score':float(strict.follow_all_instructions),'parsed_answer':None,
                'instruction_strict':strict.follow_instruction_list,'prompt_loose':float(loose.follow_all_instructions),
                'instruction_loose':loose.follow_instruction_list}
    if benchmark.startswith('longbench_'):
        fn=longbench_metrics().qa_f1_score if benchmark.endswith('qasper') else longbench_metrics().rouge_score
        return {'score':max(fn(raw,a) for a in item['answers']),'parsed_answer':raw}
    if benchmark=='ruler':
        # Both selected upstream task metrics are string_match_all, without per-item rounding.
        answers=item['outputs']
        return {'score':sum(a.lower() in raw.lower() for a in answers)/len(answers),'parsed_answer':raw}
    if benchmark=='humaneval_plus':
        from .sandbox import evaluate
        return evaluate(item,extract_code(raw))
    raise ValueError(benchmark)
