"""Laptop matrix with AMALIA 9B as the eleventh configuration, from archived responses.

Reuses every function of analyze_matrix.py, with its seeds and metric definitions, and checks the
hashes of both archives and of every member. No model is run.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('rq1_deep_original',HERE/'analyze_matrix.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
DAY='20261126'
ARCHIVE=a.REPORTS/f'rq1_amalia_raw_predictions_{DAY}.tar.gz'
MANIFEST=ARCHIVE.with_name(ARCHIVE.name.replace('.tar.gz','.sha256.json'))
OUT=a.REPORTS/'matrix_analysis_amalia.json'
TEN_MODELS=a.REPORTS/'matrix_analysis_10models.json'
BASE_MODELS=list(a.MODELS)
LABELS={'humaneval_plus':'HumanEval+','gsm8k':'GSM8K strict','longbench_qasper':'Qasper F1',
        'longbench_multinews':'MultiNews ROUGE-L','ifeval':'IFEval prompt-strict'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(path, manifest_path):
    manifest=json.loads(manifest_path.read_text())
    assert sha(path)==manifest['archive_sha256'],f'Archive hash mismatch: {path}'
    expected={r['path']:r for r in manifest['included_files']}
    with tarfile.open(path,'r:gz') as tar:
        members=[m for m in tar if m.isfile()]
        assert len(members)==len(expected) and {m.name for m in members}==set(expected)
        for member in members:
            raw=tar.extractfile(member).read();e=expected[member.name]
            assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'],member.name
    return manifest


def member_json(path,name):
    with tarfile.open(path,'r:gz') as tar:return json.load(tar.extractfile(name))


def pca_details(cells,models,gsm,robust):
    x=np.array([[100*a.scores(cells,m,b).mean() for b in a.BENCHES] for m in models])
    if robust:x[:,1]=[gsm['models'][m]['robust_reimplementation'] for m in models]
    z=(x-x.mean(0))/x.std(0)
    w,v=np.linalg.eigh(np.cov(z.T));order=np.argsort(w)[::-1];w=w[order];v=v[:,order]
    return w/w.sum(),v


def average_ranks(x):
    values=np.asarray(x);order=np.argsort(values);ranks=np.empty(len(values),float)
    for v in np.unique(values):
        positions=np.where(values[order]==v)[0];ranks[order[positions]]=float(positions.mean())
    return ranks


def extension(cells,result,old,gsm,retry,params):
    comparison={}
    for name,robust in [('strict_gsm8k',False),('robust_gsm8k',True)]:
        before,v0=pca_details(cells,BASE_MODELS,gsm,robust)
        after,v1=pca_details(cells,a.MODELS,gsm,robust)
        assert np.allclose(before,old['structure']['variants'][name]['pc_variance_share'])
        assert np.allclose(after,result['structure']['variants'][name]['pc_variance_share'])
        for j in range(5):
            if np.dot(v0[:,j],v1[:,j])<0:v1[:,j]*=-1
        comparison[name]={'before_variance_share':before.tolist(),'after_variance_share':after.tolist(),
            'change_pp':(100*(after-before)).tolist(),
            'components_for_80pct_before':int(np.searchsorted(before.cumsum(),.8)+1),
            'components_for_80pct_after':int(np.searchsorted(after.cumsum(),.8)+1),
            'eigenvector_cosine_similarity':[float(np.dot(v0[:,j],v1[:,j])) for j in range(5)],
            'before_eigenvectors_by_benchmark':dict(zip(a.BENCHES,v0.tolist())),
            'after_sign_aligned_eigenvectors_by_benchmark':dict(zip(a.BENCHES,v1.tolist()))}
    ranks={};peers={}
    for b in a.BENCHES:
        means={m:float(a.scores(cells,m,b).mean()) for m in a.MODELS}
        value=means['amalia9b']
        ranks[b]={'rank':1+sum(v>value+1e-12 for v in means.values()),'of':11,
            'tied_models':[m for m,v in means.items() if abs(v-value)<1e-12], 'score':100*value}
        peers[b]={}
        for peer in ('qwen35_9b_inst','gemma4_e4b'):
            test=next(r for r in result['pairwise'][b]['comparisons'] if {r['better'],r['worse']}=={'amalia9b',peer})
            peers[b][peer]={'delta_amalia_minus_peer_pp':100*(value-means[peer]),'p_holm':test['p_holm'],
                            'significant':test['significant'],'test':test['test']}
    # Keep the legacy correlation output for schema/algorithm parity, but expose tie handling.
    tie_aware={}
    for name,robust in [('strict_gsm8k',False),('robust_gsm8k',True)]:
        x=np.array([[100*a.scores(cells,m,b).mean() for b in a.BENCHES] for m in a.MODELS])
        if robust:x[:,1]=[gsm['models'][m]['robust_reimplementation'] for m in a.MODELS]
        corr=np.corrcoef(np.array([average_ranks(x[:,i]) for i in range(5)]))
        tie_aware[name]=dict(zip(a.BENCHES,[dict(zip(a.BENCHES,map(float,row))) for row in corr]))
    recs=cells['amalia9b','ifeval'];ok=[r for r in recs if r['status']=='ok']
    return {'amalia_rank':ranks,'peer_comparisons':peers,'pca_before_after':comparison,
        'parameter_provenance':params,'tie_aware_spearman_sensitivity':tie_aware,
        'retry':{'item_id':retry['item_id'],'retry_status':retry['retry_result']['generation_status'],
            'error':retry['retry_result'].get('error'),'conclusion':retry['conclusion'],
            'primary_ifeval_score':100*float(np.mean([r['score'] for r in recs])),
            'completed_response_only_ifeval_score':100*float(np.mean([r['score'] for r in ok])),
            'completed_response_only_denominator':len(ok),
            'max_primary_change_if_failed_item_passed_pp':100/len(recs)},
        'limitations':['English external capability tasks are not direct measures of PT-PT quality or gains from RQ4 fine-tuning.',
            'PCA uses only 11 selected model configurations and is descriptive; variance changes are not a statistical test of structural change.',
            'Pairwise Holm correction covers 55 model pairs separately per benchmark; no global correction across the five benchmarks.',
            'Legacy tiers group by comparison with the tier leader, not pairwise equivalence among every member.',
            'Original Spearman implementation assigns ordinal ranks to ties; average-rank sensitivity is supplied separately.',
            'Rank bootstrap retains original deterministic tie-breaking for parity; tied models are shown explicitly in observed ranks.',
            'Gemma4 e4b is an 8B-total/4.5B-effective architecture per the Gemma 4 technical report, not a 9B size match. Qwen3.5 9B, with all 9B parameters active, is the closer size peer.',
            'Post-hoc retry failed again; original operational failures remain in all primary denominators. No selective score replacement.']}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=OUT);args=ap.parse_args()
    original_manifest=a.ARCHIVE.with_name(a.ARCHIVE.name.replace('.tar.gz','.sha256.json'))
    verify_archive(a.ARCHIVE,original_manifest);manifest=verify_archive(ARCHIVE,MANIFEST)
    print('Both archives and every member hash verified.',flush=True)
    cells=a.load_items(a.ARCHIVE);amalia=a.load_items(ARCHIVE)
    assert len(cells)==50 and len(amalia)==5 and not set(cells)&set(amalia)
    cells.update(amalia)
    protocol=member_json(ARCHIVE,'amalia_v3/protocol.json');progress=member_json(ARCHIVE,'amalia_v3/progress.json')
    parent=json.loads(a.PROTOCOL.read_text());parent_progress=json.loads(a.PROGRESS.read_text());old=json.loads(TEN_MODELS.read_text())
    assert protocol['parent_protocol_sha256']==parent['protocol_sha256']
    assert progress['protocol_sha256']==protocol['protocol_sha256'] and progress['status']=='complete'
    for name in ('context','cap','temperature','seed','thinking'):assert protocol[name]==parent[name]
    for b in a.BENCHES:assert protocol['items'][b]==parent['items'][b]
    for m in BASE_MODELS:
        for b in a.BENCHES:
            for key in ('score_percent','completed','total','backend_errors'):
                assert progress['cells'][m+'/'+b][key]==parent_progress['cells'][m+'/'+b][key]
    a.MODELS=BASE_MODELS+['amalia9b']
    params=manifest['parameter_provenance'];a.PARAMS['amalia9b']=(params['total_parameters']/1e9,params['active_parameters']/1e9)
    assert set(cells)=={(m,b) for m in a.MODELS for b in a.BENCHES}
    for (m,b),records in cells.items():
        ids=[r['item'] for r in records]
        assert len(ids)==len(set(ids)) and set(ids)==set(protocol['items'][b]['ids'])
    integ=a.integrity(cells,progress['cells'])
    assert integ['records']==15455 and integ['cells']==55
    assert all(integ['item_sets_identical'].values()) and integ['max_abs_score_diff']<1e-9 and integ['max_abs_latency_diff']<1e-9
    gsm=a.gsm8k_extraction(cells)
    print('Computing paired tests, intervals and rank stability for 11 models...',flush=True)
    pairs,tiers,top=a.pairwise_and_tiers(cells);struct=a.structure(cells,gsm)
    result={'source':{'archive':a.ARCHIVE.name,'archive_sha256':sha(a.ARCHIVE),'protocol_sha256':protocol['protocol_sha256'],
            'progress_status':progress['status'],'models':a.MODELS,'benchmarks':a.BENCHES,
            'params_b':{m:{'total':a.PARAMS[m][0],'active':a.PARAMS[m][1]} for m in a.MODELS},
            'conditions':{k:protocol[k] for k in ('context','cap','temperature','seed','thinking')},
            'amalia_archive':ARCHIVE.name,'amalia_archive_sha256':sha(ARCHIVE),
            'file_sha256':{p.relative_to(a.ROOT).as_posix():sha(p) for p in (Path(__file__),HERE/'analyze_matrix.py',a.PROGRESS,a.PROTOCOL,a.RESCORE,a.IFEVAL_IDS,MANIFEST,original_manifest)},},
        'integrity':integ,'intervals':a.intervals(cells),'pairwise':pairs,'tiers':tiers,'top_tier':top,
        'rank_stability':a.rank_stability(cells),'reliability':a.reliability(cells),'censoring':a.censoring(cells),
        'scaffold':a.scaffold(cells),'gsm8k_extraction':gsm,'ifeval':a.ifeval_detail(cells),
        'structure':struct,'cost':a.cost(cells,struct['quality_index'])}
    assert result['ifeval']['id_map']['identical_id_set']
    assert all(result['pairwise'][b]['n_pairs']==55 for b in a.BENCHES)
    assert set(old).issubset(result)
    retry=member_json(ARCHIVE,'amalia_v3/provenance/amalia_ifeval_retry_20261126.json')
    result['amalia_extension']=extension(cells,result,old,gsm,retry,params)
    args.out.write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n')
    print('Wrote',args.out,flush=True)
    print('AMALIA ranks:',result['amalia_extension']['amalia_rank'],flush=True)


if __name__=='__main__':main()
