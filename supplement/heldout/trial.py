"""A ten-question extension. Regenerate the plan from the historical exclusion list and original roster."""
import sys, json, os, argparse
from pathlib import Path
from hashlib import sha256
from collections import Counter
from decimal import Decimal
from importlib import metadata
from itertools import permutations

HERE=Path(__file__).resolve().parent
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def bits(*a):
    return sha256(json.dumps(a,separators=(',',':')).encode()).digest()
def seed(*a):
    return f"{int.from_bytes(bits('JSS-holdout-20261212',*a)[:8],'big') % (1<<63):016x}"
def prompts(main, raw):
    excluded=set(json.loads((HERE/'exclusions.json').read_text()))
    assert len(excluded)==616 and sha(raw)==main['dataset_sha256']
    pool=sorted(set(range(1,1320))-excluded,key=lambda i:bits('fivefromone-jss-v1-2026-12-11','rank',i))
    assert pool[:50]==[q['number'] for q in main['questions']]
    ref=bytes.fromhex(main['questions'][0]['groups']['anchor'][0]['prompt_hex']).decode()
    head,mark,body=ref.partition('<|im_start|>user\n')
    assert mark
    tail='<|im_end|>'+body.split('<|im_end|>',1)[1]
    rows=raw.read_bytes().splitlines()
    for i in pool[50:60]:
        obs=json.loads(rows[i-1])
        q=f'GSM8K-test-{i:04d}'
        value=Decimal(obs['answer'].split('#### ')[-1].replace(',',''))
        gold='0' if not value else format(value.normalize(),'f')
        seeds=[[seed(q,'anchor',r,j) for j in range(5)] for r in range(5)]
        shifts=[s for s in permutations(range(5)) if s[0]==0 and s!=(0,1,2,3,4)]
        offsets=min(shifts,key=lambda s:bits('shifts-v1',q,s))
        order=sorted([(a,i) for a in ('cyclic','shift','margin','parse') for i in range(5)],
                     key=lambda a:bits('trials-v1',q,a))
        yield dict(id=q,gold=gold,prompt_hex=(head+mark+obs['question']+tail).encode().hex(),
                   anchor=seeds,offsets=offsets,order=order)
def choose(labels, method):
    def priority(r):
        ctr=Counter(v for v in labels[r] if v is not None)
        first,second=([n for _,n in ctr.most_common()]+[0,0])[:2]
        bad=labels[r].count(None)
        return (first-second,r) if method=='margin' else (abs(bad-1),-first,r)
    return min(range(5),key=priority)
def spec(q,labels,method,i):
    orig=q['anchor']
    if method=='anchor':
        row=orig[i]
    elif method in ('cyclic','shift'):
        delta=range(5) if method=='cyclic' else q['offsets']
        row=[orig[(i-delta[j])%5][j] for j in range(5)]
    else:
        assert method in ('margin','parse')
        r=choose(labels,method)
        row=[orig[r][j] if i==j else seed(q['id'],'fresh',r,i,j) for j in range(5)]
    return dict(prompt_hex=q['prompt_hex'],batch=i,seeds=row)
def make(main,raw):
    return dict(questions=list(prompts(main,raw)),versions=main['versions'],checkpoint_sha256=main['checkpoint_sha256'],
        original=sha(HERE/'exclusions.json'),source=sha(Path(__file__)),probe=main['nondata_hashes']['legacy_instrumentation'],
        scorer=main['nondata_hashes']['source_scorer'],profiles=['trial','restart','reverse','off'],
        plan='Use the next 10 eligible items after the 50-question roster. No screening on outputs. On reset APC compare five follow-up calls per arm. Rotate columns cyclically or use a preassigned nonidentity shift permutation. Target one anchor with minimum first-second valid vote gap or nearest one invalid label then largest top count. Break ties by input order. Select using anchors only. Use identical fresh companions for identical targets. Count verified changed and newly wrong votes at question and reference levels. Terminal, label differences and engine work are secondary. Verify five anchors in separate fresh processes in original order, reverse batch order within each question (slots fixed), and with APC off. Keep all deviations and abstentions. Exclude unverified observations as unknown; keep physical and assembled outcomes separate. Report descriptively.')
def capture(root,model,profile,out):
    from importlib.util import spec_from_file_location,module_from_spec
    plan=HERE/'plan.json'
    f=json.loads(plan.read_text())
    assert profile in f['profiles'] and not out.exists()
    assert sha(Path(__file__))==f['source']
    assert all(metadata.version(k)==v for k,v in f['versions'].items())
    assert all(sha(model/k)==v for k,v in f['checkpoint_sha256'].items())
    probe=root/'04_IST转投工作稿/reviewer-evidence/vllm-metal-apc/confirmation/model_audit.py'
    assert sha(probe)==f['probe']
    si=spec_from_file_location("native_probe",probe)
    legacy=module_from_spec(si)
    si.loader.exec_module(legacy)
    parse,digest=legacy.numeric_scorer(root)
    assert digest==f['scorer']
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
          VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_METAL_NATIVE_SAMPLING='1',VLLM_MLX_DEVICE='gpu',
          TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
    from vllm import LLM,SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx
    assert type(current_platform).__name__=='MetalPlatform'
    active=profile!='off'
    with out.open('x',encoding='utf8',buffering=1) as stream:
        write=legacy.install_trace(stream)
        llm=LLM(model=str(model),tokenizer=str(model),enforce_eager=True,async_scheduling=False,
            enable_prefix_caching=active,max_num_seqs=5,max_num_batched_tokens=2048,
            max_model_len=1024,gpu_memory_utilization=0.3)
        eng=llm.llm_engine
        cfg=eng.vllm_config.cache_config
        assert mx.default_device()==mx.gpu and cfg.enable_prefix_caching is active
        write(dict(kind='meta',profile=profile,block_size=cfg.block_size,plan_sha=sha(plan),apc=active))
        for q in f['questions']:
            labels={}
            def trace(row):
                if row['kind']=='end' and row['arm']=='anchor':
                    labels[row['batch']]=[x['parsed'] for x in row['outputs']]
                write(row)
            order=[('anchor',r) for r in (reversed(range(5)) if profile=='reverse' else range(5))]
            if profile=='trial':order+=q['order']
            for a,i in order:
                if active:assert eng.reset_prefix_cache() is True
                legacy.perform(eng,spec(q,labels,a,i),SamplingParams,trace,parse,q,a,
                        exposure='reset' if active else 'off',reset_before=active)
            assert len(labels)==5
            print('DONE',q['id'],profile,flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    if sys.argv[1]=='plan':
        main=json.loads(Path(sys.argv[2]).read_text())
        print(json.dumps(make(main,Path(sys.argv[3])),indent=2))
    else:
        capture(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))

