import argparse
import asyncio
import csv
import hashlib
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
from .backends import MockBackend, HTTPBackend, TorchBackend, TinyTorchBackend
from .runner import run, environment, PROMPTS
from .report import render


def positive(value):
    n=int(value)
    if n<1: raise argparse.ArgumentTypeError('must be positive')
    return n


def parse_grid(value):
    try: grid=list(dict.fromkeys(positive(x) for x in value.split(',')))
    except (ValueError,argparse.ArgumentTypeError): raise argparse.ArgumentTypeError('use positive comma-separated integers')
    return grid

async def execute(a):
    prompts=Path(a.prompts).read_text(encoding='utf-8').splitlines() if a.prompts else PROMPTS
    prompts=[p.strip() for p in prompts if p.strip()]
    if not prompts: raise ValueError('No prompts supplied')
    if a.warmup<0 or a.timeout<=0: raise ValueError('warmup must be nonnegative and timeout positive')
    if max(a.concurrency)>256: raise ValueError('concurrency is capped at 256')
    model=a.model or ('synthetic' if a.backend=='mock' else ('tiny-random-transformer' if a.backend=='torch-tiny' else 'Qwen/Qwen2.5-0.5B-Instruct'))
    if a.backend=='mock': backend=MockBackend(a.seed)
    elif a.backend=='torch-tiny':
        if a.model or a.revision or a.dtype!='auto': raise ValueError('torch-tiny uses fixed random weights and float32')
        backend=TinyTorchBackend(a.device,a.seed)
    elif a.backend=='pytorch': backend=TorchBackend(model,a.device,a.dtype,a.revision)
    else: backend=HTTPBackend(a.backend,model,a.base_url,a.timeout,a.allow_remote)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    reports=[]
    try:
        for repeat in range(a.repeats):
            for c in a.concurrency:
                for tokens in a.max_tokens:
                    config={'backend':a.backend,'model':model,'requests':a.requests,'concurrency':c,'max_tokens':tokens,'warmup':a.warmup,'repeat':repeat+1,'seed':a.seed,'temperature':0,'prompt_sha256':hashlib.sha256('\n'.join(prompts).encode()).hexdigest(),'timing':backend.timing,'device':getattr(backend,'device',None),'dtype':getattr(backend,'dtype',None),'revision':a.revision,'parameter_count':getattr(backend,'parameter_count',None),'base_url':a.base_url if a.backend in ['vllm','sglang'] else None,'gpu_monitor':a.gpu_monitor,'server_notes':a.server_notes,'timeout_s':a.timeout if a.backend in ['vllm','sglang'] else None}
                    r=await run(backend,prompts,a.requests,c,tokens,a.warmup,a.gpu_monitor)
                    r.update({'config':config,'environment':environment(),'timestamp_utc':datetime.now(timezone.utc).isoformat()})
                    stem=f'run-r{repeat+1}-c{c}-t{tokens}'
                    (out/(stem+'.json')).write_text(json.dumps(r,indent=2),encoding='utf-8')
                    with (out/(stem+'.csv')).open('w',newline='',encoding='utf-8') as f:
                        w=csv.DictWriter(f,fieldnames=list(r['requests'][0]));w.writeheader();w.writerows(r['requests'])
                    reports.append(r)
                    s=r['summary']; rate=s['output_tokens_per_s']; print(f"{a.backend} c={c} max={tokens} repeat={repeat+1}: {s['successful']}/{s['requests']} OK; tokens/s={rate:.2f}" if rate is not None else f"{a.backend} c={c} max={tokens}: {s['successful']}/{s['requests']} OK; token throughput unavailable")
    finally: await backend.close()
    render(reports,out/'report.html')
    print('Report:',out/'report.html')
    return int(any(r['summary']['failed'] for r in reports))


def main():
    p=argparse.ArgumentParser(prog='inferbench',description='LLM inference performance benchmark; mock results are synthetic.')
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run',help='Run a benchmark matrix')
    r.add_argument('--backend',choices=['mock','torch-tiny','pytorch','vllm','sglang'],default='mock');r.add_argument('--model');r.add_argument('--revision');r.add_argument('--requests',type=positive,default=16);r.add_argument('--concurrency',type=parse_grid,default=[1,4,8]);r.add_argument('--max-tokens',type=parse_grid,default=[32]);r.add_argument('--warmup',type=int,default=2);r.add_argument('--repeats',type=positive,default=1);r.add_argument('--seed',type=int,default=42);r.add_argument('--prompts');r.add_argument('--out',required=True,help='New output directory');r.add_argument('--base-url',default='http://127.0.0.1:8000/v1');r.add_argument('--allow-remote',action='store_true');r.add_argument('--timeout',type=float,default=120);r.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto');r.add_argument('--dtype',choices=['auto','float32','float16','bfloat16'],default='auto');r.add_argument('--gpu-monitor',action='store_true');r.add_argument('--server-notes',default='',help='Record server version, GPU, dtype, launch flags and configuration')
    q=sub.add_parser('report',help='Combine benchmark JSON files');q.add_argument('inputs',nargs='+');q.add_argument('--out',required=True)
    a=p.parse_args()
    try:
        if a.command=='run': return asyncio.run(execute(a))
        reports=[json.loads(Path(f).read_text(encoding='utf-8')) for f in a.inputs];render(reports,a.out);return 0
    except (ValueError,RuntimeError,OSError,ImportError) as e:
        print('Error:',e,file=sys.stderr);return 2

if __name__=='__main__': raise SystemExit(main())
