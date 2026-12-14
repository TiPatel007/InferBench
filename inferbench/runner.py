import asyncio
import time
import subprocess
import shutil
import platform
import sys
import importlib.metadata
from .metrics import summarize

PROMPTS=[
    'Explain how a CPU cache improves program performance in a short paragraph.',
    'Describe why batching requests can improve neural network inference throughput.',
    'Explain the difference between a process and a thread with an example.',
    'Describe how a hash table handles collisions.',
    'Explain why memory bandwidth matters for large language models.',
    'Describe the purpose of a mutex in concurrent programming.',
    'Explain how an autoregressive language model generates text.',
    'Describe how an operating system schedules tasks.'
]

async def gpu_snapshot():
    if not shutil.which('nvidia-smi'): return []
    try:
        p=await asyncio.create_subprocess_exec('nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits',stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        try: out,_=await asyncio.wait_for(p.communicate(),3)
        except asyncio.TimeoutError:
            p.kill(); await p.wait(); return []
        rows=[]
        for line in out.decode().splitlines():
            index,name,used,total,util=[x.strip() for x in line.split(',')]
            rows.append({'index':int(index),'name':name,'used_mib':int(used),'total_mib':int(total),'util_pct':int(util) if util.isdigit() else None})
        return rows
    except (ValueError,OSError): return []

async def run(backend,prompts,requests,concurrency,max_tokens,warmup=2,gpu=False):
    for i in range(warmup):
        r=await backend.request(-i-1,prompts[i%len(prompts)],max_tokens)
        if r.error: raise RuntimeError('Warmup failed: '+r.error)
    samples=[]; stop=asyncio.Event()
    async def monitor():
        while not stop.is_set():
            snapshot=await gpu_snapshot()
            if snapshot: samples.append({'elapsed_s':time.perf_counter()-start,'gpus':snapshot})
            try: await asyncio.wait_for(stop.wait(),.25)
            except asyncio.TimeoutError: pass
    results=[]; work=iter(range(requests))
    async def worker():
        for i in work:
            results.append(await backend.request(i,prompts[i%len(prompts)],max_tokens))
    start=time.perf_counter()
    task=asyncio.create_task(monitor()) if gpu else None
    try: await asyncio.gather(*(worker() for _ in range(min(concurrency,requests))))
    finally:
        elapsed=time.perf_counter()-start
        stop.set()
        if task: await task
    results.sort(key=lambda x:x.request_id)
    summary=summarize(results,elapsed)
    peaks={}
    for sample in samples:
        for g in sample['gpus']:
            key=str(g['index']); item=peaks.setdefault(key,{'name':g['name'],'sampled_peak_device_mib':0,'total_mib':g['total_mib']})
            item['sampled_peak_device_mib']=max(item['sampled_peak_device_mib'],g['used_mib'])
    return {'summary':summary,'requests':[r.record() for r in results],'gpu_samples':samples,'gpu_peaks':peaks}


def environment():
    versions={}
    for package in ['inferbench','httpx','torch','transformers','vllm','sglang']:
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    return {'python':sys.version.split()[0],'platform':platform.platform(),'machine':platform.machine(),'client_packages':versions}
