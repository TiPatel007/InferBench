import asyncio
import json
import time
import random
from urllib.parse import urlparse
import httpx
from .metrics import Result

class MockBackend:
    """Synthetic timed events; never a real model or GPU result."""
    name = "mock"
    timing = "synthetic token events"
    def __init__(self, seed=42): self.seed = seed
    async def request(self, idx, prompt, max_tokens):
        start = time.perf_counter()
        rng = random.Random(self.seed+idx)
        await asyncio.sleep(rng.uniform(.012,.025))
        first = last = time.perf_counter()-start
        for _ in range(max_tokens-1):
            await asyncio.sleep(.002)
            last = time.perf_counter()-start
        return Result(idx,time.perf_counter()-start,first,last,max_tokens,len(prompt.split()),"synthetic")
    async def close(self): pass

class HTTPBackend:
    """OpenAI-compatible streaming completion endpoint, with server-reported counts."""
    timing = "first nonempty text chunk (TTFT proxy); chunk-aggregated TPOT"
    def __init__(self, name, model, base_url, timeout=120, allow_remote=False, transport=None):
        u = urlparse(base_url)
        if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise ValueError('Use an HTTP(S) base URL without credentials, query or fragment.')
        if u.hostname not in ('localhost','127.0.0.1','::1') and not allow_remote:
            raise ValueError('Non-loopback endpoints require --allow-remote; provider charges may apply.')
        self.name, self.model = name, model
        self.url = base_url.rstrip('/')+'/completions'
        self.timeout=timeout
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False, limits=httpx.Limits(max_connections=256,max_keepalive_connections=64))

    async def request(self, idx, prompt, max_tokens):
        start=time.perf_counter(); first=last=None; count=input_count=None; done=False; finished=False
        body={'model':self.model,'prompt':prompt,'max_tokens':max_tokens,'temperature':0,'stream':True,'stream_options':{'include_usage':True}}
        try:
            async with asyncio.timeout(self.timeout):
                async with self.client.stream('POST',self.url,json=body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith('data:'): continue
                        data=line[5:].strip()
                        if data=='[DONE]': done=True; break
                        obj=json.loads(data)
                        if obj.get('error'): raise RuntimeError('Server returned a streaming error')
                        for choice in obj.get('choices') or []:
                            if choice.get('text'):
                                last=time.perf_counter()-start
                                if first is None: first=last
                            if choice.get('finish_reason') is not None: finished=True
                        usage=obj.get('usage') or {}
                        if isinstance(usage.get('completion_tokens'),int) and usage['completion_tokens']>=0: count=usage['completion_tokens']
                        if isinstance(usage.get('prompt_tokens'),int) and usage['prompt_tokens']>=0: input_count=usage['prompt_tokens']
            if not (done or finished): raise RuntimeError('Stream ended without terminal event')
            return Result(idx,time.perf_counter()-start,first,last,count,input_count,'server_usage' if count is not None else 'unknown')
        except Exception as e:
            return Result(idx,time.perf_counter()-start,error=type(e).__name__+(': HTTP '+str(e.response.status_code) if isinstance(e,httpx.HTTPStatusError) else ''))
    async def close(self): await self.client.aclose()

class TorchBackend:
    """Greedy token-by-token decoding with KV cache, single local model worker."""
    name='pytorch'
    timing='first generated token; exact token-count TPOT; includes local worker wait'
    def __init__(self,model,device='auto',dtype='auto',revision=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch=torch
        if device=='auto': device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.device=device
        if dtype=='auto': dtype='float16' if device=='cuda' else 'float32'
        self.dtype=dtype
        self.tokenizer=AutoTokenizer.from_pretrained(model,revision=revision)
        self.model=AutoModelForCausalLM.from_pretrained(model,revision=revision,torch_dtype=getattr(torch,dtype)).to(device).eval()
        self.lock=asyncio.Lock()
    def _run(self,idx,prompt,max_tokens,start):
        t=self.torch
        first=last=None; count=0
        try:
            with t.inference_mode():
                ids=self.tokenizer(prompt,return_tensors='pt').input_ids.to(self.device)
                n=ids.shape[-1]; past=None; current=ids
                eos=self.model.generation_config.eos_token_id
                eos=set(eos if isinstance(eos,list) else [eos])
                for _ in range(max_tokens):
                    out=self.model(input_ids=current,past_key_values=past,use_cache=True)
                    past=out.past_key_values
                    current=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
                    token=current.item() # synchronizes device before recording timing
                    count+=1; last=time.perf_counter()-start
                    if first is None: first=last
                    if token in eos: break
            return Result(idx,time.perf_counter()-start,first,last,count,n,'model_token_ids')
        except Exception as e:
            return Result(idx,time.perf_counter()-start,error=type(e).__name__)
    async def request(self,idx,prompt,max_tokens):
        start=time.perf_counter()
        async with self.lock:
            return await asyncio.to_thread(self._run,idx,prompt,max_tokens,start)
    async def close(self): pass

class TinyTorchBackend(TorchBackend):
    """Offline random-weight causal transformer: real computation, not a pretrained LLM."""
    name='torch-tiny'
    timing='first generated token; exact token-count TPOT; local worker wait included; no KV cache'
    def __init__(self,device='auto',seed=42):
        import torch
        from torch import nn
        self.torch=torch
        if device=='auto': device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.device=device;self.dtype='float32';self.lock=asyncio.Lock()
        torch.manual_seed(seed)
        if device=='cpu': torch.set_num_threads(1)
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__();self.emb=nn.Embedding(256,64);self.pos=nn.Embedding(2048,64)
                self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True),2,enable_nested_tensor=False)
                self.head=nn.Linear(64,256)
            def forward(self,ids):
                n=ids.shape[1]; x=self.emb(ids)+self.pos(torch.arange(n,device=ids.device))
                mask=torch.ones((n,n),device=ids.device,dtype=torch.bool).triu(1)
                return self.head(self.blocks(x,mask=mask))
        self.model=Tiny().to(device).eval()
        self.parameter_count=sum(p.numel() for p in self.model.parameters())
    def _run(self,idx,prompt,max_tokens,start):
        t=self.torch; first=last=None; n=len(prompt.encode('utf-8')); count=0
        try:
            if n+max_tokens>2048: raise ValueError('Context exceeds 2048 byte tokens')
            with t.inference_mode():
                ids=t.tensor([list(prompt.encode('utf-8'))],device=self.device,dtype=t.long)
                for _ in range(max_tokens):
                    nxt=self.model(ids)[:,-1,:].argmax(dim=-1,keepdim=True)
                    nxt.item();ids=t.cat((ids,nxt),dim=1);count+=1
                    last=time.perf_counter()-start
                    if first is None:first=last
            return Result(idx,time.perf_counter()-start,first,last,count,n,'byte_token_ids')
        except Exception as e:return Result(idx,time.perf_counter()-start,error=type(e).__name__)
