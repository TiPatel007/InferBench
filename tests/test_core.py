import asyncio
import httpx
import pytest
from inferbench.backends import MockBackend, HTTPBackend
from inferbench.metrics import Result, percentile, summarize
from inferbench.runner import run
from inferbench.report import render


def test_percentiles():
    assert percentile([1,2,3,4],50)==2.5
    assert percentile([],95) is None
    assert percentile([1,2],95)==1.95


def test_metrics():
    r=Result(0,1,.2,.8,4,10,'server_usage')
    assert r.tpot_s==pytest.approx(.2)
    s=summarize([r,Result(1,1,error='Timeout')],2)
    assert s['output_tokens_per_s']==2 and s['failed']==1
    assert s['latency']['count']==1
    assert summarize([r,Result(2,1)],2)['output_tokens_per_s'] is None
    assert Result(0,1,.2,.2,1).tpot_s is None


def test_mock_matrix_and_report(tmp_path):
    r=asyncio.run(run(MockBackend(),['test'],8,4,3,1))
    assert r['summary']['output_tokens']==24
    assert r['summary']['successful']==8
    assert [x['request_id'] for x in r['requests']]==list(range(8))
    r['config']={'backend':'mock','model':'<script>','concurrency':4,'max_tokens':3}
    render([r],tmp_path/'report.html')
    text=(tmp_path/'report.html').read_text()
    assert 'SYNTHETIC' in text and '&lt;script&gt;' in text


def test_stream_and_counts():
    async def go():
        async def handler(req):
            assert req.url.path=='/v1/completions'
            return httpx.Response(200,content='data: {"choices":[{"text":"Hi"}]}\n\ndata: {"choices":[{"text":"!","finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":4}}\n\ndata: [DONE]\n\n')
        b=HTTPBackend('vllm','test','http://localhost:8000/v1',transport=httpx.MockTransport(handler))
        r=await b.request(1,'test',5);await b.close()
        assert r.error is None and r.output_tokens==2 and r.input_tokens==4
        assert 0<=r.ttft_s<=r.last_output_s<=r.latency_s
    asyncio.run(go())

@pytest.mark.parametrize('content,expected_error,expected_count', [('data: {"choices":[{"text":"x"}]}\n\n',True,None),('data: {"choices":[{"text":"x","finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',False,None)])
def test_truncated_and_missing_usage(content,expected_error,expected_count):
    async def go():
        b=HTTPBackend('sglang','test','http://localhost:8000/v1',transport=httpx.MockTransport(lambda r:httpx.Response(200,content=content)))
        r=await b.request(0,'test',3);await b.close()
        assert bool(r.error)==expected_error and r.output_tokens==expected_count
    asyncio.run(go())


def test_remote_guard():
    with pytest.raises(ValueError): HTTPBackend('vllm','model','https://example.com/v1')


def test_concurrency_limit():
    class Track(MockBackend):
        active=0; peak=0
        async def request(self,*args):
            self.active+=1;self.peak=max(self.peak,self.active)
            try: return await super().request(*args)
            finally: self.active-=1
    b=Track();asyncio.run(run(b,['x'],10,3,2,0));assert b.peak==3


def test_http_failure():
    async def go():
        b=HTTPBackend('vllm','test','http://localhost:8000/v1',transport=httpx.MockTransport(lambda r:httpx.Response(503)))
        r=await b.request(0,'test',2);await b.close();assert r.error=='HTTPStatusError: HTTP 503'
    asyncio.run(go())
