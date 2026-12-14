import asyncio
import pytest
from inferbench.backends import TinyTorchBackend
from inferbench.runner import run


def test_real_tiny_cpu():
    pytest.importorskip('torch')
    b=TinyTorchBackend('cpu',42)
    r=asyncio.run(run(b,['abc'],2,2,3,1))
    assert r['summary']['successful']==2
    assert r['summary']['output_tokens']==6
    assert r['requests'][0]['input_tokens']==3
    assert b.parameter_count>0
