from dataclasses import dataclass, asdict
import math

@dataclass
class Result:
    request_id: int
    latency_s: float
    ttft_s: float | None = None
    last_output_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    token_source: str = "unknown"
    error: str | None = None

    @property
    def tpot_s(self):
        if self.output_tokens is None or self.output_tokens < 2 or self.ttft_s is None or self.last_output_s is None:
            return None
        return max(0.0, self.last_output_s-self.ttft_s)/(self.output_tokens-1)

    def record(self):
        return {**asdict(self), "tpot_s": self.tpot_s}


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    i = (len(values)-1)*p/100
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo]+(values[hi]-values[lo])*(i-lo)


def distribution(values):
    values = [v for v in values if v is not None]
    return {"count":len(values), "p50_ms":_ms(percentile(values,50)), "p95_ms":_ms(percentile(values,95)), "p99_ms":_ms(percentile(values,99))}


def _ms(x):
    return None if x is None else round(x*1000, 4)


def summarize(results, elapsed):
    ok = [r for r in results if r.error is None]
    known = [r.output_tokens for r in ok if r.output_tokens is not None]
    sources = sorted({r.token_source for r in ok})
    return {"requests":len(results), "successful":len(ok), "failed":len(results)-len(ok),
            "elapsed_s":elapsed, "requests_per_s":len(ok)/elapsed if elapsed else None,
            "output_tokens":sum(known) if len(known)==len(ok) and ok else None,
            "output_tokens_per_s":sum(known)/elapsed if elapsed and len(known)==len(ok) and ok else None,
            "token_count_coverage":len(known), "token_sources":sources,
            "latency":distribution([r.latency_s for r in ok]), "ttft":distribution([r.ttft_s for r in ok]),
            "tpot":distribution([r.tpot_s for r in ok])}
