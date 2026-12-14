import html
import json
from pathlib import Path


def render(reports, target):
    def esc(x): return html.escape(str(x),quote=True)
    def number(x): return '—' if x is None else f'{x:,.2f}'
    rows=[]; bars=[]
    maximum=max((r['summary'].get('output_tokens_per_s') or 0 for r in reports),default=0)
    for r in reports:
        c,s=r['config'],r['summary']; label=f"{c['backend']} / {c['model']} / c={c['concurrency']} / max={c['max_tokens']}"
        gpu=r.get('gpu_peaks',{}); peak=', '.join(f"GPU {i}: {g['sampled_peak_device_mib']} MiB" for i,g in gpu.items()) or 'Not measured'
        vals=[label, 'SYNTHETIC' if c['backend']=='mock' else ('Measured / toy model' if c['backend']=='torch-tiny' else 'Measured'),f"{s['successful']}/{s['requests']}",number(s['output_tokens_per_s']),number(s['requests_per_s']),number(s['ttft']['p50_ms']),number(s['ttft']['p95_ms']),number(s['latency']['p95_ms']),number(s['tpot']['p95_ms']),peak]
        rows.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in vals)+'</tr>')
        v=s['output_tokens_per_s']; width=(v or 0)/maximum*100 if maximum else 0
        bars.append(f'<div class="barrow"><span>{esc(label)}</span><div class="track"><i style="width:{width:.2f}%"></i></div><b>{number(v)}</b></div>')
    synthetic=any(r['config']['backend']=='mock' for r in reports)
    banner='<p class="warning">Contains synthetic timing data. Do not present mock runs as real model or GPU performance.</p>' if synthetic else ''
    provenance=''.join('<details><summary>'+esc(r['config']['backend']+' / '+r['config']['model']+' / concurrency '+str(r['config']['concurrency']))+'</summary><pre>'+esc(json.dumps({k:v for k,v in r.items() if k not in ['requests','gpu_samples']},indent=2))+'</pre></details>' for r in reports)
    content='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InferBench | Benchmark report</title><style>
    *{box-sizing:border-box}body{background:#101318;color:#e8edf2;font:15px system-ui;margin:0;padding:40px max(20px,5vw)}header{border-bottom:1px solid #303944;padding-bottom:24px}h1{font-size:40px;margin:4px 0;letter-spacing:-1.5px}h2{font-size:20px}small,.muted{color:#a1acb7}.eyebrow{color:#a6db64;font-weight:700;letter-spacing:2px;font-size:12px}.panel{background:#191e25;border:1px solid #303944;border-radius:12px;padding:22px;margin-top:24px}.warning{color:#ffda91;background:#302619;padding:14px;border-radius:6px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:12px;vertical-align:top;border-bottom:1px solid #303944}th{color:#a6db64;white-space:nowrap}.barrow{display:grid;grid-template-columns:minmax(140px,1fr) 2fr 80px;align-items:center;gap:14px;margin:15px 0;font-size:12px}.track{height:12px;background:#343c46;border-radius:8px;overflow:hidden}.track i{display:block;height:100%;background:#83c54a;border-radius:8px}pre{white-space:pre-wrap;font-size:12px}details{margin:12px 0}footer{margin-top:24px;color:#a1acb7;font-size:12px}@media(max-width:650px){body{padding:18px}.barrow{grid-template-columns:1fr 1fr 50px}}
    </style><body><header><div class="eyebrow">INFERBENCH / PERFORMANCE ENGINEERING</div><h1>Inference benchmark report</h1><div class="muted">Reproducible workload comparison · client-observed metrics</div></header>'''+banner+'<section class="panel"><h2>Output throughput · tokens/s</h2>'+''.join(bars)+'</section><section class="panel"><h2>Benchmark summary</h2><div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['Configuration','Data type','Success','Tokens/s','Req/s','TTFT p50 ms','TTFT p95 ms','Latency p95 ms','TPOT p95 ms','Sampled GPU memory'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div><p class="muted">Only successful requests contribute latency statistics. Missing token counts suppress aggregate token throughput. HTTP TTFT measures the first nonempty text chunk, not necessarily the first token. GPU memory is device-wide, sampled, and only for the client host.</p></section><section class="panel"><h2>Reproducibility & configuration</h2>'+provenance+'</section><footer>InferBench v0.1 · Not an official NVIDIA or MLPerf benchmark.</footer></body></html>'
    Path(target).write_text(content,encoding='utf-8')
