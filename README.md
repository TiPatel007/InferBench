# InferBench

**LLM inference performance benchmarking toolkit** | Python · PyTorch · vLLM · SGLang

InferBench measures the trade-off between request concurrency, generation length, latency, throughput, and GPU memory consumption. It provides a common client-side workload for local PyTorch and OpenAI-compatible vLLM/SGLang servers, with raw per-request records, repeatable configurations, and a self-contained HTML dashboard.

This is an independent educational ML systems project, not an official NVIDIA or MLPerf submission.

## Architecture

```mermaid
flowchart LR
  W[Workload matrix] --> C[Bounded async workers]
  C --> T[PyTorch greedy decoding]
  C --> V[vLLM completion server]
  C --> S[SGLang completion server]
  C --> M[Synthetic test adapter]
  T --> R[Per-request metrics]
  V --> R
  S --> R
  M --> R
  G[Local nvidia-smi sampler] --> R
  R --> O[JSON / CSV / HTML]
```

## Quick start (Mac, Linux, Windows)

Python 3.11 or newer; Python 3.11/3.12 recommended for ML backend compatibility.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
python -m pytest -q
inferbench run --backend mock --requests 12 --concurrency 1,4,8 --max-tokens 8,32 --out results/smoke
```

Open `results/smoke/report.html` in any browser. No server or API key is needed. The mock backend measures synthetic timed events, **not model performance**. New output directories are required to avoid accidentally overwriting experiments.

### Offline PyTorch smoke benchmark (no model download)

```bash
pip install torch
inferbench run --backend torch-tiny --device auto --requests 12 --concurrency 1,4 --max-tokens 8,32 --repeats 2 --out results/tiny
```

This executes a randomly initialized, two-layer causal transformer with byte tokens, a 2,048-token context and no KV cache. CPU mode uses one intra-op thread. It is real model computation but not meaningful language generation, and it is not comparable to pretrained models. This backend exists to exercise the measurement path offline. It does not claim GPU acceleration when run on CPU.

### Local pretrained PyTorch model

```bash
pip install -e '.[torch]'
inferbench run --backend pytorch --model Qwen/Qwen2.5-0.5B-Instruct --device auto --dtype float32 --requests 12 --concurrency 1,4 --max-tokens 16,64 --repeats 3 --out results/pytorch
```

This downloads a public model on the first run (network and disk space required). Use `--revision <commit>` to pin the model. The adapter performs greedy, token-by-token inference with the model's KV cache and EOS handling. It is a serial baseline: concurrent requests queue for one model worker, so the measured request latency includes that wait. Apple Silicon can select MPS; Intel Macs use CPU. PyTorch CUDA requires suitable NVIDIA hardware and a compatible PyTorch installation. The pretrained adapter is implemented but not end-to-end verified in the supplied environment.

### GPU benchmark: vLLM

Run on a supported Linux NVIDIA CUDA machine with a compatible vLLM installation. Follow the official installation instructions for your driver and CUDA versions. Use a separate environment for each serving engine.

```bash
# Terminal A (in vLLM environment)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-model-len 2048

# Terminal B (in InferBench environment)
inferbench run --backend vllm --model Qwen/Qwen2.5-0.5B-Instruct --base-url http://127.0.0.1:8000/v1 --requests 64 --concurrency 1,4,8,16 --max-tokens 32,128 --warmup 5 --repeats 3 --gpu-monitor --server-notes 'Record GPU, driver, vLLM version and launch flags here' --out results/vllm
```

### GPU benchmark: SGLang

In its own environment, install SGLang following its official documentation. Stop the vLLM process before benchmarking SGLang on the same GPU.

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 --dtype float16
```

```bash
inferbench run --backend sglang --model Qwen/Qwen2.5-0.5B-Instruct --requests 64 --concurrency 1,4,8,16 --max-tokens 32,128 --warmup 5 --repeats 3 --gpu-monitor --server-notes 'Record GPU, driver, SGLang version and launch flags here' --out results/sglang
```

Both serving adapters target `/v1/completions` with streaming and `stream_options.include_usage=true`. Use a server/model combination supporting that interface. Missing usage is reported, not estimated from text. The live vLLM/SGLang servers have not been tested in the supplied environment; the SSE parsing and error handling are covered by simulated HTTP responses.

### Compare experiments

```bash
inferbench report results/vllm/run-*.json results/sglang/run-*.json --out results/comparison.html
```

Only compare runs with matched workload, model revision, hardware, precision, generation settings and comparable token counts. The local PyTorch baseline uses direct model calls rather than HTTP, and its token timing is not identical to streamed server timing. No claim of equivalent model quality or speedup should be made without controlled tests.

## Metrics

| Metric | Definition |
|---|---|
| End-to-end latency | Time from dispatch to terminal response; includes local model lock wait but not time in the external benchmark worker backlog |
| TTFT | Local time to first generated token, or HTTP time to first nonempty text chunk (proxy) |
| TPOT | (last output time − first output time) / (output tokens − 1); chunk-based approximation for HTTP |
| Output throughput | Successful output tokens / wall-clock measured workload duration; unavailable if any successful request lacks a count |
| Request throughput | Successful requests / workload wall time |
| P50/P95/P99 | Linearly interpolated percentiles over successful requests with a measurement |
| GPU memory | Sampled device-wide usage from local `nvidia-smi`; not process-specific or exact peak |
| Failure count | Failed requests, including malformed/truncated SSE, HTTP errors or deadline expiry |

Warmups are excluded from measured time and fail fast if unsuccessful. Workers use closed-loop concurrency (issue a new request when the previous one finishes), not an open-loop arrival process. Server token counts come from usage, local token counts from generated IDs. TTFT for HTTP can differ from true model first-token time because of buffering. No inter-token latency distribution is claimed from chunk arrival timestamps. GPU memory monitoring is optional and may miss short-lived peaks; remote-server GPU usage cannot be measured by a client-side sampler. No CUDA profiling or kernel-level metrics are claimed.

## Experiment protocol

1. Record GPU name, driver, memory, server version, model revision, quantization/dtype, launch settings, and workload hash.
2. Use the same prompts (`--prompts examples/prompts.txt`), requested generation lengths and generation policy. Confirm actual generated token counts match; EOS can shorten output.
3. Run each engine alone on the same idle GPU. Control thermal state, background workload and prefix-cache configuration. The included repeated prompts can benefit from prefix caching; disable it or explicitly report it.
4. Repeat each configuration at least three times, inspect failures and raw records, report median run throughput and variability rather than cherry-picking a best result.
5. For real comparisons, add a longer workload, larger prompt corpus, fixed model revision and identical server configuration. Treat small samples and P99 as exploratory.

## Included evidence

- `examples/mock_results/`: actual synthetic-event runs (six configurations, 72 successful measured requests), clearly labeled synthetic.
- `examples/cpu_results/`: actual random-weight transformer runs on a CPU-only PyTorch environment (eight configurations, 96 successful measured requests). Not a pretrained LLM benchmark and not evidence of CUDA performance.
- JSON includes timing definitions, configuration, package versions, prompt SHA-256 and UTC timestamp. CSV contains per-request results. Reports are standalone HTML.
- Automated tests cover percentile math, missing token counts, stream termination, HTTP failures, concurrency limits, remote endpoint opt-in, and HTML escaping.

## Security and cost

No paid services or payment credentials are required by default. Only loopback HTTP endpoints are accepted unless `--allow-remote` is explicitly passed; remote providers may charge for inference. No API keys are transmitted or stored by this MVP. Do not expose unauthenticated inference servers publicly. GPU notebooks have limited availability; free GPU access is not guaranteed. Do not include private prompts or secrets in shared reports.

## Docker (client only)

```bash
docker build -t inferbench .
docker run --rm -v "$PWD/results:/results" inferbench run --backend mock --out /results/docker-smoke
```

The Docker image is a CPU benchmark client, not a GPU model server. The Dockerfile and GitHub Actions workflow are supplied but have not been run in the supplied environment.

## Next steps

- Validate real GPU inference and publish a reproducible vLLM vs SGLang report.
- Compare prefix caching and continuous batching with matched workloads.
- Add server-side metrics, open-loop arrival rates, token-level tracing, and optional NVIDIA Nsight profiling.
- Add MLPerf-style reporting methodology (without claiming official compliance).

## References

- [vLLM OpenAI-compatible serving](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)
- [vLLM benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)
- [SGLang documentation](https://docs.sglang.ai/)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
