# Experimental Radeon prefill

This fork targets Linux, ROCm, an RX 7900 XT (GPU 0, gfx1100) and an RX 9060 XT
(GPU 1, gfx1200). The model is Qwen4-35B-A3B, UkisAI-GSQ-RCO-IQ3_S.
Upstream binary releases do not include these changes.

**Stability warning.** The test PC restarted unexpectedly twice during million-token
runs. A 128,000-token input completed, but that does not establish a safe duration.
The cause is unresolved. The web monitor does not stop a hot GPU or log to disk.

## Source build

Follow the [HIP prerequisites](AMD_HIP.md). From the repository root, the local
launcher expects the following build layout with ROCm in `/opt/rocm`.

```bash
cmake -S engine -B build-dual -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_Q4S=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES='gfx1100;gfx1200'
cmake --build build-dual --target strata
install -Dm755 build-dual/strata build-dual/hybrid/long/strata
./setup.sh --setup --gpus 0,1 --port 1234 --host 127.0.0.1
```

Select the model above, MTP Auto or On, Loop off, INT8 KV and 128K context.
Look for `Hybrid prefill` in the setup output. Use `--host 0.0.0.0` only for
network access and configure authentication before exposing the API.
For one GPU use `--gpu 0` in place of `--gpus 0,1`. An explicit
`--layer-split` selects conventional layer splitting.

## Behavior

The primary GPU must fit the complete expert cache. GPU 1 duplicates layers
24–39, including four full QSA KV pools. Eligible fresh text segments of at
least 8192 tokens run through both GPUs in tiles of up to 32768 tokens.
The suffix state moves back once for generation on GPU 0. Cached continuations
and images stay on the ordinary path. Intermediate tile checkpoints are skipped.

Open [Monitor](http://127.0.0.1:1234/#monitor) for per-card load and hotspot
graphs, edge and memory temperatures, fan RPM, power limits and VRAM use.
Readings come from Linux amdgpu sysfs. Missing readings show a dash.
