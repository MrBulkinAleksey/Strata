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
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES='gfx1100;gfx1200'
cmake --build build-dual --target strata
install -Dm755 build-dual/strata build-dual/hybrid/long/strata
install -Dm755 build-dual/strata build-dual/hybrid/loop/strata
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
The suffix state moves back once for generation on GPU 0. Images stay on
the ordinary path. Intermediate tile checkpoints are skipped.

With streamed INT8 KV on GPU 0 and full KV on GPU 1, cached continuations
also use both cards from 8192 **new tokens per request**. The threshold
rises to 12288 when the prefix exceeds 131072 tokens, or exceeds 32768
without a valid helper mirror. This higher threshold is a conservative
heuristic. Set a positive `STRATA_REPLICA_MIN` to override the continuation
threshold for experiments. The engine decides once after prefix reuse,
before splitting at checkpoint boundaries. Short read windows stay on GPU 0.
Adjacent dual segments keep the helper state live within a request. Each
segment still exports its changes before the primary takes a checkpoint.

The helper checks its saved KV bytes against the current host prefix before
skipping complete pages, including after a conversation switch. The host
mirror covers up to 131072 tokens (about 528 MiB of payload at that length).
Longer prefixes require a full upload. Only touched KV pages and index rows
return to GPU 0. The recurrent state of the suffix is refreshed in full on
each handoff. Monitor shows the request threshold and segment decisions.
In `/metrics`, `hardware.prefill_mode` includes the largest segment, total
new tokens, rows assigned to both GPUs and the first 64 segment decisions.
Serial request history keeps the same details in `requests[].prefill_mode`.
Additional reasoning passes appear under `prefill_continuations` on that
record. The engine logs every segment decision without prompt text.
`dual_rows` counts rows assigned to both GPUs. Short windows and the last
token consumed during decode can make this smaller than the request total.

Open [Monitor](http://127.0.0.1:1234/#monitor) for per-card load and hotspot
graphs, edge and memory temperatures, fan RPM, power limits and VRAM use.
Readings come from Linux amdgpu sysfs. Missing readings show a dash.

## Experimental two-pass Loop on HIP

For the local UkisAI-GSQ-RCO-IQ3_S build, install the newly built engine
as `build-dual/hybrid/loop/strata` and select `--loop on --mtp on` with
`--gpus 0,1`. The usual Loop-off path still uses `hybrid/long/strata`.
The local profile uses streamed INT8 KV, full suffix KV and the universal
Qwen4-35B-A3B-Loop.safetensors adapter. The adapter targets the base
Qwen4-35B-A3B model. Quality with the Swift fine-tune is unverified.

GPU 0 executes layers 0–27, including a second pass over layers 12–27.
GPU 1 reads layers 28–39 on eligible hybrid prompts. The primary session
retains separate slots for the repeated layers and receives the suffix
before the MTP drafter consumes the final residuals. GPU 0 verifies drafts
and generates the answer. Effort Off defaults to the one-pass bypass.
An explicit `loop_passes` of 1 or 2 selects the path for a request.
The two depths have separate cache keys. Both require the adapter to be
loaded at startup for per-request switching. Expect additional VRAM use.

### Placement of pooled attention indices

The Loop profile uses 1,048,576 context cells with 16,384 resident INT8
KV cells per primary layer. With the 28/12 split, the last three base
attention layers each use 128 MiB plus two spare rows for their pooled
keys. Extra Loop pass indices remain on GPU 0.

* `STRATA_REPLICA_INDEX=auto` lets GPU 0 access GPU 1's pooled keys directly
  if HIP peer access is available. Otherwise GPU 1 retains its local prefill
  keys and GPU 0 uses a mapped, pinned RAM copy. Allocation failure falls
  back to local GPU 0 storage. The engine logs the selected mode at startup.
* `STRATA_REPLICA_INDEX=host` forces the mapped RAM path.
* `STRATA_REPLICA_INDEX=off` restores separate local indices on both GPUs.
  A shell override takes precedence over the saved profile for one start.
  Changing placement requires a restart because captured graphs retain pointers.

The host and peer modes can slow decode, especially with long prompts.
The context limit is a capacity setting. It does not establish accuracy
or stability at that length. To bypass Loop for one request send
`"loop_passes": 1`. Its buffers remain allocated until a Loop-off start.

### Hybrid transfers without peer access

The Loop build can replay suffix residuals through portable pinned RAM.
Downloads are ordered on the helper prefill stream. After each tile drains,
GPU 0 uploads the next chunk on a separate stream while the drafter reads
the current chunk. A second device buffer costs one chunk of residuals
(`prefill_chunk * hc * n_embd * 4` bytes). If the extra allocation would
leave less than 512 MiB free at setup, replay uses the serial upload path.
Set `STRATA_REPLICA_ASYNC=0` to disable upload overlap.

The helper keeps its suffix weights and pooled keys between requests.
A CPU shadow of the helper keys takes up to about 384 MiB of additional
RAM for the three layers at 1,048,576 cells. On a new request the engine
checks the matching prefix before uploading changed keys. During linear
decode it refreshes the previous speculative window and the partial block.

With mapped host indices, the experimental verifier starts using GPU 1
at 65,536 context cells by default (`STRATA_SELECT_LONG_AT`). This threshold
is independent of the number of new prompt tokens. GPU 1 scores pooled
keys and selects the top blocks for the suffix layers. Only the selected
cell IDs come back. GPU 0 still resolves KV pages, computes attention over
the selected cells and produces logits. Tree, batch, split and windows
larger than eight rows keep local selection. Each helper response has a
two-second timeout. A failure invalidates the window and requires a restart.

To keep the adapter and the million-cell profile while disabling both
experimental compute and upload overlap for one launch, use
`STRATA_REPLICA_SELECT=0 STRATA_REPLICA_ASYNC=0 ./run-loop.sh`.
Use `STRATA_REPLICA_SELECT=0` alone to keep double buffering. Performance,
numerical agreement across the two AMD architectures and thermal stability
need separate runtime validation.
