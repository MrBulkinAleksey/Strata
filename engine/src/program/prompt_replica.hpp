// Optional HIP Qwen4 prompt-only suffix. The main GPU keeps a complete decode cache.
#include "replica_worker.hpp"
struct PromptReplica {
    explicit PromptReplica(const strata::execution::RuntimePolicy& config) : stage(config) {}
    ReplicaWorker selector;
    cudaStream_t upload_stream = nullptr;
    float* second = nullptr;
    GpuStage stage;
    std::vector<int32_t> res;
    float* staging = nullptr;
    int64_t capacity = 0;
    // Retain the output until the primary path finishes using its scratch. The
    // drafter reuses that scratch, so it must not run inside the worker thread.
    static constexpr int64_t max_rows = 32768;
    bool full_kv = false;
    bool accepts(int64_t n) const { return n <= max_rows || full_kv; }
    float* rows = nullptr;
    void* session_buf = nullptr;
    void* state_buf = nullptr;
    size_t state_bytes = 0;
    bool replay = false;
#ifdef STRATA_WITH_LOOP
    int loop_passes = 1;
    float loop_omega = 0;
    bool loop_thinking = false, loop_initial = false;
#endif
    // Additional Loop slots follow all base layers in the primary session.
    // They never belong to the coda replica or its checkpoint transfers.
    int64_t primary_extra_q = 0, primary_extra_g = 0;
    // Stable addresses for captured verify graphs. GPU 1 owns the shared
    // pooled keys on P2P systems. Otherwise its normal local prefill index
    // is mirrored into mapped host memory for GPU 0.
    strata::core::ExternalIndices indices;
    void* host_indices = nullptr;
    void* peer_indices = nullptr;

    void place_indices(const strata::core::ModelGeometry& g, int64_t context) {
        const char* mode = std::getenv("STRATA_REPLICA_INDEX");
        const char* full = std::getenv("STRATA_PROMPT_FULL_KV");
        if (!mode || !full || std::atoi(full) != 1 || g.qsa_interval <= 0 || g.idx_block <= 0 ||
            !strata::core::qsa_kv_resident() || strata::core::qsa_kv_elastic()) return;
        const bool automatic = std::strcmp(mode, "auto") == 0;
        if (!automatic && std::strcmp(mode, "host") != 0) return;
        const int64_t first = stage.lb / g.qsa_interval;
        const int64_t count = stage.le / g.qsa_interval - first;
        const size_t stride = size_t(context / g.idx_block + 2) * g.idx_key_dim * sizeof(float);
        if (!stride || stride % 256 || count <= 0 || size_t(count) > SIZE_MAX / stride) return;
        const size_t bytes = count * stride;
        int can = 0;
        if (automatic && cudaDeviceCanAccessPeer(&can, 0, stage.dev) == cudaSuccess && can) {
            const auto enabled = cudaDeviceEnablePeerAccess(stage.dev, 0);
            if (enabled == cudaSuccess || enabled == cudaErrorPeerAccessAlreadyEnabled) {
                if (enabled != cudaSuccess) (void)cudaGetLastError();
                strata::core::OnDevice on(stage.dev);
                int active = -1;
                if (cudaGetDevice(&active) == cudaSuccess && active == stage.dev &&
                    cudaMalloc(&peer_indices, bytes) == cudaSuccess)
                    indices = {static_cast<float*>(peer_indices), first, count, stride};
            }
        }
        if (!indices.base) {
            (void)cudaGetLastError();
            void* mapped = nullptr;
            if (strata::core::host_alloc_guarded(&host_indices, bytes, cudaHostAllocMapped | cudaHostAllocPortable)
                    == cudaSuccess && cudaHostGetDevicePointer(&mapped, host_indices, 0) == cudaSuccess && mapped) {
                indices = {static_cast<float*>(mapped), first, count, stride};
            } else {
                (void)cudaGetLastError();
                if (host_indices) (void)cudaFreeHost(host_indices);
                host_indices = nullptr;
                std::fprintf(stderr, "hybrid: pooled index offload unavailable, keeping GPU0 indices\n");
                return;
            }
        }
        std::fprintf(stderr, "hybrid: %lld pooled attention indices, %.1f MiB freed on GPU0, %s\n",
                     (long long)count, bytes / 1048576.0,
                     peer_indices ? "shared on GPU1 via P2P" : "GPU1 prefill with mapped RAM mirror for GPU0");
    }

    void release_indices() {
        if (host_indices) (void)cudaFreeHost(host_indices);
        if (peer_indices) {
            strata::core::OnDevice on(stage.dev);
            (void)cudaFree(peer_indices);
        }
        host_indices = peer_indices = nullptr;
        indices = {};
    }

    ~PromptReplica() {
        selector.close();
        if (upload_stream) (void)cudaStreamDestroy(upload_stream);
        if (second) (void)cudaFree(second);
        if (staging) (void)cudaFree(staging);
        if (rows) (void)cudaFreeHost(rows);
        if (state_buf) (void)cudaFreeHost(state_buf);
        strata::core::OnDevice on(stage.dev);
        if (stage.stream) (void)cudaStreamDestroy(stage.stream);
        release_indices();
        if (session_buf) (void)cudaFree(session_buf);
        if (stage.arena) (void)cudaFree(stage.arena);
    }

    bool setup(const strata::core::ModelGeometry& g, int64_t context, int64_t k, strata::core::ExpertCache& primary,
               int64_t chunk, std::string& err) {
        auto& st = stage;
#ifdef STRATA_WITH_LOOP
        primary_extra_q = strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval);
        primary_extra_g = strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval);
#endif
        const auto& layout = strata::kernels::cpu::expert_layout();
        std::vector<int64_t> sizes;
        for (int l = st.lb; l < st.le; ++l)
            for (int x = 0; x < g.n_expert; ++x) {
                if (primary.slot_of(l, x) < 0) {
                    err = "need a fully resident primary";
                    return false;
                }
                sizes.push_back(layout.blob_bytes(l, x));
            }
        capacity = chunk;
        if (cudaMalloc((void**)&staging, chunk * g.n_embd * g.hc * sizeof(float)) != cudaSuccess) {
            err = "primary residual buffer";
            return false;
        }
        const char* async = std::getenv("STRATA_REPLICA_ASYNC");
        size_t free_bytes = 0, total = 0;
        const size_t extra = size_t(chunk) * g.n_embd * g.hc * sizeof(float);
        if ((!async || std::atoi(async)) && cudaMemGetInfo(&free_bytes, &total) == cudaSuccess &&
            free_bytes > extra + (512ull << 20)) {
            if (cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc((void**)&second, extra) != cudaSuccess) {
                (void)cudaGetLastError();
                if (upload_stream) (void)cudaStreamDestroy(upload_stream);
                upload_stream = nullptr;
                second = nullptr;
            }
        }
        std::fprintf(stderr, "hybrid: residual replay %s\n", second ? "double buffered" : "serial");
        strata::core::OnDevice on(st.dev);
        if (cudaHostAlloc((void**)&rows, size_t(max_rows) * g.n_embd * g.hc * sizeof(float), cudaHostAllocPortable) !=
            cudaSuccess) {
            err = "replica host residual buffer";
            return false;
        }
        const char* mode = std::getenv("STRATA_PROMPT_FULL_KV");
        full_kv = mode && std::atoi(mode) == 1;
        {
            // The layout switch is process-wide. Scope it to the suffix carve
            // during serial startup, before any prefill workers are started.
            struct Restore {
                int64_t cells = strata::core::qsa_kv_resident();
                ~Restore() { strata::core::qsa_set_kv_resident(cells); }
            } restore;
            if (full_kv) strata::core::qsa_set_kv_resident(0);
            const auto shared = peer_indices ? indices : strata::core::ExternalIndices{};
            const auto bytes = strata::core::session_bytes(g, context, k, st.lb, st.le);
            if (shared.bytes() >= bytes ||
                cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&session_buf, bytes - shared.bytes()) != cudaSuccess ||
                !strata::core::session_init_indexed(g, context, k, session_buf, st.ss, st.lb, st.le, nullptr, shared)) {
                err = "replica session";
                return false;
            }
        }
        if (full_kv) {
            for (int j = st.ss.qsa_ord0; j < st.ss.qsa_ord0 + st.ss.qsa_alloc; ++j) {
                const auto& kv = st.ss.qsa_states[j];
                if (kv.kv_mode != 0 || kv.n_slots < kv.n_pages) {
                    err = "replica KV not fully resident";
                    return false;
                }
            }
            std::fprintf(stderr, "hybrid: GPU1 full KV, %lld QSA layers x %lld tokens\n",
                         (long long)st.ss.qsa_alloc, (long long)context);
        }
        strata::core::ConversationStateSizes z;
        if (!strata::core::conversation_session_sizes(g, st.ss, z, err)) return false;
        state_bytes = std::max({z.gdn, z.tail, z.dead, z.block_pos});
        if (cudaHostAlloc(&state_buf, state_bytes, cudaHostAllocPortable) != cudaSuccess) {
            err = "replica state buffer";
            return false;
        }
        if (!st.cache.open_sized(sizes, g.n_layers, g.n_expert, err)) return false;
        res.assign(g.n_layers * g.n_expert, -1);
        std::vector<uint8_t> bounce(*std::max_element(sizes.begin(), sizes.end()));
        for (int l = st.lb; l < st.le; ++l)
            for (int x = 0; x < g.n_expert; ++x) {
                const int slot = st.cache.admit(l, x);
                if (slot < 0) {
                    err = "replica admit";
                    return false;
                }
                const auto bytes = layout.blob_bytes(l, x);
                {
                    strata::core::OnDevice main(0);
                    if (cudaMemcpy(bounce.data(), primary.device_slot(primary.slot_of(l, x)), bytes,
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "replica expert download";
                        return false;
                    }
                }
                if (!st.cache.fill_slot_blocking(slot, bounce.data(), err, bytes)) return false;
                res[l * g.n_expert + x] = slot;
            }
        if (host_indices && g.idx_key_dim == 128 && g.idx_block == 4) {
            strata::core::OnDevice primary_device(0);
            if (selector.start(st, indices, host_indices)) {
                std::fprintf(stderr, "hybrid: GPU1 long-context QSA selection enabled\n");
            } else {
                selector.close();
                (void)cudaGetLastError();
                std::fprintf(stderr, "hybrid: local QSA selection\n");
            }
        }
        st.sp.set_stage(st.lb, st.le, nullptr);
        std::fprintf(stderr, "hybrid: replicated %zu experts, layers %lld..%lld on GPU1, decode on GPU0\n",
                     sizes.size(), (long long)st.lb, (long long)st.le - 1);
        return true;
    }

    // A checkpoint restore or branch can replace the prefix without changing
    // its length. Compare actual bytes before skipping any host-to-helper DMA.
    static constexpr int64_t mirror_limit = 131072;
    std::vector<std::vector<uint8_t>> mirror;
    int64_t mirrored = 0;
    bool incremental(const strata::core::SessionState& primary) const {
        if (!full_kv || !stage.ss.qsa_alloc ||
            stage.ss.qsa_ord0 + stage.ss.qsa_alloc + primary_extra_q != primary.qsa_alloc) return false;
        for (int j = stage.ss.qsa_ord0; j < stage.ss.qsa_ord0 + stage.ss.qsa_alloc; ++j) {
            const auto& a = primary.qsa_states[j];
            const auto& b = stage.ss.qsa_states[j];
            if (a.kv_mode != 1 || !a.kv_int8 || !b.kv_int8 || a.kv_rot != b.kv_rot ||
                !a.host_cpu_base || !a.host_device_base || !a.host.present()) return false;
        }
        return true;
    }

    int64_t minimum(int64_t start) const {
        if (!start) return 8192;
        const char* setting = std::getenv("STRATA_REPLICA_MIN");
        if (setting && std::atoll(setting) > 0) return std::atoll(setting);
        // Two PCIe crossings for recurrent state only paid off around 8K
        // new rows on the 7900 XT + 9060 XT. Budget extra for a long upload.
        return start > mirror_limit || (!mirrored && start > max_rows) ? 12288 : 8192;
    }

    bool transfer(strata::core::SessionState& dest, const strata::core::ModelGeometry& g,
                  int64_t from_row, int64_t n, bool upload, int64_t verified, std::string& err) {
        using namespace strata::core;
        auto& src = stage.ss;
        // A normal checkpoint spans the entire session. Only copy the remote
        // suffix here. Leave the primary PLE, history and prefix in place.
        ConversationStateSizes z;
        if (!conversation_session_sizes(g, src, z, err)) return false;
        if (src.qsa_ord0 + src.qsa_alloc + primary_extra_q != dest.qsa_alloc ||
            src.gdn_ord0 + src.gdn_alloc + primary_extra_g != dest.gdn_alloc ||
            src.gdn_defer || dest.gdn_defer || !src.gdn_alloc) {
            err = "replica state geometry";
            return false;
        }
        auto checked = [&](cudaError_t status, const char* op) {
            if (status == cudaSuccess) return true;
            err = std::string("hybrid: ") + op + ": " + cudaGetErrorString(status);
            return false;
        };
        if (!checked(cudaDeviceSynchronize(), "primary barrier")) return false;
        {
            OnDevice on(stage.dev);
            if (!checked(cudaDeviceSynchronize(), "helper barrier")) return false;
        }
        // Pinned host scratch is private to the replica. Both transfers
        // complete before the next field reuses it (no peer DMA required).
        auto move = [&](void* dst, void* from, size_t bytes) {
            if (!bytes) return true;
            if (bytes > state_bytes) {
                err = "replica state buffer too small";
                return false;
            }
            if (upload) {
                if (!checked(cudaMemcpy(state_buf, dst, bytes, cudaMemcpyDeviceToHost), "read primary")) return false;
                OnDevice on(stage.dev);
                return checked(cudaMemcpy(from, state_buf, bytes, cudaMemcpyHostToDevice), "seed helper");
            }
            {
                OnDevice on(stage.dev);
                if (!checked(cudaMemcpy(state_buf, from, bytes, cudaMemcpyDeviceToHost), "download state"))
                    return false;
            }
            return checked(cudaMemcpy(dst, state_buf, bytes, cudaMemcpyHostToDevice), "upload state");
        };
        if (!move(dest.gdn_state + src.gdn_ord0 * (z.gdn / src.gdn_alloc / sizeof(float)), src.gdn_state, z.gdn))
            return false;
        for (int j = src.qsa_ord0; j < src.qsa_ord0 + src.qsa_alloc; ++j) {
            auto& in = src.qsa_states[j];
            auto& out = dest.qsa_states[j];
            if (!move(out.idx_tail, in.idx_tail, z.tail) || !move(out.idx_dead, in.idx_dead, z.dead) ||
                !move(out.idx_block_pos, in.idx_block_pos, z.block_pos))
                return false;
            if (incremental(dest)) {
                const auto shape = strata::kernels::qsa_real_shapes();
                const int64_t page = shape.page_size;
                const int64_t end = (n + page - 1) / page * page;
                const int64_t first = from_row / shape.idx_block;
                const int64_t last = n / shape.idx_block + 1;
                if (end > std::min(in.n_pages, out.n_pages) * page ||
                    last > std::min(in.idx_pooled_rows, out.idx_pooled_rows)) {
                    err = "replica KV extent";
                    return false;
                }
                // The spare index row moves as blocks complete. GDN, tail
                // and block metadata above are recurrent, always refresh them.
                const size_t offset = first * g.idx_key_dim;
                const size_t span = (last - first) * g.idx_key_dim * sizeof(float);
                if (host_indices) {
                    auto* cpu = static_cast<uint8_t*>(host_indices) + (j - indices.first) * indices.stride +
                                offset * sizeof(float);
                    OnDevice on(stage.dev);
                    const size_t layer = j - indices.first;
                    auto* cache = layer < selector.layers.size() ? &selector.layers[layer] : nullptr;
                    const size_t at = offset * sizeof(float);
                    if (upload && cache) {
                        if (!cache->seed(at + span, stage.stream)) {
                            err = "replica pooled index upload";
                            return false;
                        }
                    } else {
                        if (!checked(upload ? cudaMemcpy(in.idx_pooled + offset, cpu, span, cudaMemcpyHostToDevice)
                                            : cudaMemcpy(cpu, in.idx_pooled + offset, span, cudaMemcpyDeviceToHost),
                                     "pooled index mirror")) return false;
                        if (cache) cache->remember(at, at + span);
                    }
                } else if (out.idx_pooled != in.idx_pooled &&
                           !move(out.idx_pooled + offset, in.idx_pooled + offset, span)) return false;
                mirror.resize(src.qsa_alloc * 4);
                int pool = (j - src.qsa_ord0) * 4;
                auto sync = [&](void* alias, void* device, size_t stride) {
                    const size_t off = uintptr_t(alias) - uintptr_t(out.host_device_base);
                    if (!device || !stride || off >= out.host_allocation_bytes ||
                        size_t(end) > (out.host_allocation_bytes - off) / stride) {
                        err = "replica KV host range";
                        return false;
                    }
                    auto* cpu = out.host_cpu_base + off;
                    auto* gpu = static_cast<uint8_t*>(device);
                    auto& shadow = mirror[pool++];
                    const size_t bytes = end * stride;
                    size_t at = from_row / page * page * stride;
                    if (upload) {
                        size_t common = std::min(n, verified) / page * page * stride;
                        if (common && shadow.size() >= common && !std::memcmp(cpu, shadow.data(), common))
                            at = common;
                    }
                    {
                        OnDevice on(stage.dev);
                        if (at < bytes && !checked(upload ?
                            cudaMemcpy(gpu + at, cpu + at, bytes - at, cudaMemcpyHostToDevice) :
                            cudaMemcpy(cpu + at, gpu + at, bytes - at, cudaMemcpyDeviceToHost), "KV delta"))
                            return false;
                    }
                    if (n <= mirror_limit) {
                        shadow.resize(bytes);
                        if (at < bytes) std::memcpy(shadow.data() + at, cpu + at, bytes - at);
                    }
                    return true;
                };
                const size_t width = g.n_head_kv * g.head_dim;
                if (!sync(out.host.k_q, in.k_q, width) || !sync(out.host.v_q, in.v_q, width) ||
                    !sync(out.host.k_scale, in.k_scale, width / 32) ||
                    !sync(out.host.v_scale, in.v_scale, width / 32)) return false;
                if (!upload) {
                    strata::kernels::kv_stream_reset(out.map, nullptr);
                    if (!checked(cudaGetLastError(), "KV map reset")) return false;
                }
                continue;
            }
            ConversationKv img;
            {
                OnDevice on(stage.dev);
                if (!conversation_kv_save(img, src.qsa_states[j], g, n, true, err) ||
                    !checked(cudaDeviceSynchronize(), "KV read"))
                    return false;
            }
            if (!conversation_kv_restore(img, dest.qsa_states[j], g, n, true, err)) return false;
        }
        return checked(cudaDeviceSynchronize(), "KV restore");
    }

    bool read(strata::prefill::Prefill& main, strata::core::SessionState& dest, const strata::core::ModelGeometry& g,
              const int64_t* ids, int64_t q, int64_t n, bool carry, std::string& err) {
        const auto begin = std::chrono::steady_clock::now();
        auto& st = stage;
        const size_t width = g.hc * g.n_embd;
        if (!accepts(n - q) || (q && !incremental(dest)) || !main.on_chunk || capacity <= 0) {
            err = "invalid replica read";
            return false;
        }
        std::vector<std::pair<int64_t, int64_t>> ranges;
        const int64_t verified = mirrored;
        mirrored = 0; // interrupted reads must never validate stale helper pages
        if (q) {
            // Adjacent segments share the live helper session. Still export
            // every segment below so primary-side checkpoints remain complete.
            if (!carry && !transfer(dest, g, 0, q, true, verified, err)) return false;
        } else {
            strata::core::OnDevice on(st.dev);
            for (auto& layer : selector.layers) layer.valid = 0;
            strata::core::session_zero(st.ss, g, nullptr, (void*)st.stream);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "replica reset";
                return false;
            }
        }
        // Invalidate before any write, even if a cancellation prevents export.
        for (auto& layer : selector.layers) {
            layer.previous_pos = -1;
            layer.valid = std::min(layer.valid, size_t(q / g.idx_block * g.idx_key_dim) * sizeof(float));
        }
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double dual_ms = 0, state_ms = 0, draft_ms = 0;
        ranges.reserve(max_rows / capacity + 2);
        int64_t done = q;
#ifdef STRATA_WITH_LOOP
        const auto& adapter = strata::kernels::loop_adapter();
        bool thinking = loop_initial;
#endif
        // Keep both sessions live across tiles. Only the bounded host residual
        // buffer is recycled. Prefill::run drains the suffix before returning.
        for (int64_t base = q; base < n; base += max_rows) {
            const int64_t len = std::min(max_rows, n - base);
            ranges.clear();
            st.sp.should_stop = main.should_stop;
            st.sp.on_chunk = [&](const float* R, int64_t count, int64_t pos, std::string& e) {
                if (pos < base || count <= 0 || count > capacity || pos + count > base + len ||
                    cudaMemcpyAsync(rows + (pos - base) * width, R, count * width * sizeof(float),
                                    cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) {
                    e = "replica residual";
                    return false;
                }
                ranges.emplace_back(pos, count);
                return true;
            };
            const auto start = base != q ? Clock::now() : begin;
            main.set_stage(0, st.lb, &st.sp);
#ifdef STRATA_WITH_LOOP
            if (adapter.loaded()) {
                // Set after linking so T=1 bypass and T=2 coda gating reach
                // both paths, including a </think> in an earlier tile.
                main.set_loop_request(loop_passes, loop_omega, loop_thinking, thinking);
                if (base + len < n)
                    thinking = strata::kernels::loop_think_state_after(
                        ids + base, len, adapter.think_start_id, adapter.think_end_id, thinking);
            }
#endif
            if (len < 8192 || (q && len == 8192))
                main.force_chunk(std::min<int64_t>(capacity, ((len + 511) / 512) * 128), false, true);
            const bool ok = main.run(ids + base, len, base, err);
            main.set_stage(0, g.n_layers, nullptr);
            st.sp.on_chunk = nullptr;
            st.sp.should_stop = nullptr;
            {
                strata::core::OnDevice on(st.dev);
                if (cudaStreamSynchronize(st.stream) != cudaSuccess) {
                    err = "replica residual download";
                    return false;
                }
            }
            if (!ok) return false;
            const auto sync = Clock::now();
            dual_ms += ms(start, sync);
            if (base + len == n && !transfer(dest, g, q, n, false, 0, err)) return false;
            const auto draft = Clock::now();
            state_ms += ms(sync, draft);
            // Both draft_kv and MtpDrafter::prefill(sync=true) consume R
            // before returning. Only the other slot may have an upload in flight.
            auto enqueue = [&](size_t i) {
                const auto [pos, count] = ranges[i];
                auto* src = rows + (pos - base) * width;
                const size_t bytes = count * width * sizeof(float);
                auto rc = second ? cudaMemcpyAsync(i % 2 ? second : staging, src, bytes,
                                                   cudaMemcpyHostToDevice, upload_stream)
                                 : cudaMemcpy(staging, src, bytes, cudaMemcpyHostToDevice);
                if (rc != cudaSuccess) err = "replica draft upload";
                return rc == cudaSuccess;
            };
            if (second && !ranges.empty() && !enqueue(0)) return false;
            for (size_t i = 0; i < ranges.size(); ++i) {
                const auto [pos, count] = ranges[i];
                if (second && cudaStreamSynchronize(upload_stream) != cudaSuccess) {
                    err = "replica draft upload completion";
                    return false;
                }
                if (pos != done) { err = "replica residual order"; return false; }
                if (second ? (i + 1 < ranges.size() && !enqueue(i + 1)) : !enqueue(i)) return false;
                replay = pos + count < n;
                const bool pass = main.on_chunk(second && i % 2 ? second : staging, count, pos, err);
                replay = false;
                if (!pass) {
                    if (second) (void)cudaStreamSynchronize(upload_stream);
                    return false;
                }
                done += count;
            }
            if (done != base + len) {
                err = "replica truncated";
                return false;
            }
            draft_ms += ms(draft, Clock::now());
        }
        if (incremental(dest) && n <= mirror_limit) mirrored = n;
        std::fprintf(stderr, "hybrid: %lld rows, dual %.1f ms, state %.1f ms, draft %.1f ms, GPU0 decode\n",
                     (long long)(n - q), dual_ms, state_ms, draft_ms);
        return true;
    }
};
