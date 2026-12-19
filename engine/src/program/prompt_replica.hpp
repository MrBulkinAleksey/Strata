// Optional HIP Qwen4 prompt-only suffix. The main GPU keeps a complete decode cache.
struct PromptReplica {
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
    ~PromptReplica() {
        if (staging) (void)cudaFree(staging);
        if (rows) (void)cudaFreeHost(rows);
        if (state_buf) (void)cudaFreeHost(state_buf);
        strata::core::OnDevice on(stage.dev);
        if (stage.stream) (void)cudaStreamDestroy(stage.stream);
        if (session_buf) (void)cudaFree(session_buf);
        if (stage.arena) (void)cudaFree(stage.arena);
    }

    bool setup(const strata::core::ModelGeometry& g, int64_t context, int64_t k, strata::core::ExpertCache& primary,
               int64_t chunk, std::string& err) {
        auto& st = stage;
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
            if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&session_buf, strata::core::session_bytes(g, context, k, st.lb, st.le)) != cudaSuccess ||
                !strata::core::session_init(g, context, k, session_buf, st.ss, st.lb, st.le)) {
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
        st.sp.set_stage(st.lb, st.le, nullptr);
        std::fprintf(stderr, "hybrid: replicated %zu experts, layers %lld..%lld on GPU1, decode on GPU0\n",
                     sizes.size(), (long long)st.lb, (long long)st.le - 1);
        return true;
    }

    bool transfer(strata::core::SessionState& dest, const strata::core::ModelGeometry& g, int64_t n, std::string& err) {
        using namespace strata::core;
        auto& src = stage.ss;
        // A normal checkpoint spans the entire session. Only copy the remote
        // suffix here. Leave the primary PLE, history and prefix in place.
        ConversationStateSizes z;
        if (!conversation_session_sizes(g, src, z, err)) return false;
        if (src.qsa_ord0 + src.qsa_alloc != dest.qsa_alloc || src.gdn_ord0 + src.gdn_alloc != dest.gdn_alloc ||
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
        auto move = [&](void* dst, const void* from, size_t bytes) {
            if (!bytes) return true;
            if (bytes > state_bytes) {
                err = "replica state buffer too small";
                return false;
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
              const int64_t* ids, int64_t n, std::string& err) {
        const auto begin = std::chrono::steady_clock::now();
        auto& st = stage;
        const size_t width = g.hc * g.n_embd;
        if (!accepts(n) || !main.on_chunk || capacity <= 0) {
            err = "invalid replica read";
            return false;
        }
        std::vector<std::pair<int64_t, int64_t>> ranges;
        {
            strata::core::OnDevice on(st.dev);
            strata::core::session_zero(st.ss, g, nullptr, (void*)st.stream);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "replica reset";
                return false;
            }
        }
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double dual_ms = 0, state_ms = 0, draft_ms = 0;
        ranges.reserve(max_rows / capacity + 2);
        int64_t done = 0;
        // Keep both sessions live across tiles. Only the bounded host residual
        // buffer is recycled. Prefill::run drains the suffix before returning.
        for (int64_t base = 0; base < n; base += max_rows) {
            const int64_t len = std::min(max_rows, n - base);
            ranges.clear();
            st.sp.should_stop = main.should_stop;
            st.sp.on_chunk = [&](const float* R, int64_t count, int64_t pos, std::string& e) {
                if (pos < base || count <= 0 || count > capacity || pos + count > base + len ||
                    cudaMemcpy(rows + (pos - base) * width, R, count * width * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    e = "replica residual";
                    return false;
                }
                ranges.emplace_back(pos, count);
                return true;
            };
            const auto start = base ? Clock::now() : begin;
            main.set_stage(0, st.lb, &st.sp);
            const bool ok = main.run(ids + base, len, base, err);
            main.set_stage(0, g.n_layers, nullptr);
            st.sp.on_chunk = nullptr;
            st.sp.should_stop = nullptr;
            if (!ok) return false;
            const auto sync = Clock::now();
            dual_ms += ms(start, sync);
            if (base + len == n && !transfer(dest, g, n, err)) return false;
            const auto draft = Clock::now();
            state_ms += ms(sync, draft);
            for (auto [pos, count] : ranges) {
                if (pos != done || cudaMemcpy(staging, rows + (pos - base) * width, count * width * sizeof(float),
                                              cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "replica draft upload";
                    return false;
                }
                // Only the final callback has a complete primary session.
                replay = pos + count < n;
                const bool pass = main.on_chunk(staging, count, pos, err);
                replay = false;
                if (!pass) return false;
                done += count;
            }
            if (done != base + len) {
                err = "replica truncated";
                return false;
            }
            draft_ms += ms(draft, Clock::now());
        }
        std::fprintf(stderr, "hybrid: %lld rows, dual %.1f ms, state %.1f ms, draft %.1f ms, GPU0 decode\n",
                     (long long)n, dual_ms, state_ms, draft_ms);
        return true;
    }
};
