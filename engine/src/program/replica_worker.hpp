// One primary session, one helper. Prefill and verify are mutually exclusive.
// The helper's pooled keys are shared between the two phases. Check actual
// bytes, since rollback and cache restore can change a same-length prefix.
struct ReplicaWorker final : strata::core::ReplicaSelect {
    static constexpr int limit = 8, width = 512, dim = 128, slots = 2051;
    struct alignas(64) Mail {
        uint32_t request[limit], error;
        int32_t steps[limit * 4];
        alignas(64) float payload[1 + dim + limit * width]; // ack, dead, queries
        alignas(64) int32_t result[limit * slots];
    };
    struct Layer {
        float* local;
        float* remote;
        uint8_t* cpu;
        std::vector<uint8_t> shadow;
        size_t valid = 0;
        uint64_t request_id = 0;
        int32_t previous_pos = -1;

        bool seed(size_t bytes, cudaStream_t stream, size_t immutable = 0) {
            // Compare in large runs. A changed tail needs one DMA, not a
            // complete index upload, even beyond the KV shadow's limit.
            size_t same = std::min(valid, bytes), at = std::min(same, immutable);
            while (at < same) {
                size_t len = std::min<size_t>(65536, same - at);
                if (std::memcmp(cpu + at, shadow.data() + at, len)) break;
                at += len;
            }
            if (at == bytes) return true;
            valid = at;
            if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(remote) + at, cpu + at, bytes - at,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) return false;
            remember(at, bytes);
            return true;
        }
        void remember(size_t at, size_t bytes) {
            if (at > valid) return;
            if (shadow.size() < bytes) shadow.resize(bytes);
            std::memcpy(shadow.data() + at, cpu + at, bytes - at);
            valid = bytes;
        }
    };
    std::vector<Layer> layers;
    Mail *host = nullptr, *mapped = nullptr;
    uint32_t* control = nullptr;
    float *scratch = nullptr;
    int device = -1;
    int64_t blocks = 0;
    cudaStream_t stream = nullptr;
    std::atomic<bool> stop{false}, broken{false};
    std::thread worker;
    bool worker_started = false;
    std::atomic<uint64_t> request_id{0};

    void close() {
        if (strata::core::replica_select == this) strata::core::replica_select = nullptr;
        stop.store(true);
        if (worker.joinable()) worker.join();
        if (stream && worker_started) {
            strata::core::OnDevice on(device);
            (void)cudaStreamSynchronize(stream);
        }
        worker_started = false;
        if (control) (void)cudaFree(control);
        if (host) (void)cudaFreeHost(host);
        if (scratch) {
            strata::core::OnDevice on(device);
            (void)cudaFree(scratch);
        }
        control = nullptr;
        host = nullptr;
        scratch = nullptr;
    }
    ~ReplicaWorker() override { close(); }

    bool start(GpuStage& st, const strata::core::ExternalIndices& ix, void* cpu) {
        device = st.dev;
        stream = st.stream;
        blocks = ix.stride / (dim * sizeof(float));
        for (int j = 0; j < ix.count; ++j) {
            auto& kv = st.ss.qsa_states[ix.first + j];
            if (kv.idx_pooled_rows < blocks - 1) return false;
            layers.push_back({ix.base + j * blocks * dim, kv.idx_pooled,
                              static_cast<uint8_t*>(cpu) + j * ix.stride, {}, 0});
        }
        for (auto& layer : layers) layer.shadow.reserve(ix.stride);
        const char* mode = std::getenv("STRATA_REPLICA_SELECT");
        if (mode && std::atoi(mode) == 0) return false;
        size_t bytes = layers.size() * sizeof(Mail);
        if (hipHostMalloc((void**)&host, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                          hipHostMallocPortable) != hipSuccess ||
            cudaHostGetDevicePointer((void**)&mapped, host, 0) != cudaSuccess ||
            cudaMalloc((void**)&control, 2 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(control, 0, 2 * sizeof(uint32_t)) != cudaSuccess) return false;
        std::memset(host, 0, bytes);
        {
            strata::core::OnDevice on(device);
            if (cudaMalloc((void**)&scratch, (1 + dim + limit * (width + 4 + slots + blocks)) *
                           sizeof(float)) != cudaSuccess) return false;
        }
        worker = std::thread([this] {
            if (cudaSetDevice(device) != cudaSuccess) broken.store(true);
            int idle = 0;
            while (!stop.load()) {
                bool worked = false;
                for (size_t j = 0; j < layers.size(); ++j) {
                    Mail& m = host[j];
                    for (int n = 1; n <= limit; ++n) {
                        auto* flag = m.request + n - 1;
                        if (!__atomic_load_n(flag, __ATOMIC_ACQUIRE)) continue;
                        worked = true;
                        if (!broken.load() && !select(layers[j], m, n)) broken.store(true);
                        __atomic_store_n(flag, 0u, __ATOMIC_RELEASE);
                        __atomic_store_n(reinterpret_cast<uint32_t*>(m.payload), 1u, __ATOMIC_RELEASE);
                    }
                }
                if (worked) idle = 0;
                else {
                    if (idle < 500) ++idle;
                    std::this_thread::sleep_for(std::chrono::microseconds(idle < 500 ? 20 : 1000));
                }
            }
        });
        worker_started = true;
        strata::core::replica_select = this;
        return true;
    }

    bool select(Layer& layer, Mail& m, int n) {
        using namespace strata::kernels;
        const auto shape = qsa_real_shapes();
        const int64_t active = int64_t(m.steps[(n - 1) * kStepCount + kStepNBid]) + 1;
        // Within a linear request, only the previous speculative window
        // and its partial block can have changed. Recheck the entire prefix
        // on a new request, backward seek or restore, including cache hits.
        const auto id = request_id.load();
        const int pos = m.steps[kStepPos];
        const size_t immutable = id && id == layer.request_id && layer.previous_pos >= 0 &&
                                 pos >= layer.previous_pos && pos - layer.previous_pos <= limit
                               ? size_t(layer.previous_pos / 4) * dim * sizeof(float) : 0;
        if (active <= 0 || active >= blocks ||
            !layer.seed(active * dim * sizeof(float), stream, immutable)) return false;
        layer.request_id = id;
        layer.previous_pos = pos;
        float* dead = scratch;
        float* q = dead + dim;
        auto* steps = reinterpret_cast<int32_t*>(q + n * width);
        auto* ids = steps + n * kStepCount;
        float* scores = reinterpret_cast<float*>(ids + n * slots);
        if (cudaMemcpyAsync(dead, m.payload + 1, (dim + n * width) * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(steps, m.steps, n * kStepCount * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        qsa_block_scores(layer.remote, dead, q, steps, n, blocks, shape, scores, stream);
        qsa_block_topk(scores, steps, n, blocks, slots, shape, ids, stream);
        return cudaMemcpyAsync(m.result, ids, n * slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream)
                   == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool record(const float* pooled, const float* dead, const float* q, const int32_t* steps, int n,
                int64_t max_blocks, int64_t cap, const strata::kernels::QsaShapes& s, int32_t* ids,
                void* ns) override {
        using namespace strata::kernels;
        if (n < 1 || n > limit || max_blocks != blocks || cap != slots || s.idx_dim != dim ||
            s.idx_n_head != 4 || s.idx_block != 4 || s.idx_top_k != 2048) return false;
        for (size_t j = 0; j < layers.size(); ++j) {
            if (pooled != layers[j].local) continue;
            Mail& m = mapped[j];
            if (cudaMemcpyAsync(host[j].steps, steps, n * kStepCount * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, (cudaStream_t)ns) != cudaSuccess) {
                broken.store(true);
                return false;
            }
            // Clear the previous ack in the same fenced publication as the
            // query. The worker clears request before it releases the ack.
            handoff_publish(m.payload, reinterpret_cast<float*>(control + 1), 1, dead, dim,
                            q, n * width, control, m.request + n - 1, ns);
            wait_handoff(reinterpret_cast<uint32_t*>(m.payload), 1, &m.error, 2000000000ull, ns);
            copy_i32_from_mapped(ids, m.result, n * slots, ns);
            return true;
        }
        return false;
    }
    bool failed(std::string& err) const override {
        for (size_t j = 0; j < layers.size(); ++j) {
            if (broken.load() || __atomic_load_n(&host[j].error, __ATOMIC_ACQUIRE)) {
                err = "GPU1 QSA selection failed or timed out, discard window and restart with STRATA_REPLICA_SELECT=0";
                return true;
            }
        }
        return false;
    }
};
