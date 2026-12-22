#pragma once
#include "strata/kernels/qsa.hpp"
#include <string>

namespace strata::core {
// Registered once during single-session setup. The capture records kernels
// against stable mailbox addresses, never HIP calls from a host callback.
struct ReplicaSelect {
    virtual bool record(const float* pooled, const float* dead, const float* queries,
                        const int32_t* steps, int n, int64_t blocks, int64_t cap,
                        const kernels::QsaShapes& s, int32_t* ids, void* stream) = 0;
    virtual bool failed(std::string& err) const = 0;
    virtual ~ReplicaSelect() = default;
};
inline ReplicaSelect* replica_select = nullptr;
} // namespace strata::core
