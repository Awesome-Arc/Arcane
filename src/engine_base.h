// Load-time model architecture abstraction for Arcane.
// Dispatches once per token/prefill call at the C API boundary (~1 ns) while keeping every
// architecture's GPU kernels, SYCL command graphs, and memory layouts completely specialized.
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink {

class GgufFile;
class FastEngine;
class Model;

class EngineBase {
public:
    virtual ~EngineBase() = default;

    virtual const char * arch_name() const = 0;
    virtual int n_vocab() const = 0;
    virtual int prefill_chunk() const = 0;
    virtual int n_ctx() const = 0;
    virtual int kv_bits() const = 0;

    virtual const std::vector<float> & prefill(const std::vector<int> & tokens, int pos0) = 0;
    virtual const std::vector<float> & step(int token, int pos) = 0;
    virtual int step_argmax(int token, int pos) = 0;
    virtual int step_sample(int token, int pos, float temp, uint64_t seed) = 0;

    virtual const std::vector<float> & verify(const std::vector<int> & tokens, int pos0) = 0;
    virtual std::vector<int32_t> verify_argmax(const std::vector<int> & tokens, int pos0) = 0;
    virtual std::array<int, 2> verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) = 0;
    virtual const std::vector<float> & draft(int token, int pos, int n_pass) = 0;
    virtual void commit(int keep) = 0;

    virtual int save(int id, int pos) = 0;
    virtual int restore(int id) = 0;
    virtual int stash(int src, int dst) = 0;
    virtual int drop(int id) = 0;

    // Optional Inkling-specific accessors for DSpark / DFlash2 drafters (nullptr on non-Inkling arches)
    virtual Model * inkling_model() { return nullptr; }
    virtual FastEngine * inkling_engine() { return nullptr; }
    virtual bool has_zero_snapshot(int id) const { (void) id; return false; }
};

// Load-time factory: inspects GGUF general.architecture and constructs the matching specialized engine.
std::unique_ptr<EngineBase> open_engine_for_gguf(sycl::queue & q, const GgufFile & file, int n_ctx, int prompt_chunk, int kv_bits);

}  // namespace ink
