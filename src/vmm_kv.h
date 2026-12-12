// 2 MiB Level Zero hardware-MMU virtual paged KV backing store for head-major full-attention KV caches.
// Attention kernels receive plain linear pointers with zero page-table indirection while physical 2 MiB VRAM
// pages are committed lazily as sequence length grows. Zero link dependencies (loads libze_loader via dlopen).
#pragma once

#include <dlfcn.h>
#include <level_zero/ze_api.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

class VmmKvPool {
public:
    static constexpr size_t kMinPage = 2ull << 20;  // 2 MiB hardware huge page

    VmmKvPool() = default;
    VmmKvPool(const VmmKvPool &) = delete;
    VmmKvPool & operator=(const VmmKvPool &) = delete;

    ~VmmKvPool() { release(); }

    bool init(sycl::queue & q, int n_head_kv, size_t n_ctx, size_t row_bytes) {
        if (const char * e = getenv("ARCANE_VMM_KV"); e && std::string(e) == "0") return false;
        if (q.get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
        if (!load_api()) return false;

        q_ = &q;
        ctx_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        dev_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());

        size_t gran = 0;
        if (zeVirtualMemQueryPageSize_(ctx_, dev_, kMinPage, &gran) != ZE_RESULT_SUCCESS || gran == 0) return false;
        page_ = ((kMinPage + gran - 1) / gran) * gran;

        head_bytes_ = n_ctx * row_bytes;
        if (head_bytes_ == 0 || (head_bytes_ % page_) != 0) return false;

        // Probe reservation capability once before committing to VMM.
        void * probe = nullptr;
        if (zeVirtualMemReserve_(ctx_, nullptr, page_, &probe) != ZE_RESULT_SUCCESS) return false;
        zeVirtualMemFree_(ctx_, probe, page_);

        n_head_kv_ = n_head_kv;
        row_bytes_ = row_bytes;
        n_ctx_ = n_ctx;
        pages_per_head_ = head_bytes_ / page_;
        active_ = true;
        return true;
    }

    bool active() const { return active_; }
    size_t page_bytes() const { return page_; }
    size_t reserved_bytes() const { return total_reserved_; }
    size_t committed_bytes() const { return total_committed_; }
    size_t uncommitted_bytes() const { return total_reserved_ > total_committed_ ? total_reserved_ - total_committed_ : 0; }

    // Reserve one full-attention buffer (K or V) of size [n_head_kv][n_ctx][row_bytes] as a contiguous VA range.
    int8_t * reserve_slot_buffer() {
        const size_t total = (size_t) n_head_kv_ * head_bytes_;
        void * va = nullptr;
        const ze_result_t rc = zeVirtualMemReserve_(ctx_, nullptr, total, &va);
        if (rc != ZE_RESULT_SUCCESS || !va) {
            throw std::runtime_error("VMM zeVirtualMemReserve failed (code " + std::to_string((uint32_t) rc) + ")");
        }
        Buffer b;
        b.va = static_cast<uint8_t *>(va);
        b.total_bytes = total;
        b.heads.resize(n_head_kv_);
        bufs_.push_back(std::move(b));
        total_reserved_ += total;
        return static_cast<int8_t *>(va);
    }

    // Ensure physical 2 MiB pages are mapped for tokens [0, end_pos) across all reserved full-attention buffers & heads.
    void ensure_committed(int end_pos) {
        if (!active_ || end_pos <= committed_pos_) return;
        const size_t needed_bytes = (size_t) std::min<size_t>((size_t) end_pos, n_ctx_) * row_bytes_;
        const size_t need_pages = (needed_bytes + page_ - 1) / page_;
        if (need_pages <= committed_pages_) {
            committed_pos_ = end_pos;
            return;
        }

        // Fast check: map newly required pages for every buffer & KV head, clearing via compute kernel.
        std::vector<uint8_t *> to_clear;
        to_clear.reserve(bufs_.size() * (size_t) n_head_kv_ * (need_pages - committed_pages_));

        for (Buffer & b : bufs_) {
            for (int hh = 0; hh < n_head_kv_; ++hh) {
                auto & handles = b.heads[hh];
                while (handles.size() < need_pages) {
                    const size_t p_idx = handles.size();
                    ze_physical_mem_desc_t pdesc = {};
                    pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
                    pdesc.flags = 0;  // device-resident physical allocation
                    pdesc.size = page_;
                    ze_physical_mem_handle_t phys = nullptr;
                    ze_result_t rc = zePhysicalMemCreate_(ctx_, dev_, &pdesc, &phys);
                    if (rc != ZE_RESULT_SUCCESS || !phys) {
                        throw std::runtime_error("VMM zePhysicalMemCreate failed (code " + std::to_string((uint32_t) rc) + ")");
                    }
                    uint8_t * dst = b.va + (size_t) hh * head_bytes_ + p_idx * page_;
                    rc = zeVirtualMemMap_(ctx_, dst, page_, phys, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
                    if (rc != ZE_RESULT_SUCCESS) {
                        zePhysicalMemDestroy_(ctx_, phys);
                        throw std::runtime_error("VMM zeVirtualMemMap failed (code " + std::to_string((uint32_t) rc) + ")");
                    }
                    handles.push_back(phys);
                    total_committed_ += page_;
                    to_clear.push_back(dst);
                }
            }
        }

        // Clear newly mapped pages with a 128-GRF compute kernel (L0 copy/fill may misclassify VMM VA).
        for (uint8_t * ptr : to_clear) {
            clear_page(*q_, ptr, page_);
        }
        committed_pages_ = need_pages;
        committed_pos_ = (int) std::min<size_t>(committed_pages_ * page_ / row_bytes_, n_ctx_);
    }

    void release() {
        if (!active_) return;
        if (q_) {
            try { q_->wait(); } catch (...) {}
        }
        for (Buffer & b : bufs_) {
            for (int hh = 0; hh < n_head_kv_; ++hh) {
                auto & handles = b.heads[hh];
                for (size_t p_idx = 0; p_idx < handles.size(); ++p_idx) {
                    uint8_t * dst = b.va + (size_t) hh * head_bytes_ + p_idx * page_;
                    if (zeVirtualMemUnmap_) zeVirtualMemUnmap_(ctx_, dst, page_);
                    if (zePhysicalMemDestroy_) zePhysicalMemDestroy_(ctx_, handles[p_idx]);
                }
                handles.clear();
            }
            if (b.va && zeVirtualMemFree_) zeVirtualMemFree_(ctx_, b.va, b.total_bytes);
            b.va = nullptr;
        }
        bufs_.clear();
        total_reserved_ = 0;
        total_committed_ = 0;
        committed_pages_ = 0;
        committed_pos_ = 0;
        active_ = false;
        if (lib_) {
            dlclose(lib_);
            lib_ = nullptr;
        }
    }

private:
    struct Buffer {
        uint8_t * va = nullptr;
        size_t total_bytes = 0;
        std::vector<std::vector<ze_physical_mem_handle_t>> heads;
    };

    static void clear_page(sycl::queue & q, uint8_t * ptr, size_t bytes) {
        const size_t n16 = bytes / 16;
        const size_t wg = 256;
        const size_t grid = ((n16 + wg - 1) / wg) * wg;
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>, syclex::sub_group_size<16>};
        q.parallel_for(sycl::nd_range<1>(grid, wg), props, [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_linear_id();
            if (idx < n16) sycl::vec<uint8_t, 16>(0).store(idx, ptr);
        });
    }

    bool load_api() {
        lib_ = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) return false;
        auto sym = [&](const char * name) { return dlsym(lib_, name); };
        zeVirtualMemQueryPageSize_ = reinterpret_cast<decltype(&zeVirtualMemQueryPageSize)>(sym("zeVirtualMemQueryPageSize"));
        zeVirtualMemReserve_ = reinterpret_cast<decltype(&zeVirtualMemReserve)>(sym("zeVirtualMemReserve"));
        zeVirtualMemFree_ = reinterpret_cast<decltype(&zeVirtualMemFree)>(sym("zeVirtualMemFree"));
        zePhysicalMemCreate_ = reinterpret_cast<decltype(&zePhysicalMemCreate)>(sym("zePhysicalMemCreate"));
        zePhysicalMemDestroy_ = reinterpret_cast<decltype(&zePhysicalMemDestroy)>(sym("zePhysicalMemDestroy"));
        zeVirtualMemMap_ = reinterpret_cast<decltype(&zeVirtualMemMap)>(sym("zeVirtualMemMap"));
        zeVirtualMemUnmap_ = reinterpret_cast<decltype(&zeVirtualMemUnmap)>(sym("zeVirtualMemUnmap"));
        return zeVirtualMemQueryPageSize_ && zeVirtualMemReserve_ && zeVirtualMemFree_ &&
               zePhysicalMemCreate_ && zePhysicalMemDestroy_ && zeVirtualMemMap_ && zeVirtualMemUnmap_;
    }

    void * lib_ = nullptr;
    decltype(&zeVirtualMemQueryPageSize) zeVirtualMemQueryPageSize_ = nullptr;
    decltype(&zeVirtualMemReserve) zeVirtualMemReserve_ = nullptr;
    decltype(&zeVirtualMemFree) zeVirtualMemFree_ = nullptr;
    decltype(&zePhysicalMemCreate) zePhysicalMemCreate_ = nullptr;
    decltype(&zePhysicalMemDestroy) zePhysicalMemDestroy_ = nullptr;
    decltype(&zeVirtualMemMap) zeVirtualMemMap_ = nullptr;
    decltype(&zeVirtualMemUnmap) zeVirtualMemUnmap_ = nullptr;

    sycl::queue * q_ = nullptr;
    ze_context_handle_t ctx_ = nullptr;
    ze_device_handle_t dev_ = nullptr;
    bool active_ = false;
    int n_head_kv_ = 0;
    size_t row_bytes_ = 0;
    size_t n_ctx_ = 0;
    size_t head_bytes_ = 0;
    size_t page_ = kMinPage;
    size_t pages_per_head_ = 0;
    size_t committed_pages_ = 0;
    int committed_pos_ = 0;
    size_t total_reserved_ = 0;
    size_t total_committed_ = 0;
    std::vector<Buffer> bufs_;
};

}  // namespace ink
