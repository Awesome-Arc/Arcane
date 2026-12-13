// Dedicated Level Zero Blitter Copy Engine (BCS) queue for overlapping H2D staging of offloaded
// expert weights with GPU compute during prefill. Loaded dynamically via dlopen("libze_loader.so.1")
// (zero link dependency) and guarded to run only on Linux xe drivers where a dedicated COPY && !COMPUTE
// command queue group is present (auto-disabled on i915 / Alchemist or when ARCANE_BCS=0).
#pragma once

#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "model.h"

namespace ink {

class BcsQueue {
public:
    static constexpr uint32_t kEventPoolSize = 512;

    explicit BcsQueue(sycl::queue & q) : ctx_(q.get_context()) {
        if (const char * e = std::getenv("ARCANE_BCS"); e && std::atoi(e) == 0) return;
        if (q.get_backend() != sycl::backend::ext_oneapi_level_zero) return;
        if (!has_xe_drm_driver()) return;

        lib_ = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) return;

        auto load = [&](auto & fn, const char * sym) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib_, sym));
            return fn != nullptr;
        };
        if (!load(fn_get_groups_, "zeDeviceGetCommandQueueGroupProperties") ||
            !load(fn_cl_create_, "zeCommandListCreateImmediate") ||
            !load(fn_cl_copy_, "zeCommandListAppendMemoryCopy") ||
            !load(fn_cl_sync_, "zeCommandListHostSynchronize") ||
            !load(fn_cl_destroy_, "zeCommandListDestroy") ||
            !load(fn_ep_create_, "zeEventPoolCreate") ||
            !load(fn_ep_destroy_, "zeEventPoolDestroy") ||
            !load(fn_ev_create_, "zeEventCreate") ||
            !load(fn_ev_reset_, "zeEventHostReset") ||
            !load(fn_ev_destroy_, "zeEventDestroy")) {
            return;
        }

        const auto dev = q.get_device();
        ze_dev_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        ze_ctx_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx_);

        uint32_t cnt = 0;
        if (fn_get_groups_(ze_dev_, &cnt, nullptr) != ZE_RESULT_SUCCESS || cnt == 0) return;
        std::vector<ze_command_queue_group_properties_t> props(cnt);
        for (auto & p : props) {
            std::memset(&p, 0, sizeof(p));
            p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        }
        if (fn_get_groups_(ze_dev_, &cnt, props.data()) != ZE_RESULT_SUCCESS) return;

        int bcs_ord = -1;
        for (uint32_t i = 0; i < cnt; ++i) {
            if ((props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                !(props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                bcs_ord = (int) i;
                break;
            }
        }
        if (bcs_ord < 0) return;

        ze_command_queue_desc_t qdesc{};
        qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qdesc.ordinal = (uint32_t) bcs_ord;
        qdesc.index = 0;
        qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (fn_cl_create_(ze_ctx_, ze_dev_, &qdesc, &cl_) != ZE_RESULT_SUCCESS || !cl_) return;

        ze_event_pool_desc_t epd{};
        epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        epd.count = kEventPoolSize;
        if (fn_ep_create_(ze_ctx_, &epd, 1, &ze_dev_, &ep_) != ZE_RESULT_SUCCESS || !ep_) {
            fn_cl_destroy_(cl_);
            cl_ = nullptr;
            return;
        }

        evs_.resize(kEventPoolSize, nullptr);
        for (uint32_t i = 0; i < kEventPoolSize; ++i) {
            ze_event_desc_t ed{};
            ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
            ed.index = i;
            ed.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
            ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
            if (fn_ev_create_(ep_, &ed, &evs_[i]) != ZE_RESULT_SUCCESS) {
                cleanup();
                return;
            }
        }
        ordinal_ = bcs_ord;
        ok_ = true;
        std::fprintf(stderr, "bcs: async blitter copy queue active (ordinal=%d, in-order)\n", ordinal_);
    }

    ~BcsQueue() { cleanup(); }
    BcsQueue(const BcsQueue &) = delete;
    BcsQueue & operator=(const BcsQueue &) = delete;

    bool ok() const { return ok_; }
    uint32_t avail() const { return ok_ ? (kEventPoolSize - used_) : 0; }

    static size_t tensor_bytes(const W & w) {
        const size_t rows = (size_t) w.ne[1] * w.ne[2];
        const size_t b0 = rows * w.row_bytes;
        const size_t b1 = w.aux ? rows * w.aux_row_bytes : 0;
        const size_t b2 = w.aux2 ? rows * w.aux2_row_bytes : 0;
        return b0 + b1 + b2;
    }

    static size_t expert_pair_bytes(const W & gu, const W & dn) {
        auto one = [](const W & w) {
            const size_t r = (size_t) w.ne[1];
            return r * (w.row_bytes + (w.aux ? w.aux_row_bytes : 0) + (w.aux2 ? w.aux2_row_bytes : 0));
        };
        return one(gu) + one(dn);
    }

    // Asynchronously copy experts [e0, e0 + cnt) of both `gu` and `dn` contiguously into `dst` on BCS.
    // Waits on-GPU on up to 2 SYCL events before starting; signals a fresh SYCL event when all planes finish.
    sycl::event copy_expert_slice_async(const W & gu, const W & dn, int e0, int cnt, uint8_t * dst,
                                        const sycl::event * wait0, const sycl::event * wait1,
                                        W & out_gu, W & out_dn) {
        auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
        struct Plane {
            void * d;
            const void * s;
            size_t n;
        };
        Plane planes[6];
        int np = 0;
        size_t off = 0;
        auto add_w = [&](const W & src, W & out) {
            out = src;
            out.ne[2] = cnt;
            const size_t r0 = (size_t) e0 * (size_t) src.ne[1];
            const size_t rc = (size_t) cnt * (size_t) src.ne[1];
            const size_t b0 = rc * src.row_bytes;
            out.p = dst + off;
            planes[np++] = {dst + off, src.p + r0 * src.row_bytes, b0};
            off += align256(b0);
            if (src.aux) {
                const size_t b1 = rc * src.aux_row_bytes;
                out.aux = dst + off;
                planes[np++] = {dst + off, src.aux + r0 * src.aux_row_bytes, b1};
                off += align256(b1);
            }
            if (src.aux2) {
                const size_t b2 = rc * src.aux2_row_bytes;
                out.aux2 = dst + off;
                planes[np++] = {dst + off, src.aux2 + r0 * src.aux2_row_bytes, b2};
                off += align256(b2);
            }
        };
        add_w(gu, out_gu);
        add_w(dn, out_dn);

        ze_event_handle_t waits[2];
        uint32_t nwait = 0;
        if (wait0) {
            keep_alive_.push_back(*wait0);
            waits[nwait++] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(keep_alive_.back());
        }
        if (wait1) {
            keep_alive_.push_back(*wait1);
            waits[nwait++] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(keep_alive_.back());
        }
        ze_event_handle_t sig = evs_[used_++];
        for (int i = 0; i < np; ++i) {
            const uint32_t nw = (i == 0) ? nwait : 0u;
            ze_event_handle_t * wp = nw ? waits : nullptr;
            ze_event_handle_t sp = (i + 1 == np) ? sig : nullptr;
            fn_cl_copy_(cl_, planes[i].d, planes[i].s, planes[i].n, sp, nw, wp);
        }
        return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
            {sig, sycl::ext::oneapi::level_zero::ownership::keep}, ctx_);
    }

    // Asynchronously copy all planes of `src` into `dst` on the BCS copy engine.
    // Waits (on-GPU) on up to 2 SYCL events before starting; returns a SYCL event signaled when all planes finish.
    sycl::event copy_tensor_async(const W & src, uint8_t * dst, const sycl::event * wait0,
                                  const sycl::event * wait1, W & out_w) {
        const size_t rows = (size_t) src.ne[1] * src.ne[2];
        const size_t b0 = rows * src.row_bytes;
        const size_t b1 = src.aux ? rows * src.aux_row_bytes : 0;
        const size_t b2 = src.aux2 ? rows * src.aux2_row_bytes : 0;

        out_w = src;
        out_w.p = dst;
        if (b1) out_w.aux = dst + b0;
        if (b2) out_w.aux2 = dst + b0 + b1;

        ze_event_handle_t waits[2];
        uint32_t nwait = 0;
        if (wait0) {
            keep_alive_.push_back(*wait0);
            waits[nwait++] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(keep_alive_.back());
        }
        if (wait1) {
            keep_alive_.push_back(*wait1);
            waits[nwait++] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(keep_alive_.back());
        }

        ze_event_handle_t sig = evs_[used_++];
        const bool p0_last = (b1 == 0 && b2 == 0);
        const bool p1_last = (b1 != 0 && b2 == 0);

        fn_cl_copy_(cl_, dst, src.p, b0, p0_last ? sig : nullptr, nwait, nwait ? waits : nullptr);
        if (b1) fn_cl_copy_(cl_, dst + b0, src.aux, b1, p1_last ? sig : nullptr, 0, nullptr);
        if (b2) fn_cl_copy_(cl_, dst + b0 + b1, src.aux2, b2, sig, 0, nullptr);

        return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
            {sig, sycl::ext::oneapi::level_zero::ownership::keep}, ctx_);
    }

    // Asynchronously copy a single contiguous buffer [src, src+bytes) -> dst on BCS.
    sycl::event copy_raw_async(void * dst, const void * src, size_t bytes, const sycl::event * wait0 = nullptr) {
        ze_event_handle_t w = nullptr;
        uint32_t nw = 0;
        if (wait0) {
            keep_alive_.push_back(*wait0);
            w = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(keep_alive_.back());
            nw = 1;
        }
        ze_event_handle_t sig = evs_[used_++];
        fn_cl_copy_(cl_, dst, src, bytes, sig, nw, nw ? &w : nullptr);
        return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
            {sig, sycl::ext::oneapi::level_zero::ownership::keep}, ctx_);
    }

    // Caller must ensure compute queue has finished waiting on all returned events before calling reset().
    void reset() {
        if (!ok_ || used_ == 0) return;
        fn_cl_sync_(cl_, UINT64_MAX);
        for (uint32_t i = 0; i < used_; ++i) fn_ev_reset_(evs_[i]);
        used_ = 0;
        keep_alive_.clear();
    }

private:
    static bool has_xe_drm_driver() {
        DIR * d = opendir("/sys/class/drm");
        if (!d) return true;  // fallback: rely on L0 copy queue group probe
        bool saw_xe = false, saw_i915 = false;
        while (auto * ent = readdir(d)) {
            if (std::strncmp(ent->d_name, "renderD", 7) != 0) continue;
            std::string link = std::string("/sys/class/drm/") + ent->d_name + "/device/driver";
            char buf[256];
            ssize_t n = readlink(link.c_str(), buf, sizeof(buf) - 1);
            if (n > 0) {
                buf[n] = '\0';
                const char * base = std::strrchr(buf, '/');
                const char * drv = base ? base + 1 : buf;
                if (std::strcmp(drv, "xe") == 0) saw_xe = true;
                else if (std::strcmp(drv, "i915") == 0) saw_i915 = true;
            }
        }
        closedir(d);
        return saw_xe || !saw_i915;
    }

    void cleanup() {
        if (cl_ && fn_cl_sync_) fn_cl_sync_(cl_, UINT64_MAX);
        keep_alive_.clear();
        for (auto e : evs_)
            if (e && fn_ev_destroy_) fn_ev_destroy_(e);
        evs_.clear();
        if (ep_ && fn_ep_destroy_) fn_ep_destroy_(ep_);
        ep_ = nullptr;
        if (cl_ && fn_cl_destroy_) fn_cl_destroy_(cl_);
        cl_ = nullptr;
        ok_ = false;
        used_ = 0;
    }

    sycl::context ctx_;
    void * lib_ = nullptr;
    ze_device_handle_t ze_dev_ = nullptr;
    ze_context_handle_t ze_ctx_ = nullptr;
    ze_command_list_handle_t cl_ = nullptr;
    ze_event_pool_handle_t ep_ = nullptr;
    std::vector<ze_event_handle_t> evs_;
    std::vector<sycl::event> keep_alive_;
    uint32_t used_ = 0;
    int ordinal_ = -1;
    bool ok_ = false;

    ze_result_t (*fn_get_groups_)(ze_device_handle_t, uint32_t *, ze_command_queue_group_properties_t *) = nullptr;
    ze_result_t (*fn_cl_create_)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_list_handle_t *) = nullptr;
    ze_result_t (*fn_cl_copy_)(ze_command_list_handle_t, void *, const void *, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t *) = nullptr;
    ze_result_t (*fn_cl_sync_)(ze_command_list_handle_t, uint64_t) = nullptr;
    ze_result_t (*fn_cl_destroy_)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*fn_ep_create_)(ze_context_handle_t, const ze_event_pool_desc_t *, uint32_t, ze_device_handle_t *, ze_event_pool_handle_t *) = nullptr;
    ze_result_t (*fn_ep_destroy_)(ze_event_pool_handle_t) = nullptr;
    ze_result_t (*fn_ev_create_)(ze_event_pool_handle_t, const ze_event_desc_t *, ze_event_handle_t *) = nullptr;
    ze_result_t (*fn_ev_reset_)(ze_event_handle_t) = nullptr;
    ze_result_t (*fn_ev_destroy_)(ze_event_handle_t) = nullptr;
};

}  // namespace ink
