// The GPU the engine runs on, runtime capability probing, and Intel Arc Linux driver safety guards.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ink {

enum class ArcTier {
    Unknown = 0,
    XeHPG_Alchemist,
    Xe2_Battlemage,
    Xe3_Celestial,
};

struct DeviceInfo {
    std::string name;
    std::string backend;
    std::string drm_driver;       // "xe", "i915", or "unknown"
    uint32_t pci_device_id = 0;   // Intel PCI device ID (e.g. 0xe20b for B580)
    ArcTier tier = ArcTier::Unknown;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;      // Sysman free_memory, or /proc/self/fdinfo fallback
    uint64_t max_alloc_bytes = 0;
    uint32_t compute_units = 0;
    uint32_t xe_cores = 0;
    bool has_2d_block_io = false;
    std::string sub_group_sizes;
};

const char * arc_tier_name(ArcTier t);

// Picks the Level Zero GPU (Intel Arc) in a dedicated per-card sycl::context(dev) to avoid Intel xe's
// multi-device 1:1 host-RAM mirroring trap.
sycl::queue make_queue(bool profiling = false);
DeviceInfo describe(const sycl::device & dev);

// Startup-only driver safety helpers (zero hot-path cost):
// 1) Chunked compute-kernel zeroing (<= 256 MiB/chunk) avoiding Intel xe multi-GiB blitter CAT resets.
void big_fill_zero(sycl::queue & q, void * ptr, size_t bytes);
// 2) 2 MiB VRAM page-alias self-test for large allocations (>= 64 MiB), verifying unique 2 MiB physical pages.
void check_vram_aliasing(sycl::queue & q, void * ptr, size_t bytes);
// 3) 20 ms teardown drain preventing Intel copy-engine resets on rapid release/reopen cycles.
void drain_on_teardown(sycl::queue & q);

}  // namespace ink
