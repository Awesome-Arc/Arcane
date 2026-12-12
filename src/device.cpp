#include "device.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ink {

namespace {

struct DrmProbe {
    std::string driver = "unknown";
    uint32_t pci_id = 0;
};

DrmProbe probe_intel_drm() {
    DrmProbe out;
    DIR * dir = opendir("/sys/class/drm");
    if (!dir) return out;
    while (dirent * ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "card", 4) != 0 || std::strchr(ent->d_name, '-') != nullptr) continue;
        const std::string base = std::string("/sys/class/drm/") + ent->d_name + "/device";
        std::ifstream vf(base + "/vendor");
        std::string vendor;
        if (!vf || !(vf >> vendor) || vendor != "0x8086") continue;

        std::ifstream df(base + "/device");
        std::string dev_hex;
        if (df && (df >> dev_hex)) {
            out.pci_id = (uint32_t) std::strtoul(dev_hex.c_str(), nullptr, 16);
        }
        char link_buf[512] = {};
        const ssize_t n = readlink((base + "/driver").c_str(), link_buf, sizeof(link_buf) - 1);
        if (n > 0) {
            link_buf[n] = '\0';
            const char * slash = std::strrchr(link_buf, '/');
            out.driver = slash ? std::string(slash + 1) : std::string(link_buf);
        }
        // Prefer discrete Battlemage/Alchemist over iGPU if multiple Intel cards exist.
        if ((out.pci_id >= 0xE200u && out.pci_id <= 0xE2FFu) || (out.pci_id >= 0x5690u && out.pci_id <= 0x56CFu)) {
            break;
        }
    }
    closedir(dir);
    return out;
}

uint64_t own_drm_local_bytes() {
    DIR * dir = opendir("/proc/self/fdinfo");
    if (!dir) return 0;
    uint64_t max_bytes = 0;
    while (dirent * ent = readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        std::ifstream f(std::string("/proc/self/fdinfo/") + ent->d_name);
        if (!f) continue;
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("drm-total-local0:", 0) == 0 || line.rfind("drm-total-vram0:", 0) == 0 ||
                line.rfind("drm-resident-vram0:", 0) == 0) {
                const char * p = line.c_str() + line.find(':') + 1;
                unsigned long long val = 0;
                char unit[16] = {};
                if (std::sscanf(p, "%llu %15s", &val, unit) >= 1) {
                    uint64_t bytes = val;
                    if (std::strncmp(unit, "KiB", 3) == 0) bytes <<= 10;
                    else if (std::strncmp(unit, "MiB", 3) == 0) bytes <<= 20;
                    else if (std::strncmp(unit, "GiB", 3) == 0) bytes <<= 30;
                    if (bytes > max_bytes) max_bytes = bytes;
                }
            }
        }
    }
    closedir(dir);
    return max_bytes;
}

ArcTier classify_tier(uint32_t pci_id, const std::string & name, const std::vector<size_t> & sgs) {
    if ((pci_id >= 0xE200u && pci_id <= 0xE2FFu) || (pci_id >= 0x6480u && pci_id <= 0x64FFu)) {
        return ArcTier::Xe2_Battlemage;
    }
    if (pci_id >= 0x5690u && pci_id <= 0x56CFu) {
        return ArcTier::XeHPG_Alchemist;
    }
    if (pci_id >= 0xB080u && pci_id <= 0xB0FFu) {
        return ArcTier::Xe3_Celestial;
    }
    if (name.find("B570") != std::string::npos || name.find("B580") != std::string::npos ||
        name.find("B50") != std::string::npos || name.find("B60") != std::string::npos ||
        name.find("B70") != std::string::npos || name.find("140V") != std::string::npos) {
        return ArcTier::Xe2_Battlemage;
    }
    if (name.find("A380") != std::string::npos || name.find("A580") != std::string::npos ||
        name.find("A750") != std::string::npos || name.find("A770") != std::string::npos) {
        return ArcTier::XeHPG_Alchemist;
    }
    bool has8 = false, has16 = false;
    for (size_t s : sgs) {
        if (s == 8) has8 = true;
        if (s == 16) has16 = true;
    }
    if (has16 && !has8) return ArcTier::Xe2_Battlemage;
    if (has8) return ArcTier::XeHPG_Alchemist;
    return ArcTier::Unknown;
}

}  // namespace

const char * arc_tier_name(ArcTier t) {
    switch (t) {
        case ArcTier::XeHPG_Alchemist: return "Xe-HPG (Alchemist)";
        case ArcTier::Xe2_Battlemage:  return "Xe2 (Battlemage/LNL)";
        case ArcTier::Xe3_Celestial:   return "Xe3 (Celestial/PTL)";
        default:                       return "Unknown";
    }
}

sycl::queue make_queue(bool profiling) {
    // must be set before the runtime initialises Level Zero
    setenv("ZES_ENABLE_SYSMAN", "1", 0);

    // ARCANGEL_DEVICE / ARCANE_DEVICE=n picks the n-th Level Zero GPU; otherwise the largest VRAM GPU.
    std::vector<sycl::device> gpus;
    for (const auto & dev : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(dev);
    if (gpus.empty()) throw std::runtime_error("no Level Zero GPU found (is intel-compute-runtime installed?)");
    size_t pick = 0;
    const char * env_dev = getenv("ARCANE_DEVICE");
    if (!env_dev) env_dev = getenv("ARCANGEL_DEVICE");
    if (env_dev) {
        pick = (size_t) atoi(env_dev);
        if (pick >= gpus.size()) throw std::runtime_error("ARCANE_DEVICE=" + std::string(env_dev) + ": only " +
                                                          std::to_string(gpus.size()) + " Level Zero GPU(s)");
    } else {
        for (size_t i = 1; i < gpus.size(); ++i)
            if (gpus[i].get_info<sycl::info::device::global_mem_size>() >
                gpus[pick].get_info<sycl::info::device::global_mem_size>())
                pick = i;
    }
    const sycl::device & dev = gpus[pick];
    // Dedicated per-card sycl::context(dev): avoids Intel xe 1:1 host-RAM mirroring on multi-device contexts.
    sycl::context ctx(dev);
    if (profiling) return sycl::queue(ctx, dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    return sycl::queue(ctx, dev, {sycl::property::queue::in_order{}});
}

DeviceInfo describe(const sycl::device & dev) {
    DeviceInfo d;
    d.name = dev.get_info<sycl::info::device::name>();
    d.backend = dev.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "other";
    d.total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    d.max_alloc_bytes = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    d.compute_units = dev.get_info<sycl::info::device::max_compute_units>();

    const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    for (size_t s : sgs) {
        d.sub_group_sizes += (d.sub_group_sizes.empty() ? "" : ",") + std::to_string(s);
    }

    const DrmProbe drm = probe_intel_drm();
    d.drm_driver = drm.driver;
    d.pci_device_id = drm.pci_id;
    d.tier = classify_tier(d.pci_device_id, d.name, sgs);
    d.xe_cores = d.compute_units >= 8 ? d.compute_units / 8 : d.compute_units;
    d.has_2d_block_io = (d.tier == ArcTier::Xe2_Battlemage || d.tier == ArcTier::Xe3_Celestial);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    const bool integrated = dev.get_info<sycl::info::device::host_unified_memory>();
#pragma clang diagnostic pop
    if (!integrated && dev.has(sycl::aspect::ext_intel_free_memory)) {
        d.free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    }
    // /proc/self/fdinfo fallback when Sysman reports 0 or i915 over-reports free VRAM.
    if (!integrated && (d.free_bytes == 0 || d.drm_driver == "i915")) {
        const uint64_t used = own_drm_local_bytes();
        if (used > 0 && used < d.total_bytes) {
            const uint64_t est_free = d.total_bytes - used;
            if (d.free_bytes == 0 || est_free < d.free_bytes) d.free_bytes = est_free;
        }
    }
    return d;
}

void big_fill_zero(sycl::queue & q, void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    constexpr size_t kChunk = 256ull << 20;  // <= 256 MiB per kernel launch to avoid xe blitter CAT resets
    uint8_t * base = static_cast<uint8_t *>(ptr);
    size_t off = 0;
    while (off < bytes) {
        const size_t n = std::min(kChunk, bytes - off);
        const size_t n16 = n / 16;
        uint8_t * dst = base + off;
        if (n16 > 0) {
            const size_t wg = 256;
            const size_t grid = ((n16 + wg - 1) / wg) * wg;
            q.parallel_for(sycl::nd_range<1>(grid, wg), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_linear_id();
                if (i < n16) sycl::vec<uint8_t, 16>(0).store(i, dst);
            });
        }
        const size_t rem = n % 16;
        if (rem > 0) {
            const size_t tail = n16 * 16;
            q.single_task([=] {
                for (size_t i = 0; i < rem; ++i) dst[tail + i] = 0;
            });
        }
        off += n;
    }
}

void check_vram_aliasing(sycl::queue & q, void * ptr, size_t bytes) {
    constexpr size_t kPage = 2ull << 20;  // 2 MiB GPU huge-page boundary
    constexpr size_t kMinTest = 64ull << 20;
    if (!ptr || bytes < kMinTest) return;
    if (const char * e = getenv("ARCANE_SKIP_ALIAS_CHECK"); e && std::string(e) == "1") return;

    const size_t n_pages = bytes / kPage;
    if (n_pages < 2) return;

    uint64_t * base = static_cast<uint64_t *>(ptr);
    constexpr size_t kStride = kPage / sizeof(uint64_t);
    constexpr uint64_t kMagic = 0xA2C4E60813579BDFull;

    // 1) Tag word 0 of every 2 MiB page with a unique signature via EU compute kernel.
    const size_t wg = 64;
    const size_t grid = ((n_pages + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(grid, wg), [=](sycl::nd_item<1> it) {
        const size_t p = it.get_global_linear_id();
        if (p < n_pages) base[p * kStride] = kMagic ^ (uint64_t) p;
    });

    // 2) Overwrite page 0 word 0 with a sentinel via copy engine; any aliased page will corrupt.
    const uint64_t sentinel = ~kMagic;
    q.memcpy(base, &sentinel, sizeof(uint64_t));

    // 3) Verify pages [1, n_pages) still hold their exact unique tag.
    uint32_t * bad = sycl::malloc_device<uint32_t>(1, q);
    q.fill(bad, 0u, 1);
    q.parallel_for(sycl::nd_range<1>(grid, wg), [=](sycl::nd_item<1> it) {
        const size_t p = it.get_global_linear_id();
        if (p >= 1 && p < n_pages) {
            if (base[p * kStride] != (kMagic ^ (uint64_t) p)) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*bad)
                    .fetch_add(1u);
            }
            base[p * kStride] = 0;
        } else if (p == 0) {
            base[0] = 0;
        }
    });
    uint32_t bad_count = 0;
    q.memcpy(&bad_count, bad, sizeof(uint32_t)).wait();
    sycl::free(bad, q);

    if (bad_count > 0) {
        throw std::runtime_error("VRAM 2 MiB page-aliasing fault detected (" + std::to_string(bad_count) +
                                 " aliased page(s) in " + std::to_string(bytes >> 20) + " MiB allocation)");
    }
}

void drain_on_teardown(sycl::queue & q) {
    q.wait();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

}  // namespace ink
