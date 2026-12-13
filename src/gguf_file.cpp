#include "gguf_file.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ink {

const TypeInfo * type_info(uint32_t type) {
    // block sizes from ggml/src/ggml-common.h
    static const std::map<uint32_t, TypeInfo> table = {
        {0, {"F32", 1, 4}},        {1, {"F16", 1, 2}},        {2, {"Q4_0", 32, 18}},     {3, {"Q4_1", 32, 20}},
        {6, {"Q5_0", 32, 22}},     {7, {"Q5_1", 32, 24}},     {8, {"Q8_0", 32, 34}},     {10, {"Q2_K", 256, 84}},
        {11, {"Q3_K", 256, 110}},  {12, {"Q4_K", 256, 144}},  {13, {"Q5_K", 256, 176}},  {14, {"Q6_K", 256, 210}},
        {16, {"IQ2_XXS", 256, 66}}, {17, {"IQ2_XS", 256, 74}}, {18, {"IQ3_XXS", 256, 98}}, {19, {"IQ1_S", 256, 50}},
        {20, {"IQ4_NL", 32, 18}},  {21, {"IQ3_S", 256, 110}}, {22, {"IQ2_S", 256, 82}},  {23, {"IQ4_XS", 256, 136}},
        {29, {"IQ1_M", 256, 56}},  {30, {"BF16", 1, 2}},      {39, {"MXFP4", 32, 17}},   {40, {"NVFP4", 64, 36}},
        {42, {"Q2_0", 64, 18}},    {43, {"F8_E4M3", 1, 1}},
    };
    auto it = table.find(type);
    return it == table.end() ? nullptr : &it->second;
}

int64_t GgufValue::as_int() const {
    switch (kind) {
        case U64: return (int64_t) u;
        case I64: return i;
        case F64: return (int64_t) f;
        case BOOL: return b;
        default: throw std::runtime_error("gguf: value is not numeric");
    }
}

double GgufValue::as_float() const {
    switch (kind) {
        case U64: return (double) u;
        case I64: return (double) i;
        case F64: return f;
        case BOOL: return b;
        default: throw std::runtime_error("gguf: value is not numeric");
    }
}

namespace {

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;

    void need(size_t n) const {
        if ((size_t) (end - p) < n) throw std::runtime_error("gguf: truncated file");
    }
    template <typename T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need(n);
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
};

GgufValue read_value(Cursor & c, uint32_t t) {
    GgufValue v;
    switch (t) {
        case 0: v.kind = GgufValue::U64; v.u = c.read<uint8_t>(); break;
        case 1: v.kind = GgufValue::I64; v.i = c.read<int8_t>(); break;
        case 2: v.kind = GgufValue::U64; v.u = c.read<uint16_t>(); break;
        case 3: v.kind = GgufValue::I64; v.i = c.read<int16_t>(); break;
        case 4: v.kind = GgufValue::U64; v.u = c.read<uint32_t>(); break;
        case 5: v.kind = GgufValue::I64; v.i = c.read<int32_t>(); break;
        case 6: v.kind = GgufValue::F64; v.f = c.read<float>(); break;
        case 7: v.kind = GgufValue::BOOL; v.b = c.read<uint8_t>() != 0; break;
        case 8: v.kind = GgufValue::STRING; v.s = c.str(); break;
        case 9: {
            v.kind = GgufValue::ARRAY;
            const uint32_t et = c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            v.arr.reserve(n);
            for (uint64_t k = 0; k < n; ++k) v.arr.push_back(read_value(c, et));
            break;
        }
        case 10: v.kind = GgufValue::U64; v.u = c.read<uint64_t>(); break;
        case 11: v.kind = GgufValue::I64; v.i = c.read<int64_t>(); break;
        case 12: v.kind = GgufValue::F64; v.f = c.read<double>(); break;
        default: throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
    }
    return v;
}

}  // namespace

void GgufFile::load_shard(const std::string & path, int shard_idx, bool load_meta) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st {};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("gguf: cannot stat " + path); }
    const uint64_t fsize = (uint64_t) st.st_size;
    void * map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { ::close(fd); throw std::runtime_error("gguf: mmap failed for " + path); }
    shards_.push_back(Shard{map, fd, fsize, path});
    size_ += fsize;

    const uint8_t * base = (const uint8_t *) map;
    Cursor c{base, base + fsize};
    if (c.read<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);  // "GGUF"
    const uint32_t version = c.read<uint32_t>();
    if (version != 3) throw std::runtime_error("gguf: unsupported version " + std::to_string(version));
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();

    uint64_t align = 32;
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = c.str();
        const uint32_t t = c.read<uint32_t>();
        GgufValue val = read_value(c, t);
        if (key == "general.alignment") align = (uint64_t) val.as_int();
        if (load_meta) meta_[std::move(key)] = std::move(val);
    }

    const size_t first_idx = tensors_.size();
    tensors_.reserve(first_idx + n_tensors);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        GgufTensor t;
        t.name = c.str();
        t.n_dims = c.read<uint32_t>();
        if (t.n_dims > 4) throw std::runtime_error("gguf: tensor " + t.name + " has more than 4 dims");
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) c.read<uint64_t>();
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        t.shard_idx = shard_idx;
        const TypeInfo * ti = type_info(t.type);
        if (!ti) throw std::runtime_error("gguf: tensor " + t.name + " has unsupported type " + std::to_string(t.type));
        if (t.ne[0] % ti->block_elems) throw std::runtime_error("gguf: tensor " + t.name + " row is not a whole number of blocks");
        t.n_bytes = (uint64_t) (t.n_elements() / ti->block_elems) * ti->block_bytes;
        by_name_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }

    const uint64_t header = (uint64_t) (c.p - base);
    const uint64_t data_start = (header + align - 1) / align * align;
    for (size_t i = first_idx; i < tensors_.size(); ++i) {
        auto & t = tensors_[i];
        t.file_offset = data_start + t.offset;
        if (t.file_offset + t.n_bytes > fsize) throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        t.data = base + t.file_offset;
    }
}

GgufFile::GgufFile(const std::string & path) {
    try {
        load_shard(path, 0, true);
        const GgufValue * sc = find("split.count");
        const int split_count = sc ? (int) sc->as_int() : 1;
        if (split_count > 1) {
            const GgufValue * sn = find("split.no");
            if (sn && sn->as_int() != 0)
                throw std::runtime_error("gguf: open shard 00001-of-NNNNN, got split.no=" + std::to_string(sn->as_int()));
            // Replace trailing "-00001-of-NNNNN.gguf" with each shard index 2..split_count
            char expected_suffix[64];
            std::snprintf(expected_suffix, sizeof(expected_suffix), "-%05d-of-%05d.gguf", 1, split_count);
            const std::string sfx(expected_suffix);
            if (path.size() <= sfx.size() || path.compare(path.size() - sfx.size(), sfx.size(), sfx) != 0)
                throw std::runtime_error("gguf: split file path does not end with " + sfx + ": " + path);
            const std::string prefix = path.substr(0, path.size() - sfx.size());
            for (int idx = 1; idx < split_count; ++idx) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", idx + 1, split_count);
                load_shard(prefix + buf, idx, false);
            }
            if (const GgufValue * stc = find("split.tensors.count"); stc && (uint64_t) stc->as_int() != tensors_.size()) {
                throw std::runtime_error("gguf: split.tensors.count mismatch (" + std::to_string(tensors_.size()) +
                                         " loaded vs " + std::to_string(stc->as_int()) + " expected)");
            }
        }
    } catch (...) {
        for (auto & s : shards_) {
            if (s.map) munmap(s.map, s.size);
            if (s.fd >= 0) ::close(s.fd);
        }
        shards_.clear();
        throw;
    }
}

GgufFile::~GgufFile() {
    for (auto & s : shards_) {
        if (s.map) munmap(s.map, s.size);
        if (s.fd >= 0) ::close(s.fd);
    }
}

void GgufFile::release(const uint8_t * p, size_t n) const {
    if (!p || n == 0) return;
    for (const auto & s : shards_) {
        if (!s.map) continue;
        const uint8_t * base = (const uint8_t *) s.map;
        if (p < base || p >= base + s.size) continue;
        const size_t pg = 4096, off = (size_t) (p - base);
        const size_t a = (off + pg - 1) / pg * pg, b = (off + n) / pg * pg;  // whole pages inside the range only
        if (b <= a) return;
        madvise((void *) (base + a), b - a, MADV_DONTNEED);
        if (s.fd >= 0) posix_fadvise(s.fd, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
        return;
    }
}

const GgufValue * GgufFile::find(const std::string & key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

const GgufValue & GgufFile::get(const std::string & key) const {
    const GgufValue * v = find(key);
    if (!v) throw std::runtime_error("gguf: missing key " + key);
    return *v;
}

const GgufTensor * GgufFile::tensor(const std::string & name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace ink
