// test_kvt_blocks.cpp -- block-tier KV ops on the CPU device, no model needed.
//
// Exercises Layer::block_begin/block_evict/block_prefetch/block_pin against a
// synthetic K/V stream, checking the packed slab, the host archive, the block
// index, the shifts, and pin protection. Build:
//   g++ -std=c++17 -O2 -I core core/engine.cpp core/test_kvt_blocks.cpp \
//       -o /tmp/nw-test-kvt-blocks -ldl
#include "forward.h"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace nw;

static int failures = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

static float first_float(Device & dev, const DeviceBuffer & buf, size_t tok_off) {
    std::vector<float> v(2, 0.0f);
    dev.get(buf, v.data(), tok_off * 32, 8);
    return v[0];
}

static void set_pos(Device & dev, DeviceBuffer & b, int pos) {
    std::vector<float> v(8, 0.0f);
    v[0] = float(pos);
    v[1] = float(pos + 1);
    dev.set(b, v.data(), 0, 32);
}

static void run_stream(Layer & L, Device & dev, int n, int block_size) {
    auto kb = dev.alloc(32);
    auto vb = dev.alloc(32);
    for (int pos = 0; pos < n; pos++) {
        const int bstart = (pos / block_size) * block_size;
        if (L.current_block_start != bstart) {
            L.block_end();
            const int total = std::min(block_size, n - bstart);
            CHECK(L.block_begin(bstart, total) >= 0);
        }
        set_pos(dev, *kb, pos);
        set_pos(dev, *vb, pos);
        L.kvt_advance(*kb, *vb);
    }
}

int main() {
    auto dev = nw::make_cpu_device();
    Layer L;
    L.dev = dev.get();
    L.kv_dim = 8;
    L.resident_tokens = 256;
    L.block_size = 64;
    L.block_mode = true;
    const size_t kv_b = 32;
    const size_t win_b = 256 * kv_b;
    L.k_slab = dev->alloc(win_b);
    L.v_slab = dev->alloc(win_b);
    L.shift_k = dev->alloc(win_b);
    L.shift_v = dev->alloc(win_b);
    L.host_k = dev->alloc(256 * kv_b);
    L.host_v = dev->alloc(256 * kv_b);
    L.kvt_reset();

    // 300 positions, window 256 (4 blocks of 64), block size 64.
    run_stream(L, *dev, 300, 64);
    CHECK(L.block_written == 236);                 // 4 resident blocks: 64+64+64+44
    CHECK(L.block_resident() == 4);
    CHECK(L.block_archived() == 1);
    CHECK(L.block_evict_count() == 1);
    CHECK(!L.resident_order().empty());
    CHECK(L.block_map.count(0) == 1);
    CHECK(L.block_map[0].host_offset == 0);
    CHECK(L.block_map[0].slab_offset == -1);
    CHECK(L.block_map.count(256) == 1);
    CHECK(L.block_map[256].slab_offset == 192);
    CHECK(*L.resident_order().begin() == 64);
    CHECK(*L.resident_order().rbegin() == 256);
    // The archived block 0 is in the host at 0; the resident block 64 shifted to 0.
    CHECK(first_float(*dev, *L.host_k, 0) == 0.0f);
    CHECK(first_float(*dev, *L.k_slab, 0) == 64.0f);
    CHECK(first_float(*dev, *L.k_slab, 192) == 256.0f);
    CHECK(L.block_archive_bytes() == 64 * 32);
    CHECK(L.block_resident_bytes() == 236 * 32);

    // Evict the oldest resident (block 64); it goes to the host after block 0.
    CHECK(L.block_evict(64));
    CHECK(L.block_written == 172);
    CHECK(L.block_resident() == 3);
    CHECK(L.block_archived() == 2);
    CHECK(L.block_map[64].host_offset == 64);
    CHECK(L.block_map[128].slab_offset == 0);
    CHECK(L.block_map[192].slab_offset == 64);
    CHECK(L.block_map[256].slab_offset == 128);
    CHECK(first_float(*dev, *L.host_k, 64) == 64.0f);
    CHECK(first_float(*dev, *L.k_slab, 0) == 128.0f);
    CHECK(first_float(*dev, *L.k_slab, 128) == 256.0f);

    // Prefetch block 64 back at its logical front; the others shift right.
    CHECK(L.block_prefetch(64));
    CHECK(L.block_written == 236);
    CHECK(L.block_resident() == 4);
    CHECK(L.block_archived() == 1);
    CHECK(L.block_map[64].slab_offset == 0);
    CHECK(L.block_map[128].slab_offset == 64);
    CHECK(L.block_map[192].slab_offset == 128);
    CHECK(L.block_map[256].slab_offset == 192);
    CHECK(*L.block_order.begin() == 64);
    CHECK(first_float(*dev, *L.k_slab, 0) == 64.0f);
    CHECK(first_float(*dev, *L.k_slab, 64) == 128.0f);
    CHECK(first_float(*dev, *L.k_slab, 128) == 192.0f);
    CHECK(first_float(*dev, *L.k_slab, 192) == 256.0f);

    // Pin block 128; a new block must not evict it.
    L.block_pin(128);
    CHECK(L.block_begin(320, 64) >= 0);
    CHECK(L.block_map[128].resident());
    CHECK(L.block_map[128].pinned);
    CHECK(L.block_map[320].resident());
    CHECK(L.block_map[320].slab_offset == 172);
    CHECK(!L.block_map[64].resident());       // evicted to make room
    CHECK(L.block_written == 236);
    CHECK(L.block_pin_count() >= 1);
    CHECK(L.block_prefetch_count() >= 1);

    // Unpin and pin others, then confirm a full-window new block keeps the
    // pinned blocks and evicts the oldest unpinned one.
    L.block_unpin(128);
    L.block_pin(192);
    L.block_pin(256);
    const int before = L.block_resident();
    CHECK(L.block_begin(384, 64) >= 0);
    CHECK(!L.block_map[128].resident());
    CHECK(L.block_map[192].resident() && L.block_map[192].pinned);
    CHECK(L.block_map[256].resident() && L.block_map[256].pinned);
    CHECK(L.block_map[384].resident());
    CHECK(L.block_resident() == before);

    if (failures == 0) {
        printf("KVT BLOCKS OK: resident=%d archived=%d evicts=%d prefetches=%d written=%d\n",
               L.block_resident(), L.block_archived(), L.block_evict_count(),
               L.block_prefetch_count(), L.block_written);
        return 0;
    }
    printf("KVT BLOCKS FAIL: %d failure(s)\n", failures);
    return 1;
}