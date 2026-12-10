// Host-side row gather for a PLE n-gram table that stays in its memory-mapped file on SSD.
//
// GPUs without pageable-memory access (Pascal on the proprietary driver) cannot read a
// memory-mapped file, so each lookup copies the rows on the CPU: the ids are copied to pinned
// memory on the stream, this function (a host node, cudaLaunchHostFunc / cuLaunchHostFunc, so
// CUDA graphs capture it) copies the rows into a pinned staging buffer, and the stream copies
// that to the device. No CUDA calls in here: host nodes may not make them.
//
// Cold rows fault in from the SSD; a first pass asks the kernel to read every row's page ahead
// (MADV_WILLNEED) so the reads overlap, and large gathers (prefill) copy on several threads.
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct Args {
  const int64_t* ids;      // [n] global ids (pinned, written by the stream before this runs)
  int64_t n;
  const uint8_t* table;    // this rank's rows [rows, row_bytes] (memory-mapped file)
  int64_t rows;
  int64_t row_bytes;
  int64_t vstart;          // global id of local row 0
  uint8_t* out;            // [n, row_bytes] pinned; rows outside the shard are zeroed
  int64_t threads;         // threads for gathers of >= 4096 rows
};

const long kPage = sysconf(_SC_PAGESIZE);

void prefetch(const Args& a, int64_t b, int64_t e) {
  for (int64_t i = b; i < e; ++i) {
    const int64_t r = a.ids[i] - a.vstart;
    if (r < 0 || r >= a.rows) continue;
    const uintptr_t p = reinterpret_cast<uintptr_t>(a.table + r * a.row_bytes);
    const uintptr_t p0 = p & ~static_cast<uintptr_t>(kPage - 1);
    madvise(reinterpret_cast<void*>(p0), p + a.row_bytes - p0, MADV_WILLNEED);
  }
}

void copy(const Args& a, int64_t b, int64_t e) {
  for (int64_t i = b; i < e; ++i) {
    const int64_t r = a.ids[i] - a.vstart;
    uint8_t* dst = a.out + i * a.row_bytes;
    if (r < 0 || r >= a.rows)
      std::memset(dst, 0, a.row_bytes);
    else
      std::memcpy(dst, a.table + r * a.row_bytes, a.row_bytes);
  }
}

}  // namespace

extern "C" void ple_host_gather(void* p) {
  const Args& a = *static_cast<const Args*>(p);
  const int64_t nt = a.n >= 4096 ? std::max<int64_t>(1, a.threads) : 1;
  if (nt == 1) {
    prefetch(a, 0, a.n);
    copy(a, 0, a.n);
    return;
  }
  std::vector<std::thread> ts;
  const int64_t chunk = (a.n + nt - 1) / nt;
  for (int64_t t = 0; t < nt; ++t) {
    const int64_t b = t * chunk, e = std::min(a.n, b + chunk);
    if (b >= e) break;
    ts.emplace_back([&a, b, e] {
      prefetch(a, b, e);
      copy(a, b, e);
    });
  }
  for (auto& t : ts) t.join();
}

extern "C" void* ple_host_gather_fn() { return reinterpret_cast<void*>(&ple_host_gather); }
