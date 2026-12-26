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

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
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

// ---- mailbox: writing steps skip the driver's callback thread (kernels/jit/csrc/memory/host_rows.cuh) ----
// A kernel writes the ids and bumps req, then spins on resp; this thread polls req, copies the rows and
// answers. ~400 us a step -> the time the rows themselves take.
struct Mailbox {  // pinned; req and resp on cache lines of their own
  std::atomic<uint32_t> req;
  uint32_t n;
  uint32_t pad0[14];
  std::atomic<uint32_t> resp;
  uint32_t timeouts;  // set by the kernel
  uint32_t pad1[14];
};

struct Server {
  Args a;
  Mailbox* box;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> served{0}, ns{0};
  std::thread t;
};

static void serve(Server* s) {
  using clk = std::chrono::steady_clock;
  uint32_t last = s->box->req.load(std::memory_order_acquire), warned = 0;
  auto seen = clk::now();
  bool idle = false;
  for (uint32_t spins = 0; !s->stop.load(std::memory_order_relaxed); ++spins) {
    const uint32_t r = s->box->req.load(std::memory_order_acquire);
    if (r != last) {
      const auto t0 = clk::now();
      s->a.n = s->box->n;
      prefetch(s->a, 0, s->a.n);
      copy(s->a, 0, s->a.n);
      s->box->resp.store(r, std::memory_order_release);
      last = r;
      seen = clk::now();
      idle = false;
      s->served += 1;
      s->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(seen - t0).count();
      if (s->box->timeouts != warned) {
        warned = s->box->timeouts;
        std::fprintf(stderr, "PLE rows: the GPU gave up waiting for the host %u times; output is wrong\n", warned);
      }
      continue;
    }
    _mm_pause();
    // nothing written for 100 ms: nap between polls
    if ((spins & 1023) == 0) idle = clk::now() - seen > std::chrono::milliseconds(100);
    if (idle) std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

extern "C" void* ple_server_start(const Args* a, void* box) {
  Server* s = new Server;
  s->a = *a;
  s->box = static_cast<Mailbox*>(box);
  s->t = std::thread(serve, s);
  return s;
}
extern "C" double ple_server_us(void* p) {  // mean host time a request
  Server* s = static_cast<Server*>(p);
  return s->served ? s->ns / 1e3 / s->served : 0;
}
extern "C" void ple_server_stop(void* p) {
  Server* s = static_cast<Server*>(p);
  s->stop = true;
  s->t.join();
  delete s;
}

// Read-ahead: asks the kernel for the pages of n rows, without waiting for them (SsdRowGather.read_ahead)
extern "C" void ple_host_read_ahead(const int64_t* ids, int64_t n, const uint8_t* table, int64_t rows, int64_t row_bytes, int64_t vstart) {
  prefetch(Args{ids, n, table, rows, row_bytes, vstart, nullptr, 1}, 0, n);
}
