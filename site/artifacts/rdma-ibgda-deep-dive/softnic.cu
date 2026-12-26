// softnic.cu: a software NIC for the study of IBGDA on one GPU. No RDMA NIC is necessary.
//
// The GPU builds real 64-byte mlx5 work queue entries (WQEs), writes the doorbell record,
// and rings a doorbell. A CPU thread has the function of the NIC: it reads the WQEs, does
// the checks on the rkey, moves the data, and writes 64-byte completion entries (CQEs).
// The byte layouts are the layouts in rdma-core providers/mlx5/mlx5dv.h.
//
// Build:  nvcc -O3 -std=c++17 softnic.cu -o softnic
// Run:    ./softnic            (all tests)
//
// Limits: the queues and the buffers are in host memory, because a CPU thread cannot do DMA
// on GPU memory. Thus the times here are not the times of a real NIC. The protocol is the same.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr uint32_t SQ_DEPTH = 256;              // WQE slots. A power of two.
constexpr uint32_t QPN = 0x1a2b;
constexpr uint8_t OP_WRITE = 0x08, OP_FADD = 0x12;      // MLX5_OPCODE_RDMA_WRITE, _ATOMIC_FA
constexpr uint8_t CQE_REQ = 0x0, CQE_REQ_ERR = 0xd, CQE_INVALID = 0xf;
constexpr uint8_t CE_CQ_UPDATE = 2 << 2;                // MLX5_WQE_CTRL_CQ_UPDATE

struct alignas(64) Wqe { uint32_t w[16]; };     // Big-endian words, as the NIC reads them.
struct alignas(64) Cqe { uint32_t w[16]; };     // w[15] = wqe_counter(16) | signature(8) | op_own(8)

struct Qp {                                     // The GPU view of one send queue.
    Wqe *sq; Cqe *cq;                           // The rings, in mapped host memory
    volatile uint32_t *dbrec;                   // Doorbell record
    volatile uint64_t *db;                      // Doorbell register
    unsigned long long *rsvd, *ready, *pi, *ci; // Indexes, in GPU memory
};

__host__ __device__ inline uint32_t bswap(uint32_t x) {
    return (x >> 24) | ((x >> 8) & 0xff00) | ((x << 8) & 0xff0000) | (x << 24);
}

// ---------------------------------------------------------------- GPU side
__device__ void put_hdr(Wqe *q, uint64_t idx, uint8_t op, uint32_t ds, uint8_t flags,
                        uint64_t raddr, uint32_t rkey) {
    q->w[0] = bswap(((uint32_t)(idx & 0xffff) << 8) | op);
    q->w[1] = bswap((QPN << 8) | ds);           // ds = WQE size in units of 16 bytes
    q->w[2] = bswap(flags);                     // fm_ce_se is the last byte
    q->w[3] = 0;
    q->w[4] = bswap((uint32_t)(raddr >> 32)); q->w[5] = bswap((uint32_t)raddr);
    q->w[6] = bswap(rkey); q->w[7] = 0;
}
__device__ void put_sge(uint32_t *w, uint64_t laddr, uint32_t lkey, uint32_t bytes) {
    w[0] = bswap(bytes); w[1] = bswap(lkey);
    w[2] = bswap((uint32_t)(laddr >> 32)); w[3] = bswap((uint32_t)laddr);
}

// Wait for the completion of WQE idx. Return 0, or the syndrome of the error CQE.
__device__ int poll_cq_at(Qp &qp, uint64_t idx) {
    volatile uint32_t *last = &qp.cq[idx % SQ_DEPTH].w[15];
    const uint32_t owner = (idx / SQ_DEPTH) & 1;            // The owner bit changes each lap.
    for (;;) {
        if (*(volatile unsigned long long *)qp.ci > idx) return 0;
        uint32_t v = bswap(*last);
        uint8_t op = (v >> 4) & 0xf;
        if (op != CQE_INVALID && (v & 1) == owner && (v >> 16) == (idx & 0xffff)) {
            __threadfence_system();                         // Acquire: data reads come after this.
            atomicMax(qp.ci, (unsigned long long)idx + 1);
            return op == CQE_REQ_ERR ? (int)(bswap(qp.cq[idx % SQ_DEPTH].w[13]) & 0xff) : 0;
        }
    }
}

__device__ uint64_t reserve(Qp &qp, uint32_t n) {
    uint64_t base = atomicAdd(qp.rsvd, (unsigned long long)n);
    if (base + n > SQ_DEPTH) poll_cq_at(qp, base + n - 1 - SQ_DEPTH);   // Wait for free slots.
    return base;
}

// Publish the slots [base, base + n) in ring order, then ring the doorbell.
__device__ void submit(Qp &qp, uint64_t base, uint32_t n) {
    __threadfence_system();                                 // The WQE bytes go first.
    while (atomicCAS(qp.ready, (unsigned long long)base, (unsigned long long)(base + n)) != base) {}
    __threadfence_system();
    unsigned long long pi = base + n;
    if (atomicMax(qp.pi, pi) < pi) {                        // A later thread can ring for us.
        *qp.dbrec = bswap((uint32_t)(pi & 0xffff));
        __threadfence_system();
        // A real doorbell is the first 8 bytes of a WQE. Here, the full index makes the test simple.
        atomicMax((unsigned long long *)qp.db, pi);
    }
}

__device__ uint64_t post_put_signal(Qp &qp, uint64_t raddr, uint64_t laddr, uint32_t bytes,
                                    uint64_t sig, uint64_t result, uint32_t rkey, uint32_t lkey) {
    uint64_t i = reserve(qp, 2);
    Wqe *a = &qp.sq[i % SQ_DEPTH], *b = &qp.sq[(i + 1) % SQ_DEPTH];
    put_hdr(a, i, OP_WRITE, 3, CE_CQ_UPDATE, raddr, rkey);
    put_sge(&a->w[8], laddr, lkey, bytes);
    put_hdr(b, i + 1, OP_FADD, 4, CE_CQ_UPDATE, sig, rkey);
    b->w[8] = 0; b->w[9] = bswap(1); b->w[10] = b->w[11] = 0;   // add = 1
    put_sge(&b->w[12], result, lkey, 8);
    submit(qp, i, 2);
    return i + 1;
}

__global__ void sender(Qp qp, uint64_t src, uint64_t dst, uint64_t sig, uint64_t res,
                       uint32_t rkey, uint32_t lkey, int iters, int *err) {
    int id = blockIdx.x;
    uint64_t *payload = (uint64_t *)src + id * 8;
    int e = 0;
    for (int k = 1; k <= iters && !e; k++) {
        for (int j = 0; j < 8; j++) payload[j] = ((uint64_t)id << 32) | k;
        __threadfence_system();                             // The payload goes before the WQE.
        uint64_t t = post_put_signal(qp, dst + id * 64, (uint64_t)payload, 64, sig + id * 8,
                                     res + id * 8, rkey, lkey);
        e = poll_cq_at(qp, t - 1);
        if (!e) e = poll_cq_at(qp, t);
    }
    if (e) atomicMax(err, e);
}

// This kernel runs at the same time as the sender. It reads the payload after the counter.
__global__ void receiver(uint64_t dst, uint64_t sig, int iters, int *bad) {
    int id = blockIdx.x;
    volatile uint64_t *c = (volatile uint64_t *)sig + id, *p = (volatile uint64_t *)dst + id * 8;
    while (*c < (uint64_t)iters) {}
    __threadfence_system();
    for (int j = 0; j < 8; j++)
        if (p[j] != (((uint64_t)id << 32) | (uint32_t)iters)) atomicAdd(bad, 1);
}

__global__ void rate(Qp qp, uint64_t src, uint64_t dst, uint32_t rkey, uint32_t lkey, int iters) {
    uint64_t i = 0;
    for (int k = 0; k < iters; k++) {
        i = reserve(qp, 1);
        Wqe *a = &qp.sq[i % SQ_DEPTH];
        put_hdr(a, i, OP_WRITE, 3, CE_CQ_UPDATE, dst + blockIdx.x * 64, rkey);
        put_sge(&a->w[8], src + blockIdx.x * 64, lkey, 8);
        submit(qp, i, 1);
    }
    poll_cq_at(qp, i);
}

// ---------------------------------------------------------------- "NIC" side
struct Mr { uint32_t key; uint64_t base, len; };

struct SoftNic {
    Wqe *sq; Cqe *cq; volatile uint32_t *dbrec; std::atomic<uint64_t> *db;
    std::vector<Mr> mrs; std::atomic<bool> stop{false};
    uint64_t ci = 0, doorbells = 0; bool trace = false;

    void *translate(uint32_t key, uint64_t addr, uint64_t len) {    // The MPT and MTT check
        for (auto &m : mrs)
            if (m.key == key && addr >= m.base && addr + len <= m.base + m.len) return (void *)addr;
        return nullptr;
    }
    void complete(uint64_t idx, uint8_t op, uint8_t syndrome) {
        Cqe &c = cq[idx % SQ_DEPTH];
        c.w[13] = bswap(syndrome);
        uint32_t v = ((uint32_t)(idx & 0xffff) << 16) | (op << 4) | ((idx / SQ_DEPTH) & 1);
        ((std::atomic<uint32_t> *)&c.w[15])->store(bswap(v), std::memory_order_release);
    }
    void execute(uint64_t idx) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = bswap(((volatile uint32_t *)sq[idx % SQ_DEPTH].w)[i]);
        if (trace) {
            printf("  WQE %llu:\n", (unsigned long long)idx);
            for (int r = 0; r < 4; r++)
                printf("    %02x: %08x %08x %08x %08x\n", r * 16, w[r*4], w[r*4+1], w[r*4+2], w[r*4+3]);
        }
        uint8_t op = w[0] & 0xff; bool atomic = op == OP_FADD;
        uint32_t *s = atomic ? w + 12 : w + 8;
        uint64_t raddr = ((uint64_t)w[4] << 32) | w[5], laddr = ((uint64_t)s[2] << 32) | s[3];
        if (((w[0] >> 8) & 0xffff) != (idx & 0xffff)) {
            fprintf(stderr, "stale WQE in slot %llu\n", (unsigned long long)(idx % SQ_DEPTH)); abort();
        }
        void *l = translate(s[1], laddr, s[0]), *r = translate(w[6], raddr, s[0]);
        if (!l) { complete(idx, CQE_REQ_ERR, 0x04); return; }       // Local protection error
        if (!r) { complete(idx, CQE_REQ_ERR, 0x13); return; }       // Remote access error
        if (atomic) {
            uint64_t add = ((uint64_t)w[8] << 32) | w[9];
            *(uint64_t *)l = ((std::atomic<uint64_t> *)r)->fetch_add(add, std::memory_order_release);
        } else memcpy(r, l, s[0]);
        std::atomic_thread_fence(std::memory_order_release);
        if (w[2] & CE_CQ_UPDATE) complete(idx, CQE_REQ, 0);
    }
    void run() {
        while (!stop) {
            uint64_t pi = db->load(std::memory_order_acquire);
            if (pi != ci) doorbells++;
            while (ci < pi) execute(ci++);
        }
    }
};

template <class T> T *pinned(size_t n) {
    void *p; CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped)); memset(p, 0, n * sizeof(T));
    return (T *)p;
}

int main() {
    const int BLOCKS = 32;
    Qp qp; qp.sq = pinned<Wqe>(SQ_DEPTH); qp.cq = pinned<Cqe>(SQ_DEPTH);
    qp.dbrec = pinned<uint32_t>(16); qp.db = pinned<uint64_t>(8);
    unsigned long long *idx; CHECK(cudaMalloc(&idx, 4 * 128));
    int *flags; CHECK(cudaMalloc(&flags, 8)); CHECK(cudaMemset(flags, 0, 8));
    qp.rsvd = idx; qp.ready = idx + 16; qp.pi = idx + 32; qp.ci = idx + 48;
    uint64_t *src = pinned<uint64_t>(BLOCKS * 8), *dst = pinned<uint64_t>(BLOCKS * 8);
    uint64_t *sig = pinned<uint64_t>(BLOCKS), *res = pinned<uint64_t>(BLOCKS);
    const uint32_t LKEY = 0x201b00, RKEY = 0x182a00;

    cudaStream_t s1, s2; CHECK(cudaStreamCreate(&s1)); CHECK(cudaStreamCreate(&s2));
    auto session = [&](bool trace, auto body) {
        memset(qp.sq, 0, SQ_DEPTH * 64); memset(qp.cq, 0xff, SQ_DEPTH * 64);    // 0xf = invalid
        memset(sig, 0, BLOCKS * 8); *(uint64_t *)qp.db = 0; CHECK(cudaMemset(idx, 0, 512));
        SoftNic nic{qp.sq, qp.cq, qp.dbrec, (std::atomic<uint64_t> *)qp.db};
        nic.trace = trace;
        nic.mrs = {{LKEY, (uint64_t)src, BLOCKS * 64ull}, {LKEY, (uint64_t)res, BLOCKS * 8ull},
                   {RKEY, (uint64_t)dst, BLOCKS * 64ull}, {RKEY, (uint64_t)sig, BLOCKS * 8ull}};
        std::thread t([&] { nic.run(); });
        body();
        nic.stop = true; t.join();
        return std::pair<uint64_t, uint64_t>(nic.ci, nic.doorbells);
    };
    auto S = (uint64_t)src, D = (uint64_t)dst, G = (uint64_t)sig, R = (uint64_t)res;
    int out[2];

    printf("Test 1: one put with signal. The NIC prints the WQEs that it gets.\n");
    session(true, [&] { sender<<<1, 1, 0, s1>>>(qp, S, D, G, R, RKEY, LKEY, 1, flags);
                        CHECK(cudaStreamSynchronize(s1)); });
    printf("  counter=%llu old value=%llu payload=%llu\n", (unsigned long long)sig[0],
           (unsigned long long)res[0], (unsigned long long)dst[0]);

    printf("Test 2: %d blocks share one QP. A receiver kernel runs at the same time.\n", BLOCKS);
    auto n = session(false, [&] {
        receiver<<<BLOCKS, 1, 0, s2>>>(D, G, 2000, flags + 1);
        sender<<<BLOCKS, 1, 0, s1>>>(qp, S, D, G, R, RKEY, LKEY, 2000, flags);
        CHECK(cudaStreamSynchronize(s1)); CHECK(cudaStreamSynchronize(s2)); });
    CHECK(cudaMemcpy(out, flags, 8, cudaMemcpyDeviceToHost));
    printf("  WQEs=%llu doorbells seen=%llu CQE errors=%d bad payload words=%d\n",
           (unsigned long long)n.first, (unsigned long long)n.second, out[0], out[1]);

    printf("Test 3: an incorrect rkey.\n");
    session(false, [&] { sender<<<1, 1, 0, s1>>>(qp, S, D, G, R, RKEY + 1, LKEY, 1, flags);
                         CHECK(cudaStreamSynchronize(s1)); });
    CHECK(cudaMemcpy(out, flags, 8, cudaMemcpyDeviceToHost));
    printf("  syndrome=0x%02x (0x13 = remote access error)\n", out[0]);

    printf("Test 4: the message rate of one shared QP, 8-byte writes.\n");
    for (int b : {1, 4, 16, 32}) {
        const int IT = 20000; double sec = 0;
        session(false, [&] {
            auto t0 = std::chrono::steady_clock::now();
            rate<<<b, 1, 0, s1>>>(qp, S, D, RKEY, LKEY, IT); CHECK(cudaStreamSynchronize(s1));
            sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); });
        printf("  blocks=%-3d %.2f M writes/s\n", b, b * (double)IT / sec / 1e6);
    }
    return 0;
}
