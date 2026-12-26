// rc_put_signal.cc: one RDMA write plus one fetch-add between two GPUs, with libibverbs.
// The program has the full setup: DMA-BUF registration, the QP state changes, and the two checks
// (completion at the sender, counter at the receiver).
//
// Build: g++ -O2 -std=c++17 rc_put_signal.cc -o rc_put_signal -libverbs -lcuda
// Run:   server$ ./rc_put_signal mlx5_0 3
//        client$ ./rc_put_signal mlx5_0 3 <server-ip>       (3 = GID index; 0 is usual on InfiniBand)
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <infiniband/verbs.h>

#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define CU(x) REQUIRE((x) == CUDA_SUCCESS)

struct Peer { uint32_t qpn, psn, rkey, lid; uint64_t addr; union ibv_gid gid; };

static int tcp(const char *host) {              // The out-of-band channel
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1; sockaddr_in a{};
    a.sin_family = AF_INET; a.sin_port = htons(18515);
    if (host) {
        REQUIRE(inet_pton(AF_INET, host, &a.sin_addr) == 1);
        REQUIRE(connect(s, (sockaddr *)&a, sizeof a) == 0); return s;
    }
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    REQUIRE(bind(s, (sockaddr *)&a, sizeof a) == 0 && listen(s, 1) == 0);
    int c = accept(s, nullptr, nullptr); REQUIRE(c >= 0); close(s); return c;
}

int main(int argc, char **argv) {
    REQUIRE(argc >= 3);
    const char *server = argc > 3 ? argv[3] : nullptr; const int gidx = atoi(argv[2]);

    // 1. Allocate GPU memory. Get a DMA-BUF file descriptor for it.
    CUdevice dev; CUcontext ctx; CUdeviceptr buf; int fd = -1; unsigned int on = 1;
    const size_t LEN = 2 << 20;
    CU(cuInit(0)); CU(cuDeviceGet(&dev, 0)); CU(cuCtxCreate(&ctx, 0, dev)); CU(cuMemAlloc(&buf, LEN));
    CU(cuPointerSetAttribute(&on, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, buf));
    CU(cuMemsetD8(buf, 0, LEN));
    CU(cuMemGetHandleForAddressRange(&fd, buf, LEN, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));

    // 2. Open the NIC. Make the PD, the MR, the CQ, and the QP.
    int n; ibv_device **list = ibv_get_device_list(&n); ibv_context *c = nullptr;
    for (int i = 0; i < n; i++)
        if (!strcmp(ibv_get_device_name(list[i]), argv[1])) c = ibv_open_device(list[i]);
    REQUIRE(c);
    ibv_pd *pd = ibv_alloc_pd(c); REQUIRE(pd);
    ibv_mr *mr = ibv_reg_dmabuf_mr(pd, 0, LEN, (uint64_t)buf, fd,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
    REQUIRE(mr);
    ibv_cq *cq = ibv_create_cq(c, 64, nullptr, nullptr, 0); REQUIRE(cq);
    ibv_qp_init_attr ia{}; ia.send_cq = ia.recv_cq = cq; ia.qp_type = IBV_QPT_RC;
    ia.cap.max_send_wr = 64; ia.cap.max_recv_wr = 1; ia.cap.max_send_sge = ia.cap.max_recv_sge = 1;
    ibv_qp *qp = ibv_create_qp(pd, &ia); REQUIRE(qp);

    // 3. Exchange the addresses out of band.
    ibv_port_attr pa; REQUIRE(ibv_query_port(c, 1, &pa) == 0);
    Peer me{}, you{};
    me.qpn = qp->qp_num; me.psn = 0x1000; me.rkey = mr->rkey; me.lid = pa.lid; me.addr = (uint64_t)buf;
    REQUIRE(ibv_query_gid(c, 1, gidx, &me.gid) == 0);
    int s = tcp(server);
    REQUIRE(write(s, &me, sizeof me) == sizeof me && recv(s, &you, sizeof you, MSG_WAITALL) == sizeof you);

    // 4. RESET -> INIT -> RTR -> RTS.
    ibv_qp_attr a{}; a.qp_state = IBV_QPS_INIT; a.port_num = 1;
    a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
    a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = pa.active_mtu; a.dest_qp_num = you.qpn; a.rq_psn = you.psn;
    a.max_dest_rd_atomic = 16; a.min_rnr_timer = 12;
    a.ah_attr.dlid = you.lid; a.ah_attr.port_num = 1;
    if (pa.link_layer == IBV_LINK_LAYER_ETHERNET) {
        a.ah_attr.is_global = 1; a.ah_attr.grh.dgid = you.gid;
        a.ah_attr.grh.sgid_index = gidx; a.ah_attr.grh.hop_limit = 64;
    }
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                   IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
    a = {}; a.qp_state = IBV_QPS_RTS; a.sq_psn = me.psn; a.max_rd_atomic = 16;
    a.timeout = 20; a.retry_cnt = 7; a.rnr_retry = 7;
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC |
                                   IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY));
    char go = 1; REQUIRE(write(s, &go, 1) == 1 && read(s, &go, 1) == 1);      // The two QPs are ready.

    // Layout: payload at 0, counter at 4096, fetch-add result at 8192.
    if (server) {                               // 5. The client is the sender.
        CU(cuMemsetD32(buf, 123, 1));
        ibv_sge ps{(uint64_t)buf, 8, mr->lkey}, rs{(uint64_t)buf + 8192, 8, mr->lkey};
        ibv_send_wr wr{}, fa{}, *bad;
        wr.wr_id = 41; wr.sg_list = &ps; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_WRITE;
        wr.wr.rdma.remote_addr = you.addr; wr.wr.rdma.rkey = you.rkey; wr.next = &fa;
        fa.wr_id = 42; fa.sg_list = &rs; fa.num_sge = 1; fa.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
        fa.send_flags = IBV_SEND_SIGNALED;      // Only the last request makes a CQE.
        fa.wr.atomic.remote_addr = you.addr + 4096; fa.wr.atomic.rkey = you.rkey;
        fa.wr.atomic.compare_add = 1;
        REQUIRE(ibv_post_send(qp, &wr, &bad) == 0);
        ibv_wc wc; while (ibv_poll_cq(cq, 1, &wc) == 0) {}
        printf("CQE: wr_id=%lu status=%s\n", (unsigned long)wc.wr_id, ibv_wc_status_str(wc.status));
        REQUIRE(wc.status == IBV_WC_SUCCESS);
        REQUIRE(write(s, &go, 1) == 1 && read(s, &go, 1) == 1);
    } else {                                    // 6. The server reads the GPU memory after the signal.
        uint64_t counter = 0; uint32_t payload = 0;
        while (!counter) CU(cuMemcpyDtoH(&counter, buf + 4096, 8));
        CU(cuMemcpyDtoH(&payload, buf, 4));
        printf("counter=%lu payload=%u\n", (unsigned long)counter, payload);
        REQUIRE(read(s, &go, 1) == 1 && write(s, &go, 1) == 1);
    }
    ibv_destroy_qp(qp); ibv_destroy_cq(cq); ibv_dereg_mr(mr); ibv_dealloc_pd(pd); ibv_close_device(c);
    close(fd); CU(cuMemFree(buf)); close(s); ibv_free_device_list(list);
    return 0;
}
