---
title: "NCCL Internals: Network Engines"
description: >-
  Deep dive into CPU proxy, IBGDA, and GIN in NCCL
date: 2027-01-06 08:00:00 -0500
categories: [Blog]
tags: [NCCL, IBGDA, RDMA, GPU]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=6 %}

A GPU kernel can read and write the memory of its neighbors on NVLink with normal instructions. A network card works in a different way. Somebody must write a work request for it, ring its doorbell, and look for the completion. That work is the **control path** of the network, and it can run on a CPU thread or in the GPU kernel itself.

This choice is important for performance. A CPU proxy is simple and fast for large messages. **IBGDA** (InfiniBand GPUDirect Async) lets thousands of GPU threads post their own requests, which is necessary for many small messages.

This article opens each design: the CPU proxy of NCCL, IBGDA, the queue between a GPU and a proxy, and the GIN interface that hides the difference. Then it calculates what each one costs. It ends with a lab that runs on one GPU without an RDMA NIC. The text uses the terms of {% include nccl-internals-link.html part=5 text="part 5" %}: WQE, QP, doorbell, and CQE.

## Who operates the NIC? {#why}

A GPU cluster has two types of link. **Scale-up** links connect GPUs in one domain: NVLink and NVSwitch. **Scale-out** links connect the domains: NICs and a network of switches. A collective that uses the two types is a **hierarchical** collective.

In the scale-up domain, a GPU thread moves data with load and store instructions. In the scale-out domain, only a NIC can move the data. Somebody must give the NIC its orders. This series calls that part the **network engine**.

Each network engine does the same four jobs:

1. **Know that the source is ready.** The payload must be in memory before the NIC reads it.
2. **Post the work.** Somebody writes a work request and rings the doorbell of the NIC.
3. **Find the completion.** Somebody learns that the transfer is complete, and gives the buffer back.
4. **Tell the receiver.** The GPU on the other side must know that it can read the data.

The engines differ in one point: who does each job. It can be a CPU thread, a GPU thread, or the NIC. The figure shows one message for eight engines. Select an engine and follow the blue squares.

<div class="gn">
<figure class="fig" id="eng">
<div aria-label="Select" id="engB" role="group"></div>
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. One message moves from GPU A to GPU B. The control steps change with the selected engine." role="img" viewBox="0 0 860 392">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pf" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Control.</b> A command, a signal, or a counter.</span></div></div>
<figcaption>One message, eight engines. With GPUDirect RDMA, the payload always goes directly between GPU memory and the NIC. Only the control path changes.</figcaption>
</figure>
</div>

### The engines in one table {#why-the-engines-in-one-table}

| Engine | Who posts | Who finds the completion | How the receiver learns | Where it is used |
| --- | --- | --- | --- | --- |
| **NCCL CPU proxy** | CPU progress thread | The same thread | Its own CPU thread writes a tail to the GPU | Ring, Tree, NVLSTree, and P2P in NCCL |
| **NCCL GIN, direct** | GPU thread | GPU thread, only for a flush | Atomic add into GPU memory by the NIC | Rail kernels, and your own kernels |
| **NCCL GIN, proxy** | CPU thread, for a command from the GPU | CPU thread | Atomic add by the NIC | The same kernels, on NICs without direct support |
| **NCCL copy engine + RMA** | CPU thread, for a write from the stream | CPU thread | Atomic add by the NIC. The stream waits for the value | AllGather and AlltoAll with no kernel |
| **MSCCL++ port channel, host** | CPU thread, for a 16-byte trigger | CPU thread | Atomic add, or an immediate value and a CPU thread | Execution plans and custom kernels |
| **MSCCL++ port channel, device** | GPU thread | GPU thread, only for a flush | Atomic add by the NIC | Custom kernels and expert-parallel kernels |
| **UCCL-Tran** | UCCL engine thread, for the NCCL proxy | The same engine | Through the NCCL proxy of the receiver | Below an unchanged NCCL |
| **UCCL-EP** | CPU thread, for a 16-byte command | CPU thread | Atomic add, or an immediate value and a CPU thread | DeepEP kernels on any RDMA NIC |

This part explains the NCCL engines. For the basics of RDMA, WQEs, and doorbells, read {% include nccl-internals-link.html part=5 text="part 5, RDMA from First Principles" %}. For the algorithms of NCCL, read {% include nccl-internals-link.html part=1 text="part 1, What Collectives Do and What They Cost" %}.

## The NCCL CPU proxy {#proxy}

The proxy is the original network engine of NCCL, and it is still the default for most kernels. The kernel on the GPU has no knowledge of the network. It only writes to a buffer and changes a counter. A CPU thread does the rest. [PX](#src-PX-e){: .cite}

### The threads {#proxy-the-threads}

| Thread | Name in the debugger | Job |
| --- | --- | --- |
| Service | `NCCL Service` | Makes connections and allocates buffers when a communicator starts. It is not in the data path. |
| Progress | `NCCL Progress` + a number | Moves the data. There is one for each GPU. All network connections of this GPU share it. |
| UDS service | `NCCL UDS Svc` | Sends file descriptors to other processes on the same node. |

The progress thread is a loop. In each pass, it calls one function for each active operation. That function does a small amount of work and returns. It never waits. When the thread has no active operation, it waits for new ones.

New operations come from the main thread, which puts them in a shared pool. A busy thread looks at this pool only every 8 passes. It takes up to 16 operations at a time. Thus a new collective does not delay the traffic that is already in progress.

### Eight slots, and five counters {#proxy-eight-slots-and-five-counters}

Each connection has a buffer with 8 slots. The kernel and the proxy use the slots in a circle. For the Simple protocol, the default buffer is 4 MiB, so one slot is 512 KiB. Thus a connection can have up to 4 MiB in progress.

The proxy keeps a counter for each state: `posted`, `received`, `flushed`, `transmitted`, and `done`. A chunk goes through the states in this order. The difference between two counters is the number of chunks in that state.

<div class="gn">
<figure class="fig" id="slot">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Chunks move through eight slots on the sender and eight slots on the receiver." role="img" viewBox="0 0 860 344">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pf" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Control.</b> A command, a signal, or a counter.</span></div></div>
<figcaption>The slots of one connection. The times are examples. The order and the limit of 8 slots are the rules of NCCL.</figcaption>
</figure>
</div>

Look at the two limits. The kernel stops when all sender slots are full. The sender also stops when the receiver has no free slot, because the receiver did not give permission.

### What the sender does {#proxy-what-the-sender-does}

1. The kernel writes a chunk to a slot. Then it writes the size to `connFifo` and advances the tail.
2. The proxy reads the size and the tail. For the LL protocol, it examines the flags in all lines. For LL128, it examines the flags only when the buffer is in host memory.
3. The proxy calls `isend` of the network plugin. The plugin returns a request.
4. The proxy calls `test` in each pass until the request is complete.
5. The proxy advances the head in the memory that the kernel reads. The slot is free again.

### What the receiver does {#proxy-what-the-receiver-does}

1. The proxy calls `irecv` for the free slots before the data comes.
2. It calls `test` until the data is there.
3. For the Simple protocol with GPUDirect, it can do a **flush**: a small read from GPU memory. The read makes sure that all earlier writes of the NIC are visible to the GPU.
4. It advances the tail. The kernel sees the new tail and reads the chunk.
5. The kernel advances the head. The proxy can now use the slot for a new `irecv`.

LL and LL128 do not need the flush. Each line has its own flag, and the kernel polls that flag. Thus the kernel cannot read old data.

### What isend does on InfiniBand and RoCE {#cts-h}

NCCL uses RDMA write for the payload. With a write, the sender must know the address at the receiver. Thus the receiver speaks first. It writes a small entry to the sender: the address, the size, the keys, and a tag. This entry is the **clear to send**, or CTS. [IBP](#src-IBP-e){: .cite}

<div class="gn">
<figure class="fig" id="cts">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. A sequence of messages between the two proxies, the two NICs, and the GPU of the receiver." role="img" viewBox="0 0 860 400">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pf" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Control.</b> A command, a signal, or a counter.</span></div></div>
<figcaption>One chunk with the InfiniBand plugin. Time goes down.</figcaption>
</figure>
</div>

The last work request has an immediate value. It is the only one that makes a completion at the receiver. With adaptive routing, packets can arrive in a different order. Then a large payload goes first as a plain write, and a separate write with 0 bytes carries the immediate value.

The plugin can use more than one QP for a connection. `NCCL_IB_QPS_PER_CONNECTION` sets the number, and the default is 1. `NCCL_IB_SPLIT_DATA_ON_QPS` sets whether one message uses all of the QPs or only one. The default is only one.

### When the staging copy is not necessary {#proxy-when-the-staging-copy-is-not-necessary}

Without registration, the kernel copies the data from the user buffer to a slot. With a registered buffer, the proxy gives the address of the user buffer to the plugin. The slots and the counters stay, but the copy is gone.

### Good and bad points {#proxy-good-and-bad-points}

| Good | Bad |
| --- | --- |
| It works with each network that has a NCCL plugin: RDMA, EFA, and TCP. | Each chunk needs two or more messages between the GPU and the CPU. |
| A CPU posts one work request faster than one GPU thread. | One thread serves all connections of a GPU. Many small messages make it the limit. |
| Software can repair problems of the NIC, such as order or load balance. | The thread needs a CPU core. If the operating system stops the thread, the collective stops. |
| The kernel is simple. It only knows buffers and counters. | The kernel cannot select a new peer or a new size during its execution. |

### Important settings {#proxy-important-settings}

| Variable | Default | Effect |
| --- | --- | --- |
| `NCCL_NET_PLUGIN` | none | Loads a different network plugin. UCCL-Tran uses this one. |
| `NCCL_BUFFSIZE` | 4 MiB | Size of the 8 slots for the Simple protocol |
| `NCCL_PROGRESS_APPENDOP_FREQ` | 8 | Passes between two looks at the pool |
| `NCCL_PROXY_APPEND_BATCH_SIZE` | 16 | Operations that the thread takes at a time |
| `NCCL_GDRCOPY_SYNC_ENABLE` | 1 | The CPU writes the counters directly to GPU memory, if GDRCopy is there |
| `NCCL_GDRCOPY_FLUSH_ENABLE` | 0 | Uses a CPU read for the flush, in place of a read by the NIC |
| `NCCL_IB_QPS_PER_CONNECTION` | 1 | QPs for one connection |
| `NCCL_NET_OPTIONAL_RECV_COMPLETION` | 1 | For LL and LL128, lets the plugin skip the completion at the receiver |

## IBGDA: the GPU kernel does the work of the driver {#ibgda}

**IBGDA** is InfiniBand GPUDirect Async. NVIDIA first used the name in NVSHMEM. The idea is simple: give the GPU access to the rings and to the doorbell. Then a kernel can do what `ibv_post_send` does. It works on InfiniBand and on RoCE.

| Object | With CPU verbs | With IBGDA |
| --- | --- | --- |
| SQ ring, WQE slots | Host memory | GPU memory |
| CQ ring | Host memory | GPU memory |
| Doorbell record | Host memory | GPU memory |
| Doorbell register (UAR) | Mapped into the process | Also mapped into the GPU address space |
| QP creation, MR, connection | CPU | **CPU**, no change |
| Post and poll | CPU thread | GPU threads |

### Setup: how a GPU gets a doorbell {#ibgda-setup-how-a-gpu-gets-a-doorbell}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="IBGDA setup: registering queue memory in the NIC and mapping the doorbell page into the GPU" role="img" viewBox="0 0 960 350">
<rect class="hst" height="70" rx="6" width="250" x="20" y="20"/>
<text class="tb th" x="30" y="38">CPU setup code</text>
<text class="ti" x="30" y="54">DOCA GPUNetIO or NVSHMEM</text>
<text class="ti" x="30" y="69">runs one time</text>
<rect class="acc" height="190" rx="6" width="250" x="20" y="130"/>
<text class="tb ta" x="30" y="148">GPU memory</text>
<text class="ti" x="30" y="164"></text>
<rect class="bx" height="28" rx="3" width="222" x="34" y="160"/>
<text class="ti" text-anchor="middle" x="145" y="178">SQ ring, 64 B slots</text>
<rect class="bx" height="28" rx="3" width="222" x="34" y="194"/>
<text class="ti" text-anchor="middle" x="145" y="212">CQ ring, 64 B entries</text>
<rect class="bx" height="28" rx="3" width="222" x="34" y="228"/>
<text class="ti" text-anchor="middle" x="145" y="246">doorbell record</text>
<rect class="bx" height="28" rx="3" width="222" x="34" y="262"/>
<text class="ti" text-anchor="middle" x="145" y="280">payload and counters</text>
<text class="ts" x="34" y="310">allocated with cudaMalloc</text>
<rect class="dst" height="190" rx="6" width="280" x="660" y="130"/>
<text class="tb td" x="670" y="148">NIC</text>
<text class="ti" x="670" y="164"></text>
<rect class="bx" height="28" rx="3" width="252" x="674" y="160"/>
<text class="ti" text-anchor="middle" x="800" y="178">QPC: ring address, PI, CI</text>
<rect class="bx" height="28" rx="3" width="252" x="674" y="194"/>
<text class="ti" text-anchor="middle" x="800" y="212">MTT, MPT for GPU pages</text>
<rect class="bx" height="28" rx="3" width="252" x="674" y="228"/>
<text class="ti" text-anchor="middle" x="800" y="246">UAR page in the BAR</text>
<line class="e d" marker-end="url(#ard)" x1="270" x2="658" y1="190" y2="190"/>
<text class="ts" x="290" y="182">1 · register the rings and the payload (DMA-BUF)</text>
<line class="e c" marker-end="url(#arc)" x1="658" x2="272" y1="242" y2="242"/>
<text class="ts" x="340" y="234">2 · map the UAR page into the GPU</text>
<line class="e dash" marker-end="url(#arm)" x1="270" x2="800" y1="55" y2="128"/>
<text class="ts" x="420" y="56">3 · create the QP with the ring addresses in GPU memory</text>
<text class="ts" x="290" y="270">cudaHostRegister(uar, size,</text>
<text class="ts" x="290" y="286">Portable | Mapped | IoMemory)</text>
<text class="ts" x="290" y="304">Then a GPU store to this pointer</text>
<text class="ts" x="290" y="320">becomes a PCIe write to the NIC.</text>
</svg></div>
<figcaption>IBGDA setup. Arrow 1 gives the NIC access to GPU memory. Arrow 2 gives the GPU access to the NIC. The two directions together make the direct path.</figcaption>
</figure>
</div>

The flag `CUDA_HOST_REGISTER_IOMEMORY` is the important step. It maps the physical address of a different PCIe device into the GPU page tables. The driver must permit this. Old DeepEP installations needed the driver option `PeerMappingOverride=1` for this reason. [DE](#src-DE){: .cite}

### The post algorithm {#ibgda-the-post-algorithm}

A CPU queue usually has one owner thread. A GPU has thousands of threads. Thus the SQ needs an algorithm for many producers. GPUNetIO uses three indexes. [GPN](#src-GPN){: .cite}

1. **Reserve.** Atomic add on `sq_rsvd_index`. The result is the slot number. If the ring is full, poll the CQ for the WQE that used the slot before.
2. **Write.** Put the WQE bytes in the slot. Different threads do this at the same time.
3. **Mark ready.** Execute a release fence. Wait until `sq_ready_index` is equal to your slot number. Then add 1. Thus the index never goes past an empty slot.
4. **Submit.** Take the lock. Set `sq_wqe_pi` to the maximum of its value and your index. If it was already larger, a different thread rang the doorbell for you. If not, ring.

Use the simulator to see why the third step exists. Four threads share one SQ. Select a thread to make its next step. Try to let thread C finish its write before thread B.

<div class="gn">
<div class="stepper" id="sim">
<div class="srow" id="simBtns"></div>
<div class="scroll fig-in">
<svg aria-label="Shared send queue simulator" id="simSvg" role="img" viewBox="0 0 960 210">
</svg></div>
<div aria-live="polite" class="desc" id="simDesc"></div>
<div class="srow ctl"><button id="simReset" type="button">Reset</button><button id="simRand" type="button">Random step</button></div>
</div>
</div>

### The submit step in detail {#ibgda-the-submit-step-in-detail}

The GPU rings the doorbell in an unusual order. This is a short version of the GPUNetIO code. [GPN](#src-GPN){: .cite}

**GPUNetIO submit, shortened (doca_gpunetio_dev_verbs_qp.cuh)**

```cpp
// All WQEs before prod_index are ready.
lock(&qp->sq_lock);
old = atomic_max(&qp->sq_wqe_pi, prod_index);
if (old < prod_index) {              // ring_db() has a release fence inside
    ring_db(qp, prod_index);         // 1. Early doorbell: the NIC starts now
    update_dbr(qp, prod_index);      // 2. Doorbell record, for recovery
    ring_db(qp, prod_index);         // 3. Doorbell again, after the record is visible
}
unlock(&qp->sq_lock);
```

Step 1 makes the latency lower, because the NIC does not wait for the record. Step 3 makes the algorithm safe. If the NIC dropped the first doorbell and read an old record, the second one repairs that. A second doorbell with the same index does no damage.

### NIC handlers: options for the doorbell {#ibgda-nic-handlers-options-for-the-doorbell}

| Handler | What rings the doorbell | Use |
| --- | --- | --- |
| `GPU_SM_DB` | GPU store of 8 bytes | The usual direct mode |
| `GPU_SM_BF` | GPU store of the full 64-byte WQE | BlueFlame from the GPU, no WQE fetch. Needs Hopper or later |
| `GPU_SM_NO_DBR` | GPU store, no doorbell record | Reliable doorbell in hardware on ConnectX-8, in software on older NICs |
| `CPU_PROXY` | A CPU thread reads the index and rings | The GPU cannot map the UAR. The GPU still writes the WQEs |

> **Note.** `CPU_PROXY` in this table is not the same as a full proxy. Here the GPU makes the complete WQE, and the CPU does only the last store. In [A GPU-to-CPU queue and a proxy](#a-gpu-to-cpu-queue-and-a-proxy), the CPU makes the WQE.
{: .prompt-info }

### A complete kernel {#ibgda-a-complete-kernel}

Each thread sends one token. Then one thread adds 1 to a counter on the peer. This code compiles with the GPUNetIO headers. It did not run, because the test computer has no RDMA NIC.

**Token dispatch and receive with GPUNetIO**

```cpp
#include <doca_gpunetio_dev_verbs_onesided.cuh>
constexpr auto CTA = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA;
constexpr auto ADD = DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD;
using Qp = doca_gpu_dev_verbs_qp;
using Addr = doca_gpu_dev_verbs_addr;                 // address + key

__global__ void send_tokens(Qp **qps, Addr src, Addr dst, Addr sig, Addr result, size_t bytes) {
    Qp *qp = qps[blockIdx.x];                         // one QP for each block
    Addr s{src.addr + threadIdx.x * bytes, src.key}, d{dst.addr + threadIdx.x * bytes, dst.key};
    doca_gpu_dev_verbs_ticket_t t;
    if (threadIdx.x < 8) doca_gpu_dev_verbs_put<CTA>(qp, d, s, bytes, &t);
    __syncthreads();                                  // all puts are in the SQ before the signal
    if (threadIdx.x == 0) {
        doca_gpu_dev_verbs_signal<ADD, CTA>(qp, sig, result, uint64_t{1}, &t);
        doca_gpu_dev_verbs_poll_cq_at<CTA>(qp, t);    // local completion of the last WQE
    }
}
__global__ void receive(uint64_t *counter, uint64_t expected, const uint64_t *payload, uint64_t *out) {
    while (DOCA_GPUNETIO_VOLATILE(*counter) < expected) {}
    doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    *out = payload[0];                                // safe on Hopper and later
}
```

The `__syncthreads()` is necessary. Without it, the signal can get an SQ slot before a put of a different thread. Then the counter changes before all tokens are there.

## How many QPs, and which threads share them {#sharing}

Each QP is a serial resource: one ring, one lock, one doorbell order. More QPs give less competition between GPU threads. But more QPs also need more NIC cache. GPUNetIO has three sharing modes.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="QP sharing modes: one QP for the GPU, one per CTA, and one per warp" role="img" viewBox="0 0 960 250">
<text class="lane" x="20" y="18">GPU MODE</text>
<text class="lane" x="350" y="18">CTA MODE</text>
<text class="lane" x="660" y="18">EXCLUSIVE MODE</text>
<rect class="acc" height="80" rx="6" width="270" x="20" y="30"/>
<text class="tb ta" x="30" y="48">2 CTAs</text>
<rect class="bx" height="30" rx="3" width="56" x="32" y="60"/>
<text class="ti" text-anchor="middle" x="60" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="56" x="96" y="60"/>
<text class="ti" text-anchor="middle" x="124" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="56" x="166" y="60"/>
<text class="ti" text-anchor="middle" x="194" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="50" x="230" y="60"/>
<text class="ti" text-anchor="middle" x="255" y="79">warp</text>
<rect class="acc" height="80" rx="6" width="130" x="350" y="30"/>
<text class="tb ta" x="360" y="48">CTA 0</text>
<rect class="bx" height="30" rx="3" width="52" x="360" y="60"/>
<text class="ti" text-anchor="middle" x="386" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="52" x="418" y="60"/>
<text class="ti" text-anchor="middle" x="444" y="79">warp</text>
<rect class="acc" height="80" rx="6" width="130" x="490" y="30"/>
<text class="tb ta" x="500" y="48">CTA 1</text>
<rect class="bx" height="30" rx="3" width="52" x="500" y="60"/>
<text class="ti" text-anchor="middle" x="526" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="52" x="558" y="60"/>
<text class="ti" text-anchor="middle" x="584" y="79">warp</text>
<rect class="acc" height="80" rx="6" width="280" x="660" y="30"/>
<text class="tb ta" x="670" y="48">2 CTAs</text>
<rect class="bx" height="30" rx="3" width="56" x="672" y="60"/>
<text class="ti" text-anchor="middle" x="700" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="56" x="738" y="60"/>
<text class="ti" text-anchor="middle" x="766" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="56" x="808" y="60"/>
<text class="ti" text-anchor="middle" x="836" y="79">warp</text>
<rect class="bx" height="30" rx="3" width="56" x="874" y="60"/>
<text class="ti" text-anchor="middle" x="902" y="79">warp</text>
<rect class="dst" height="40" rx="6" width="90" x="110" y="160"/>
<text class="tb td" x="120" y="178">QP</text>
<rect class="dst" height="40" rx="6" width="90" x="370" y="160"/>
<text class="tb td" x="380" y="178">QP</text>
<rect class="dst" height="40" rx="6" width="90" x="510" y="160"/>
<text class="tb td" x="520" y="178">QP</text>
<rect class="dst" height="32" rx="3" width="56" x="672" y="164"/>
<text class="ti" text-anchor="middle" x="700" y="184">QP</text>
<rect class="dst" height="32" rx="3" width="56" x="738" y="164"/>
<text class="ti" text-anchor="middle" x="766" y="184">QP</text>
<rect class="dst" height="32" rx="3" width="56" x="808" y="164"/>
<text class="ti" text-anchor="middle" x="836" y="184">QP</text>
<rect class="dst" height="32" rx="3" width="56" x="874" y="164"/>
<text class="ti" text-anchor="middle" x="902" y="184">QP</text>
<line class="e" marker-end="url(#ar)" x1="60" x2="130" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="124" x2="146" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="194" x2="166" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="255" x2="182" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="386" x2="406" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="444" x2="424" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="526" x2="546" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="584" x2="564" y1="90" y2="158"/>
<line class="e" marker-end="url(#ar)" x1="700" x2="700" y1="90" y2="162"/>
<line class="e" marker-end="url(#ar)" x1="766" x2="766" y1="90" y2="162"/>
<line class="e" marker-end="url(#ar)" x1="836" x2="836" y1="90" y2="162"/>
<line class="e" marker-end="url(#ar)" x1="902" x2="902" y1="90" y2="162"/>
<text class="ts" x="20" y="226">Atomics with device scope.</text>
<text class="ts" x="20" y="242">Few QPs, much competition.</text>
<text class="ts" x="350" y="226">Atomics with block scope.</text>
<text class="ts" x="350" y="242">Usually the best balance.</text>
<text class="ts" x="660" y="226">No atomics for the slot.</text>
<text class="ts" x="660" y="242">Many QPs for the NIC.</text>
</svg></div>
<figcaption>The three sharing modes. The mode selects the scope of the atomics and the locks.</figcaption>
</figure>
</div>

<div class="gn">
<div class="viz" id="shareChart"></div>
</div>

The measurement used 8-byte writes, one GH200 with ConnectX-7, and a maximum of 8 warps for each CTA. [D2](#src-D2){: .cite} There are three lessons.

1. **One shared QP does not scale.** At 256 warps, it gives 1.08 M/s. The threads wait for the lock and for the ready index.
2. **One QP for each warp also does not scale.** It is best for 1 to 16 warps. Then it stops near 3 M/s. No threads compete, but each warp rings its own doorbell, and the NIC must change between 256 QPs. This is the probable reason. The source gives only the numbers.
3. **One QP for each CTA gives 20.2 M/s.** Eight warps share a QP, so one doorbell can submit the WQEs of more than one warp. This is probably the batch effect from {% include nccl-internals-link.html part=5 anchor="bytes" text="Queues, doorbells, and completions in bytes" %}, now on the GPU.

### Calculate the QP count {#sharing-calculate-the-qp-count}

<div class="gn">
<div class="stepper" id="qpc">
<div class="srow"><span class="lbl">GPUs in the job</span><input aria-label="GPUs" id="qN" max="13" min="3" type="range" value="8"/><span class="mono" id="qNv"></span></div>
<div class="srow"><span class="lbl">QPs for each peer</span><span id="qM"></span></div>
<div class="srow"><span class="lbl">Peers</span><span id="qT"></span></div>
<div class="out3" id="qOut"></div>
</div>
</div>

With all-to-all RC traffic, the number of QPs increases with the number of peers. This is the main scale problem for expert parallelism. Solutions are: fewer QPs for each peer, DC or SRD transports, smaller EP groups, and the two-hop plan of DeepEP.

## A GPU-to-CPU queue and a proxy {#a-gpu-to-cpu-queue-and-a-proxy}

A GPU kernel can start a transfer without a doorbell of its own. It writes a small command to a queue. A CPU thread, the **proxy**, reads the command and posts the WQE. The payload still goes directly from GPU memory to the NIC.

Old proxies were slow. NVIDIA measured approximately 1.7 M operations/s for the NVSHMEM proxy on a DGX A100, and 180 M/s for IBGDA. [IB](#src-IB){: .cite} New designs are much better, because they solve two problems: the PCIe cost of the queue and the batches in the proxy.

### The queue: do not read across PCIe {#proxy-the-queue-do-not-read-across-pcie}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="GPU to CPU FIFO: ring in host memory, head on GPU, tail cache on GPU, tail on host" role="img" viewBox="0 0 960 300">
<rect class="acc" height="240" rx="6" width="270" x="20" y="30"/>
<text class="tb ta" x="30" y="48">GPU</text>
<text class="ti" x="30" y="64"></text>
<rect class="bx" height="32" rx="3" width="242" x="34" y="62"/>
<text class="ti" text-anchor="middle" x="155" y="82">head (atomic add)</text>
<rect class="bx" height="32" rx="3" width="242" x="34" y="102"/>
<text class="ti" text-anchor="middle" x="155" y="122">tailCache (old copy of tail)</text>
<rect class="bx" height="104" rx="6" width="242" x="34" y="150"/>
<text class="tb" x="44" y="168">Push</text>
<text class="ti" x="44" y="184">1. slot = head++</text>
<text class="ti" x="44" y="199">2. if slot &gt;= tailCache + N,</text>
<text class="ti" x="44" y="214">read the tail (slow, rare)</text>
<text class="ti" x="44" y="229">3. write 16 bytes + parity</text>
<rect class="hst" height="240" rx="6" width="300" x="640" y="30"/>
<text class="tb th" x="650" y="48">Host</text>
<text class="ti" x="650" y="64"></text>
<rect class="cl" height="32" rx="3" width="62" x="654" y="62"/>
<text class="ti" text-anchor="middle" x="685" y="82">full</text>
<rect class="cl" height="32" rx="3" width="62" x="720" y="62"/>
<text class="ti" text-anchor="middle" x="751" y="82">full</text>
<rect class="bx2" height="32" rx="3" width="62" x="786" y="62"/>
<text class="ti" text-anchor="middle" x="817" y="82">empty</text>
<rect class="bx2" height="32" rx="3" width="62" x="852" y="62"/>
<text class="ti" text-anchor="middle" x="883" y="82">empty</text>
<text class="ts" x="654" y="112">ring of N slots, 16 bytes each</text>
<rect class="bx" height="30" rx="3" width="272" x="654" y="124"/>
<text class="ti" text-anchor="middle" x="790" y="143">tail</text>
<rect class="bx" height="90" rx="6" width="272" x="654" y="166"/>
<text class="tb" x="664" y="184">Proxy thread</text>
<text class="ti" x="664" y="200">1. poll the parity bit (local)</text>
<text class="ti" x="664" y="215">2. post the WQE to the NIC</text>
<text class="ti" x="664" y="230">3. tail++</text>
<line class="e c" marker-end="url(#arc)" x1="276" x2="652" y1="200" y2="90"/>
<text class="ts tc" x="300" y="104">one posted write for each command</text>
<line class="e dash" marker-end="url(#arm)" x1="652" x2="278" y1="142" y2="120"/>
<text class="ts" x="338" y="218">dashed: PCIe read, only when the cache is old</text>
<text class="ts" x="20" y="292">Each side polls its own memory. In the normal case, one command costs one PCIe write and no PCIe read.</text>
</svg></div>
<figcaption>The MSCCL++ FIFO. The GPU keeps the head and an old copy of the tail. The CPU finds new commands by a bit in the slot, so the GPU does not need to write the head to the host. <a class="cite" href="#src-MSC">MSC</a></figcaption>
</figure>
</div>

### Credits and the parity bit {#proxy-credits-and-the-parity-bit}

The ring has N slots. Head minus tail is the number of commands in the ring. The GPU must not write if this number is N. But a read of the tail across PCIe can take 1 µs or more. Thus the GPU uses an old copy. The old copy is always less than or equal to the real tail. Thus the test is safe: it can stop too early, but it cannot overwrite a slot.

The CPU must know if a slot is new or is from the last lap. A parity bit does this, the same as the owner bit of a CQE. The bit is 1 in the first lap, 0 in the second lap, and so on.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Layout of the 16-byte MSCCL++ trigger" role="img" viewBox="0 0 960 190">
<text class="lane" x="14" y="16">FIRST 8 BYTES</text>
<rect class="acc" height="34" rx="3" width="460" x="14" y="26"/>
<text class="ti" text-anchor="middle" x="244" y="47">size (32 bits)</text>
<rect class="cl" height="34" rx="3" width="460" x="478" y="26"/>
<text class="ti" text-anchor="middle" x="708" y="47">source offset (32 bits)</text>
<text class="lane" x="14" y="88">SECOND 8 BYTES</text>
<rect class="cl" height="34" rx="3" width="330" x="14" y="98"/>
<text class="ti" text-anchor="middle" x="179" y="119">destination offset (32)</text>
<rect class="dst" height="34" rx="3" width="130" x="348" y="98"/>
<text class="ti" text-anchor="middle" x="413" y="119">src MR id (9)</text>
<rect class="dst" height="34" rx="3" width="130" x="482" y="98"/>
<text class="ti" text-anchor="middle" x="547" y="119">dst MR id (9)</text>
<rect class="hst" height="34" rx="3" width="80" x="616" y="98"/>
<text class="ti" text-anchor="middle" x="656" y="119">type (3)</text>
<rect class="bx2" height="34" rx="3" width="150" x="700" y="98"/>
<text class="ti" text-anchor="middle" x="775" y="119">semaphore id (10)</text>
<rect class="hst" height="34" rx="3" width="84" x="854" y="98"/>
<text class="ti" text-anchor="middle" x="896" y="119">parity (1)</text>
<text class="ts" x="14" y="160">The command has no addresses and no keys, only offsets and small table indexes. The proxy has the tables.</text>
<text class="ts" x="14" y="178">One 128-bit store writes the full command. Thus the CPU cannot see a half command.</text>
</svg></div>
<figcaption>The 16-byte command of MSCCL++. It is four times smaller than a WQE. The sizes of the fields in the second word add to 64 bits.</figcaption>
</figure>
</div>

**The push and the pop, without library details**

```cpp
// GPU
uint64_t h = atomicAdd(head, 1ull);
if (h >= N + *tailCache) sync_tail(h - N);            // wait for a free slot, rare
cmd.parity = ((h / N) & 1) ^ 1;                       // lap 0 writes 1
store_release_128(&ring[h % N], cmd);                 // st.global.release.sys.v2.u64

// CPU proxy
while (true) {
    auto c = load_acquire_128(&ring[tail % N]);
    if (c.parity != (((tail / N) & 1) ^ 1)) continue; // not new
    post_to_nic(c);
    tail++;                                           // gives the slot back to the GPU
}
```

### Three current designs {#proxy-three-current-designs}

| Property | NCCL GIN proxy | UCCL-EP | KIWI |
| --- | --- | --- | --- |
| Command size | 128 bytes (64 bytes in the first version) | 16 bytes | 8 bytes: 4 data + 4 signal |
| Queues | One for each proxy thread | Many FIFOs, many threads | One for each wave or warp |
| Producer atomics | Yes | Yes | No, one producer only |
| How the proxy makes batches | Polls up to 32 entries | Pops a batch, posts a WQE list | Reads a full wave at one time |
| Networks | Any NCCL net plugin with the interface | RoCE, InfiniBand, EFA, and others | AMD GPUs, also ported to NVIDIA in the test |
| Reference | [NC](#src-NC){: .cite} [GIN](#src-GIN){: .cite} | [UC](#src-UC){: .cite} | [KI](#src-KI){: .cite} |

KIWI removes the producer atomic. Each group of GPU threads has its own queue, and the group writes all its commands with one vector store. The paper reports a push cost of 0.12 µs, constant from 1 to 1,024 waves. [KI](#src-KI){: .cite} The CPU must poll more queues, but a CPU reads its own cache quickly.

### The proxy can repair differences between NICs {#proxy-the-proxy-can-repair-differences-between-nics}

A CPU thread runs software, so it can do more than a doorbell. UCCL-EP uses it for these functions. [UC](#src-UC){: .cite}

- **Order.** EFA has no order between messages. The sender puts a sequence number in the immediate data. The receiver proxy holds a signal until all writes before it are there.
- **Atomics.** EFA has no native atomic operation. The receiver proxy does the add in host memory that the GPU can read.
- **Flow control.** The proxy stops when too many requests are in flight. This prevents congestion at the receiver.
- **Portability.** With direct posting, m GPU types and n NIC types need m × n implementations. With a proxy, the GPU part is needed only m times, and libibverbs hides the NIC.

## IBGDA in NCCL: the GIN interface {#gin}

GIN is the short name for GPU-Initiated Networking. It is the device interface of NCCL for one-sided network operations. A GPU thread calls `put`, `get`, or `waitSignal` in the middle of a kernel. No CPU thread prepares the transfer. [GI](#src-GI-e){: .cite}

**The main step of a rail kernel, shortened from all_gather_gin.cuh**

```cpp
// Send one chunk to the next node, and add 1 to its signal.
gin.put(rail, nextPeer, dst, src, bytes,
        ncclGin_SignalInc{railSignals + rail.rank}, ncclGin_None{}, warps);

// Wait until the chunk of the previous node is in our memory.
gin.waitSignal(warps, railSignals + prevPeer, expected + 1);
```

Three objects make this possible:

- A **window** is a registered buffer with the same layout on each rank. The kernel gives an offset, and NCCL finds the address and the key of the peer.
- A **signal** is a 64-bit number in the memory of the receiver. The NIC adds to it after the payload is visible.
- A **counter** is a number in the memory of the sender. It increases when a put is complete, so the sender can use the buffer again.

### Two ways to do the same call {#gintypes}

The kernel code is the same for all networks. NCCL selects a backend when the communicator starts.

| Backend | Type number | How a put starts |
| --- | --- | --- |
| **GDAKI** | 3 | The GPU thread writes the WQE and rings the doorbell. This is IBGDA, through the DOCA GPUNetIO library. |
| **Proxy** | 2 | The GPU thread writes a command to a queue in CPU memory. A CPU thread posts the work. |
| **GPI** | 4 | Another direct backend with its own descriptors. The source does not explain the hardware. |
| **EFA GDA** | 5 | Direct backend for the EFA NICs of AWS |

The automatic order is GDAKI, then proxy, then the others. `NCCL_GIN_TYPE` forces one type.

<div class="gn">
<figure class="fig" id="gin1">
<div aria-label="Select" id="gin1B" role="group"></div>
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. The steps of one put with a signal. The steps change with the selected backend." role="img" viewBox="0 0 860 430">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pf" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Control.</b> A command, a signal, or a counter.</span></div></div>
<figcaption>One <code>put</code> with a signal and a counter. The kernel code is the same for the two backends.</figcaption>
</figure>
</div>

### Details of the direct backend {#gin-details-of-the-direct-backend}

- One thread of the group does the work, after a synchronization of the group. The other threads do not write WQEs.
- Each context has one QP for each peer. The peer number is the index of the QP.
- The kernel selects a sharing mode: the full GPU, one thread block, or one thread. Less sharing needs fewer atomic operations.
- With the aggregate option, a put writes its WQE but does not ring the doorbell. A later put rings it for the two.
- A counter uses a second QP, the **companion QP**. It writes to the memory of its own GPU when the first QP completes the put. Thus the kernel only has to poll a number.

The sharing modes have large differences in message rate. [RDMA and IBGDA Deep Dive](#sharing) has the measurements.

### Details of the proxy backend {#gin-details-of-the-proxy-backend}

- Each context has one queue for each peer, in CPU memory. A command is a group of 8-byte words, and each word has a valid flag.
- The CPU thread takes up to 32 commands from each queue in one pass (`NCCL_GIN_PROXY_POLL_BATCH`).
- It posts a write and an atomic add together. Only the atomic add makes a completion.
- With GDRCopy, the CPU writes the counters directly to GPU memory.
- One thread is the default. `NCCL_GIN_PROXY_NTHREADS` changes it.

> **Compare.** The proxy backend and the NCCL CPU proxy are two different components. The CPU proxy knows the collective: peers, chunks, and slots. The GIN proxy knows nothing. It only executes the commands of the kernel.
{: .prompt-info }

### When NCCL itself uses GIN {#ginwhen}

Many people think that NCCL uses IBGDA for all large collectives. That is not correct. In version 2.32.7, three groups of kernels can use GIN between nodes:

| Kernels | Collective | Condition |
| --- | --- | --- |
| `RailRing_LsaSTMC` | AllGather | On by default, if the conditions below are true |
| `RailA2A_LsaLD`, `RailA2A_LsaLDMC` | ReduceScatter | On by default, if the conditions below are true |
| `AlltoAll_LL` | AlltoAll | Needs GIN connections to all ranks, and a size below the limit of its buffer |
| Ring and Tree kernels for symmetric memory | AllReduce, and others | Off by default (`NCCL_SYM_GENK_ENABLE` is 0) |

All of these conditions must be true:

- The user buffers are windows. The program registers them with `ncclCommWindowRegister`.
- All GPUs in one scale-up domain have direct NVLink connections.
- The communicator has more than one scale-up domain.
- Each rank has a GIN backend, and GPUDirect RDMA operates with the window memory.
- `NCCL_SYM_GIN_KERNELS_ENABLE` is 1, which is the default.

Thus a usual AllReduce between nodes goes through the CPU proxy. There is no rail kernel for AllReduce in this version.

### The third way: no kernel {#ce}

NCCL can also run a hierarchical collective without a kernel. You set `NCCL_CTA_POLICY` to the zero policy. Then the copy engines of the GPU do the NVLink part, and a CPU thread does the network part. [CE](#src-CE-e){: .cite}

The CUDA stream is the conductor. One memory operation in the stream starts all the puts. Other operations wait for the signals that the NICs write. After each signal, a copy engine sends the chunk to the GPUs of the domain.

- It supports AllGather and AlltoAll only. A copy engine cannot add numbers.
- The two buffers must be registered windows.
- The largest chunk is 64 MiB. Four network contexts share the chunks.
- The compute units stay free for your own kernels. This is the reason to use it.

## What the control path costs {#cost}

Which engine is faster? The question has three answers, because there are three different limits.

### Limit 1: the command rate {#rate}

To fill a link, the engine must post enough messages. The necessary rate is simple: `bandwidth / message size`. The chart shows it for three link speeds. Move the pointer across the chart.

<div class="gn">
<div class="viz" id="rateViz">
<div class="vt">Messages per second to fill one link</div>
<div class="vs">Calculated. The dashed lines are two measurements of NVIDIA from 2022, on A100 with ConnectX-6.</div>
<div class="lg" id="rateL"></div>
<div class="scroll">
<svg aria-label="Line chart. The necessary message rate decreases when the message size increases." id="rateS" role="img" viewBox="0 0 860 380">
</svg></div>
<div class="tip" id="rateT"></div><details><summary>Show the values as a table</summary>
<div class="tbl" id="rateD"></div></details></div>
</div>

Find the 512 KiB point. That is one slot of the NCCL proxy. A 400 Gb/s link needs only 95,000 messages in one second, and one CPU thread can do that. Thus large collectives do not need IBGDA for their message rate.

Now find 1 KiB. The same link needs 49 million messages in one second. One old proxy had a limit near 1.7 million. [IB](#src-IB-e){: .cite} This is the reason for IBGDA, and for proxies with several threads and large batches. Expert-parallel kernels are in this part of the chart.

### Limit 2: the latency of the handoff {#lat}

With one message in flight, the question is the time of one post. Here the CPU is not slow. The UCCL authors measured one write in flight between two GH200 nodes. The CPU path was faster than one GPU thread for all sizes from 4 KiB to 4 MiB.

{% include nccl-internals-link.html part=5 anchor="perf" text="RDMA and IBGDA Deep Dive" %} shows this measurement. One post from a GPU is slow. IBGDA wins when many GPU threads post at the same time.

### Limit 3: the size of the window {#win}

The engine must keep enough data in flight. The necessary amount is `bandwidth × round-trip time`. The round trip includes the network and the control path.

| Link | Round trip with control | Necessary data in flight | Slots of 512 KiB |
| --- | --- | --- | --- |
| 400 Gb/s (50 GB/s) | 10 µs | 500 KB | 1 of 8 |
| 400 Gb/s (50 GB/s) | 40 µs | 2 MB | 4 of 8 |
| 800 Gb/s (100 GB/s) | 40 µs | 4 MB | 8 of 8: at the limit |

These values are calculations with two example times. The eight slots hide the latency of the CPU proxy for large messages. They do not help a small message, because it has only one chunk.

### A different cost: the GPU {#cost-a-different-cost-the-gpu}

A CPU proxy uses a CPU core. A direct engine uses GPU time. The threads that write WQEs and poll signals are in a CTA that does not compute. In the rail kernels of NCCL, one warp of each CTA does this work. The copy-engine path uses no CTA at all, but it cannot reduce.

## Direct or proxy: how to decide {#choose}

Published results do not agree, and you must know why. Each one measured a different thing.

| Source | Hardware | Result |
| --- | --- | --- |
| NVIDIA 2022 [IB](#src-IB){: .cite} | A100, ConnectX-6 | IBGDA gives 180 M/s, the NVSHMEM proxy gives 1.7 M/s |
| NCCL GIN paper [GIN](#src-GIN){: .cite} | H100, ConnectX-7 | Small round trip: GDAKI 16.7 µs, proxy 18.0 µs, NVSHMEM proxy 16.0 µs, NVSHMEM IBGDA 24.3 µs |
| UCCL-EP [UC](#src-UC){: .cite} | Several clouds | With a fast proxy, EP training and serving are as good or better |
| KIWI [KI](#src-KI){: .cite} | AMD GPUs | The proxy has lower small-put latency than the two direct libraries in the test |
| UCCL DistML [D2](#src-D2){: .cite} | GH200, ConnectX-7 | 8-byte writes at 256 warps: direct 20.2 M/s, UCCL-EP 12.7 M/s, KIWI 7.6 M/s |

<div class="gn">
<div class="viz" id="dpChart"></div>
</div>

The results fit together if you separate three quantities.

1. **Latency of one operation.** A good proxy can win. A CPU core makes a WQE faster than one GPU thread, because its clock is faster and its memory latency is lower.
2. **Peak message rate.** Direct posting wins, if the QPs are shared in a good way. Thousands of threads make WQEs in parallel.
3. **Rate that the application needs.** For 7 KB tokens, 7 M/s fills a 400 Gb/s link. More does not help.

In the test above, both the direct path and the UCCL-EP proxy go above the 6.98 M/s line. Only very small messages can use the remaining difference. The comparison has limits: the direct path used 32 QPs, and each proxy used 4 CPU threads and 4 QPs. The GH200 also has a C2C link between the CPU and the GPU. On an x86 server, the queue goes across PCIe.

### Decision table {#choose-decision-table}

| Your condition | Recommendation |
| --- | --- |
| Destinations are known before the kernel starts | CPU control. Use NCCL or CPU verbs |
| Messages are larger than 64 KB | CPU control or a proxy. The wire time is dominant |
| NVIDIA GPU and ConnectX NIC, very small messages, no free CPU cores | Direct (GPUNetIO, GIN GDAKI) |
| AWS EFA | NCCL GIN with EFA-GDA if the instance supports it, or a proxy |
| GPU and NIC from different vendors | Proxy |
| You need software flow control or a special order | Proxy |
| The host CPU is busy or in a different NUMA node | Direct, or pin the proxy threads near the NIC |

> **Note.** A proxy needs free CPU cores. Four proxy threads for each of eight GPUs are 32 cores that always poll. If the data loader uses the same cores, the latency has large peaks. Measure the median and the 99th percentile.
{: .prompt-info }

## Lab: IBGDA on one GPU, without an RDMA NIC {#lab}

You can learn the complete protocol on one CUDA GPU. In this lab, a GPU kernel makes real 64-byte mlx5 WQEs, writes the doorbell record, and rings a doorbell. A CPU thread has the function of the NIC. It parses the WQEs, checks the rkey, moves the data, and writes CQEs with the owner bit.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Software NIC lab: GPU sender, host rings, CPU thread as NIC, GPU receiver" role="img" viewBox="0 0 960 250">
<rect class="acc" height="150" rx="6" width="190" x="20" y="40"/>
<text class="tb ta" x="30" y="58">Sender kernel</text>
<text class="ti" x="30" y="74">reserve, write,</text>
<text class="ti" x="30" y="89">mark ready, submit,</text>
<text class="ti" x="30" y="104">poll the CQE</text>
<text class="ti" x="30" y="119">32 blocks, one QP</text>
<rect class="hst" height="150" rx="6" width="230" x="300" y="40"/>
<text class="tb th" x="310" y="58">Pinned host memory</text>
<text class="ti" x="310" y="74"></text>
<rect class="bx" height="26" rx="3" width="202" x="314" y="70"/>
<text class="ti" text-anchor="middle" x="415" y="87">SQ: 256 WQEs of 64 B</text>
<rect class="bx" height="26" rx="3" width="202" x="314" y="100"/>
<text class="ti" text-anchor="middle" x="415" y="117">DBR + doorbell</text>
<rect class="bx" height="26" rx="3" width="202" x="314" y="130"/>
<text class="ti" text-anchor="middle" x="415" y="147">CQ: 256 CQEs of 64 B</text>
<rect class="bx" height="24" rx="3" width="202" x="314" y="160"/>
<text class="ti" text-anchor="middle" x="415" y="176">payload, counters</text>
<rect class="dst" height="150" rx="6" width="150" x="620" y="40"/>
<text class="tb td" x="630" y="58">CPU thread</text>
<text class="ti" x="630" y="74">the "NIC"</text>
<text class="ti" x="630" y="89">checks the rkey,</text>
<text class="ti" x="630" y="104">copies, adds,</text>
<text class="ti" x="630" y="119">writes the CQE</text>
<rect class="acc" height="150" rx="6" width="130" x="820" y="40"/>
<text class="tb ta" x="830" y="58">Receiver</text>
<text class="ti" x="830" y="74">kernel polls</text>
<text class="ti" x="830" y="89">the counter,</text>
<text class="ti" x="830" y="104">then reads</text>
<text class="ti" x="830" y="119">the payload</text>
<line class="e c" marker-end="url(#arc)" x1="210" x2="298" y1="90" y2="90"/>
<line class="e c" marker-end="url(#arc)" x1="530" x2="618" y1="90" y2="90"/>
<line class="e d" marker-end="url(#ard)" x1="618" x2="532" y1="144" y2="144"/>
<line class="e d" marker-end="url(#ard)" x1="298" x2="212" y1="144" y2="144"/>
<path class="e a" d="M695,190 C695,226 885,226 885,192" marker-end="url(#ara)"/>
<text class="ts" x="20" y="226">The rings are in host memory because a CPU thread cannot do DMA on GPU memory.</text>
<text class="ts" x="20" y="242">Thus the protocol is real, but the times are not the times of a real NIC.</text>
</svg></div>
<figcaption>The software NIC lab. The GPU indexes (reserved, ready, submitted) are in GPU memory, the same as in GPUNetIO.</figcaption>
</figure>
</div>

Get the file: [softnic.cu](/assets/code/softnic.cu) (approximately 260 lines).

**Build and run**

```bash
nvcc -O3 -std=c++17 softnic.cu -o softnic
# If your gcc is too new for your CUDA version: add -allow-unsupported-compiler
./softnic
```

This is the output on an RTX 4090.

**Output of softnic, RTX 4090**

```text
Test 1: one put with signal. The NIC prints the WQEs that it gets.
  WQE 0:
    00: 00000008 001a2b03 00000008 00000000
    10: 00007773 24c08c00 00182a00 00000000
    20: 00000040 00201b00 00007773 24c08400
    30: 00000000 00000000 00000000 00000000
  WQE 1:
    00: 00000112 001a2b04 00000008 00000000
    10: 00007773 24c09400 00182a00 00000000
    20: 00000000 00000001 00000000 00000000
    30: 00000008 00201b00 00007773 24c09600
  counter=1 old value=0 payload=1
Test 2: 32 blocks share one QP. A receiver kernel runs at the same time.
  WQEs=128000 doorbells seen=50737 CQE errors=0 bad payload words=0
Test 3: an incorrect rkey.
  syndrome=0x13 (0x13 = remote access error)
Test 4: the message rate of one shared QP, 8-byte writes.
  blocks=1   0.20 M writes/s
  blocks=4   0.67 M writes/s
  blocks=16  1.65 M writes/s
  blocks=32  2.05 M writes/s
```

Look at test 2. The NIC saw 50,737 doorbell changes for 128,000 WQEs. Thus one doorbell submitted 2.5 WQEs on average. Test 1 shows the same bytes as {% include nccl-internals-link.html part=5 anchor="bytes" text="Queues, doorbells, and completions in bytes" %}. Now change the program:

1. In `post_put_signal()`, add a delay of 2,000,000 clock cycles after `reserve()`, for block 0 only. The program is slower, but test 2 is still correct. Then remove the loop on `ready` in `submit()`. The program stops with "stale WQE", because the NIC read a slot that block 0 did not write. Without the delay, the bug is there, but the test usually does not find it.
2. Exchange the two WQEs in `post_put_signal()`, so that the counter comes before the data. Set the number of iterations in test 2 to 1, and add a delay of 20 µs in the NIC after each atomic. The receiver then reads old data: 248 of 256 words are incorrect on the RTX 4090. With the correct order and the same delay, no word is incorrect.
3. Set `SQ_DEPTH` to 4. The rate for 32 blocks decreases from 2 M/s to 0.09 M/s. What does each block wait for?
4. Request a CQE only for each 16th write. Which function must change before this is safe?
5. Give each block its own QP. Compare the rate with test 4, and then add a second NIC thread.

### The same put with verbs, between two real nodes {#lab-the-same-put-with-verbs-between-two-real-nodes}

This program has the full CPU path: DMA-BUF registration, the QP states, one write, one fetch-add, and a check on the receiver. Get the file: [rc_put_signal.cc](/assets/code/rc_put_signal.cc). It compiles with the rdma-core and CUDA headers. It did not run, because the test computer has no RDMA NIC.

**The important part of rc_put_signal.cc**

```cpp
ibv_sge ps{(uint64_t)buf, 8, mr->lkey}, rs{(uint64_t)buf + 8192, 8, mr->lkey};
ibv_send_wr wr{}, fa{}, *bad;
wr.wr_id = 41; wr.sg_list = &ps; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_WRITE;
wr.wr.rdma.remote_addr = you.addr; wr.wr.rdma.rkey = you.rkey; wr.next = &fa;   // one list, one doorbell
fa.wr_id = 42; fa.sg_list = &rs; fa.num_sge = 1; fa.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
fa.send_flags = IBV_SEND_SIGNALED;      // Only the last request makes a CQE.
fa.wr.atomic.remote_addr = you.addr + 4096; fa.wr.atomic.rkey = you.rkey;
fa.wr.atomic.compare_add = 1;
ibv_post_send(qp, &wr, &bad);
ibv_wc wc; while (ibv_poll_cq(cq, 1, &wc) == 0) {}
```

## Puzzles {#puzzles}

Some puzzles need a calculation. Use paper. Each answer has an explanation, and your browser keeps your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

The UCCL DistML chapters are the starting point of the RDMA text. The facts about structures and algorithms come from the source code, at the commits in the list. Text without a source mark is general knowledge of the InfiniBand, RoCE, and PCIe standards.


The facts come from source code: NCCL 2.32.7 (tag `v2.32.7-1`), MSCCL++ 0.9.0 (commit `89910fa`, 2026-12-18), and UCCL (commit `0ac872f`, 2026-12-19). Other versions are different, because the three projects change quickly.


The text about the network engines has no new measurements. The times in its figures and in the calculator are examples or calculations. Where the text gives a measured value, it names the source.

- {:#src-D2} **\[D2\]** [UCCL DistML: IBGDA](https://uccl-project.github.io/distml/gpu-communication/ibgda/). Starting point. Direct and proxy designs, QP sharing measurements, EFA-GDA.
- {:#src-GPN} **\[GPN\]** [NVIDIA DOCA GPUNetIO source, commit af636dd](https://github.com/NVIDIA-DOCA/gpunetio). Device verbs: reserve, ready, submit, NIC handlers, MCST.
- {:#src-IB} **\[IB\]** [NVIDIA blog: NVSHMEM and GPUDirect Async, 2022](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/). First public description of IBGDA in NVSHMEM, with measurements.
- {:#src-NC} **\[NC\]** [NCCL source, commit 351f33f](https://github.com/NVIDIA/nccl). Topology and flush rules, GIN proxy and GDAKI backends.
- {:#src-GIN} **\[GIN\]** [GPU-Initiated Networking for NCCL, 2025](https://arxiv.org/abs/2511.15076). GDAKI and proxy backends, latency measurements on H100.
- {:#src-DE} **\[DE\]** [DeepEP source](https://github.com/deepseek-ai/DeepEP). Low-latency and high-throughput kernels for expert parallelism.
- {:#src-UC} **\[UC\]** [UCCL-EP: Portable expert-parallel communication](https://arxiv.org/abs/2512.19849). Proxy with ordering, atomics, and flow control for different NICs.
- {:#src-KI} **\[KI\]** [KIWI](https://arxiv.org/abs/2611.23848). GPU-to-CPU queues without producer atomics, on AMD GPUs.
- {:#src-MSC} **\[MSC\]** [MSCCL++ source, commit 1e590c4](https://github.com/microsoft/mscclpp). fifo_device.hpp and fifo.cc: trigger layout, parity, tail cache.
- {:#src-PX-e} **\[PX\]** NCCL CPU proxy: [proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/proxy.cc), [transport/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net.cc)
- {:#src-IBP-e} **\[IBP\]** NCCL InfiniBand plugin: [net_ib/p2p.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_ib/p2p.cc), [net_ib/gin.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_ib/gin.cc)
- {:#src-GI-e} **\[GI\]** NCCL GIN: [device API](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/include/nccl_device/gin/gin_device_api.h), [GDAKI backend](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/include/nccl_device/gin/gdaki/gin_gdaki.h), [host proxy](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/gin/gin_host_proxy.cc), [backend order](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/gin.cc), [kernel selection](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc)
- {:#src-CE-e} **\[CE\]** NCCL copy engines and RMA: [ce_coll.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/ce_coll.cc), [rma/rma_proxy.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/rma/rma_proxy.cc)
- {:#src-IB-e} **\[IB\]** Message rates of IBGDA and of a CPU proxy: [NVIDIA blog, 2022](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)

<script src="{{ '/assets/js/nccl-internals-6-who-operates-the-nic.js' | relative_url }}"></script>
