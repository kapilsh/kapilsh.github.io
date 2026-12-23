---
title: "NCCL Internals: RDMA"
description: >-
  Queues, doorbells, packets, and completions: how a NIC moves data between the memory of two GPUs
date: 2027-01-04 08:00:00 -0500
categories: [Blog]
tags: [RDMA, GPU, Networking, Performance]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=5 %}

**Remote Direct Memory Access** (RDMA) lets a network card read and write the memory of a different server, without the operating system kernel in the data path. With GPUDirect RDMA, that memory is GPU memory. This is how the GPUs of a cluster exchange data between nodes.

This article explains how a GPU sends data to a GPU in a different server. It starts at the PCIe bus and the network card (NIC). Then it follows each byte of a work request: the queue entry, the doorbell, the packets on the wire, and the completion. It ends with the question that causes the most difficult errors: when is the data safe to read?

You need this knowledge for the next parts of the series. The starting point was the [UCCL DistML](https://uccl-project.github.io/distml/) chapters on RDMA and IBGDA. The facts about structures and algorithms come from the source of rdma-core, GPUNetIO, NCCL, and MSCCL++.

## Why AI systems use RDMA {#why}

A large model does not fit on one GPU, and one GPU is too slow to train it. Thus GPUs exchange data all the time. In one server or one rack, **NVLink** connects the GPUs. This is the **scale-up** domain. Between servers, network cards and switches connect them. This is the **scale-out** domain, and RDMA is its usual transport.

**RDMA** is Remote Direct Memory Access. The network card (**NIC**) reads from memory and writes to memory without the operating system kernel. With **GPUDirect RDMA**, that memory is GPU memory. The data does not go through host memory.

Two questions help you to understand each design in this series. Who moves the data? Who gives the command to move it? The first is the **data path**. The second is the **control path**.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Four generations of the GPU to NIC path: host bounce, GPUDirect RDMA, CPU proxy, and IBGDA" role="img" viewBox="0 0 960 372">
<text class="lane" x="20" y="18">1 · HOST BOUNCE</text>
<rect class="hst" height="60" rx="6" width="90" x="20" y="30"/>
<text class="tb th" x="30" y="48">CPU</text>
<rect class="acc" height="60" rx="6" width="90" x="20" y="130"/>
<text class="tb ta" x="30" y="148">GPU</text>
<rect class="hst" height="60" rx="6" width="90" x="130" y="30"/>
<text class="tb th" x="140" y="48">Host mem</text>
<rect class="dst" height="60" rx="6" width="90" x="130" y="130"/>
<text class="tb td" x="140" y="148">NIC</text>
<path class="e a" d="M110,150 C122,150 122,100 150,92" marker-end="url(#ara)"/>
<line class="e a" marker-end="url(#ara)" x1="175" x2="175" y1="90" y2="128"/>
<line class="e c" marker-end="url(#arc)" x1="80" x2="138" y1="90" y2="128"/>
<text class="lane" x="260" y="18">2 · GPUDIRECT RDMA</text>
<rect class="hst" height="60" rx="6" width="90" x="260" y="30"/>
<text class="tb th" x="270" y="48">CPU</text>
<rect class="acc" height="60" rx="6" width="90" x="260" y="130"/>
<text class="tb ta" x="270" y="148">GPU</text>
<rect class="dst" height="60" rx="6" width="90" x="370" y="130"/>
<text class="tb td" x="380" y="148">NIC</text>
<line class="e a" marker-end="url(#ara)" x1="350" x2="368" y1="160" y2="160"/>
<line class="e c" marker-end="url(#arc)" x1="340" x2="384" y1="90" y2="128"/>
<line class="e c" marker-end="url(#arc)" x1="290" x2="290" y1="128" y2="92"/>
<text class="ts tc" x="206" y="116"></text>
<text class="lane" x="500" y="18">3 · CPU PROXY</text>
<rect class="hst" height="60" rx="6" width="90" x="500" y="30"/>
<text class="tb th" x="510" y="48">CPU</text>
<text class="ti" x="510" y="64">proxy</text>
<rect class="acc" height="60" rx="6" width="90" x="500" y="130"/>
<text class="tb ta" x="510" y="148">GPU</text>
<text class="ti" x="510" y="164">kernel</text>
<rect class="dst" height="60" rx="6" width="90" x="610" y="130"/>
<text class="tb td" x="620" y="148">NIC</text>
<line class="e a" marker-end="url(#ara)" x1="590" x2="608" y1="160" y2="160"/>
<line class="e c" marker-end="url(#arc)" x1="530" x2="530" y1="128" y2="92"/>
<line class="e c" marker-end="url(#arc)" x1="580" x2="624" y1="90" y2="128"/>
<text class="lane" x="740" y="18">4 · IBGDA</text>
<rect class="bx" height="60" rx="6" width="90" x="740" y="30"/>
<text class="tb" x="750" y="48">CPU</text>
<text class="ti" x="750" y="64">setup only</text>
<rect class="acc" height="60" rx="6" width="90" x="740" y="130"/>
<text class="tb ta" x="750" y="148">GPU</text>
<text class="ti" x="750" y="164">kernel</text>
<rect class="dst" height="60" rx="6" width="90" x="850" y="130"/>
<text class="tb td" x="860" y="148">NIC</text>
<line class="e a" marker-end="url(#ara)" x1="830" x2="848" y1="150" y2="150"/>
<line class="e c" marker-end="url(#arc)" x1="830" x2="848" y1="172" y2="172"/>
<line class="rule" x1="20" x2="940" y1="210" y2="210"/>
<text class="ti" x="20" y="232">Data: two copies</text>
<text class="ti" x="20" y="250">Start: CPU</text>
<text class="ti" x="20" y="268">Use: no GDR path</text>
<text class="ti" x="260" y="232">Data: direct</text>
<text class="ti" x="260" y="250">Start: CPU, after</text>
<text class="ti" x="260" y="268">the kernel stops</text>
<text class="ti" x="500" y="232">Data: direct</text>
<text class="ti" x="500" y="250">Start: GPU kernel,</text>
<text class="ti" x="500" y="268">through a CPU thread</text>
<text class="ti" x="740" y="232">Data: direct</text>
<text class="ti" x="740" y="250">Start: GPU kernel,</text>
<text class="ti" x="740" y="268">no CPU in the path</text>
<line class="rule" x1="20" x2="940" y1="290" y2="290"/>
<line class="e a" marker-end="url(#ara)" x1="20" x2="70" y1="316" y2="316"/>
<text class="ti" x="80" y="320">data path</text>
<line class="e c" marker-end="url(#arc)" x1="190" x2="240" y1="316" y2="316"/>
<text class="ti" x="250" y="320">control path</text>
<text class="ts" x="20" y="350">Examples: 1 = old clusters or bad topology. 2 = flat RDMA apps. 3 = NCCL collectives, UCCL-EP, NCCL GIN proxy. 4 = DeepEP, NCCL GIN GDAKI.</text>
</svg></div>
<figcaption>The data path became direct first. The control path became direct later. NCCL collectives use a proxy thread, but the CPU selects the peers and the sizes before the kernel starts.</figcaption>
</figure>
</div>

### What the workloads need {#why-what-the-workloads-need}

| Workload | Message size | Who knows the destination | Usual path |
| --- | --- | --- | --- |
| Data-parallel all-reduce | Large, MB to GB | CPU, before launch | NCCL with a CPU proxy |
| Pipeline send and receive | Large | CPU, before launch | NCCL or point-to-point RDMA |
| Expert dispatch and combine | Small, approximately 7 KB for each token [DS](#src-DS){: .cite} | GPU, after the router runs | IBGDA, or a GPU-to-CPU queue and a proxy |
| KV cache transfer (prefill to decode) | Many blocks, KB to MB | Scheduler on the CPU | One-sided RDMA from the CPU |
| Weight update for RL | Very large | CPU | One-sided RDMA from the CPU |

Expert parallelism (**EP**) is the workload that made IBGDA popular. The router runs on the GPU and selects the experts for each token. The CPU does not know the destinations. If the kernel stops to tell the CPU, the GPU has no work during that time. With IBGDA, the kernel sends each token immediately.

> **Note.** RDMA does not always need GPU-initiated control. For a 1 GB message, 5 µs of control time is not important. For a 7 KB token, the wire time at 400 Gb/s is 0.14 µs. Then the control path sets the speed.
{: .prompt-info }

## The server node: where the NIC sits {#node}

RDMA performance starts with the board layout. A GPU and a NIC are PCIe devices. The path between them can be one switch, or it can go through two CPU sockets. The software can select only from the paths that the board has.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Server topology with two CPU sockets, PCIe switches, GPUs and NICs, and four path types" role="img" viewBox="0 0 960 420">
<text class="lane" x="20" y="18">SOCKET 0</text>
<text class="lane" x="500" y="18">SOCKET 1</text>
<rect class="hst" height="70" rx="6" width="440" x="20" y="30"/>
<text class="tb th" x="30" y="48">CPU 0</text>
<text class="ti" x="30" y="64">root complex 0, memory controller, host DRAM</text>
<rect class="hst" height="70" rx="6" width="440" x="500" y="30"/>
<text class="tb th" x="510" y="48">CPU 1</text>
<text class="ti" x="510" y="64">root complex 1, memory controller, host DRAM</text>
<line class="e h" marker-end="url(#arh)" marker-start="url(#arh)" x1="460" x2="500" y1="65" y2="65"/>
<text class="ts th" x="462" y="54">UPI</text>
<rect class="bx2" height="50" rx="6" width="180" x="40" y="150"/>
<text class="tb" x="50" y="168">PCIe switch A</text>
<rect class="bx2" height="50" rx="6" width="180" x="260" y="150"/>
<text class="tb" x="270" y="168">PCIe switch B</text>
<rect class="bx2" height="50" rx="6" width="180" x="520" y="150"/>
<text class="tb" x="530" y="168">PCIe switch C</text>
<rect class="bx2" height="50" rx="6" width="180" x="740" y="150"/>
<text class="tb" x="750" y="168">PCIe switch D</text>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="130" x2="130" y1="100" y2="148"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="350" x2="350" y1="100" y2="148"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="610" x2="610" y1="100" y2="148"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="830" x2="830" y1="100" y2="148"/>
<rect class="acc" height="56" rx="6" width="92" x="30" y="250"/>
<text class="tb ta" x="40" y="268">GPU 0</text>
<rect class="dst" height="56" rx="6" width="92" x="138" y="250"/>
<text class="tb td" x="148" y="268">NIC 0</text>
<rect class="acc" height="56" rx="6" width="92" x="250" y="250"/>
<text class="tb ta" x="260" y="268">GPU 1</text>
<rect class="dst" height="56" rx="6" width="92" x="358" y="250"/>
<text class="tb td" x="368" y="268">NIC 1</text>
<rect class="acc" height="56" rx="6" width="92" x="510" y="250"/>
<text class="tb ta" x="520" y="268">GPU 2</text>
<rect class="dst" height="56" rx="6" width="92" x="618" y="250"/>
<text class="tb td" x="628" y="268">NIC 2</text>
<rect class="acc" height="56" rx="6" width="92" x="730" y="250"/>
<text class="tb ta" x="740" y="268">GPU 3</text>
<rect class="dst" height="56" rx="6" width="92" x="838" y="250"/>
<text class="tb td" x="848" y="268">NIC 3</text>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="76" x2="76" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="184" x2="184" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="296" x2="296" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="404" x2="404" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="556" x2="556" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="664" x2="664" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="776" x2="776" y1="200" y2="248"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="884" x2="884" y1="200" y2="248"/>
<path class="e a" d="M90,248 C90,212 170,212 170,246" marker-end="url(#ara)"/>
<path class="e w" d="M114,248 C130,44 372,44 396,246" marker-end="url(#arw)"/>
<rect class="bx" height="30" rx="6" width="788" x="30" y="336"/>
<text class="tb" x="40" y="354">NVLink switch: connects all GPUs, separate from PCIe</text>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="76" x2="76" y1="306" y2="334"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="296" x2="296" y1="306" y2="334"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="556" x2="556" y1="306" y2="334"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="776" x2="776" y1="306" y2="334"/>
<text class="ts ta" x="20" y="394">GPU 0 to NIC 0: one switch (PIX). Best path.</text>
<text class="ts tw" x="420" y="394">GPU 0 to NIC 1: through the CPU (PHB). Slower, NCCL avoids it.</text>
<text class="ts" x="20" y="412">GPU 0 to NIC 2 crosses UPI (SYS). This is the worst path.</text>
</svg></div>
<figcaption>A usual two-socket GPU server. Each GPU has a near NIC under the same PCIe switch. The short path uses PCIe peer-to-peer, and the CPU does not touch the data.</figcaption>
</figure>
</div>

### Path types {#node-path-types}

NCCL and `nvidia-smi topo -m` use these names. `NCCL_NET_GDR_LEVEL` sets the maximum distance for GPUDirect RDMA. [ENV](#src-ENV){: .cite}

| Name | Path from GPU to NIC | GPUDirect RDMA |
| --- | --- | --- |
| `PIX` | One PCIe switch | Yes |
| `PXB` | More than one PCIe switch, no CPU | Yes. This is the usual NCCL limit |
| `PHB` | Through the CPU root complex | Off by default on PCIe systems |
| `SYS` | Through the link between the CPU sockets | Off by default |
| `P2C` | NIC to CPU by PCIe, then CPU to GPU by NVLink-C2C | Yes, on Grace systems. On by default since NCCL 2.27 |

### Speeds to remember {#node-speeds-to-remember}

Look for the slowest link in the path. These are peak rates in one direction.

| Link | Rate | Comparison |
| --- | --- | --- |
| PCIe Gen4 x16 | 31.5 GB/s | Just sufficient for one 200 Gb/s NIC |
| PCIe Gen5 x16 | 63 GB/s | Sufficient for one 400 Gb/s NIC (50 GB/s) |
| PCIe Gen6 x16 | Approximately 121 GB/s | Sufficient for one 800 Gb/s NIC (100 GB/s) |
| NVLink-C2C (Grace to GPU) | 450 GB/s | Coherent memory access between the CPU and the GPU |
| NVLink 4 (H100) | 450 GB/s | Nine times the rate of one 400 Gb/s NIC |
| HBM3 (H100) | 3,350 GB/s, read and write together | Memory is not the limit for RDMA |

Thus a 400 Gb/s NIC needs a Gen5 x16 slot. In a Gen4 x16 slot, the PCIe bus limits it to approximately 250 Gb/s. The NIC reports a 400 Gb/s link, and the applications do not get it.

### Newer boards change the path {#node-newer-boards-change-the-path}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Three board designs: PCIe switch, Grace Hopper C2C, and ConnectX-8 Data Direct" role="img" viewBox="0 0 960 290">
<text class="lane" x="20" y="18">A · X86 + PCIE SWITCH</text>
<rect class="hst" height="54" rx="6" width="110" x="20" y="30"/>
<text class="tb th" x="30" y="48">CPU</text>
<rect class="bx2" height="44" rx="6" width="130" x="90" y="120"/>
<text class="tb" x="100" y="138">PCIe switch</text>
<rect class="acc" height="54" rx="6" width="110" x="20" y="200"/>
<text class="tb ta" x="30" y="218">GPU</text>
<rect class="dst" height="54" rx="6" width="110" x="170" y="200"/>
<text class="tb td" x="180" y="218">NIC</text>
<line class="e c" marker-end="url(#arc)" marker-start="url(#arc)" x1="76" x2="130" y1="84" y2="118"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="120" x2="76" y1="164" y2="198"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="190" x2="224" y1="164" y2="198"/>
<text class="lane" x="340" y="18">B · GRACE HOPPER</text>
<rect class="hst" height="54" rx="6" width="110" x="340" y="30"/>
<text class="tb th" x="350" y="48">Grace CPU</text>
<rect class="acc" height="54" rx="6" width="110" x="340" y="200"/>
<text class="tb ta" x="350" y="218">GPU</text>
<rect class="dst" height="54" rx="6" width="110" x="500" y="30"/>
<text class="tb td" x="510" y="48">NIC</text>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="395" x2="395" y1="84" y2="198"/>
<text class="ts ta" x="404" y="136">NVLink-C2C</text>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="450" x2="498" y1="57" y2="57"/>
<text class="ts" x="500" y="104">Data goes through</text>
<text class="ts" x="500" y="120">the CPU chip.</text>
<text class="lane" x="670" y="18">C · CX-8 DATA DIRECT</text>
<rect class="hst" height="54" rx="6" width="110" x="670" y="30"/>
<text class="tb th" x="680" y="48">Grace CPU</text>
<rect class="acc" height="54" rx="6" width="110" x="670" y="200"/>
<text class="tb ta" x="680" y="218">GPU</text>
<rect class="dst" height="60" rx="6" width="120" x="820" y="110"/>
<text class="tb td" x="830" y="128">CX-8 NIC</text>
<text class="ti" x="830" y="144">+ PCIe switch</text>
<line class="e c" marker-end="url(#arc)" marker-start="url(#arc)" x1="725" x2="725" y1="84" y2="198"/>
<line class="e c" marker-end="url(#arc)" marker-start="url(#arc)" x1="780" x2="840" y1="57" y2="108"/>
<text class="ts tc" x="826" y="80">control</text>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="780" x2="850" y1="226" y2="172"/>
<text class="ts ta" x="826" y="226">data, Gen6</text>
<text class="ts" x="20" y="280">Solid orange = payload. Blue = control and queues. In design C, the two use different buses. The text about order gives the effect.</text>
</svg></div>
<figcaption>Three board designs. In design C, the NIC has one more PCIe function, the <b>Data Direct</b> function, on the GPU side. The payload does not use the C2C link. <a class="cite" href="#src-CX8">CX8</a> <a class="cite" href="#src-GB">GB</a></figcaption>
</figure>
</div>

> **Caution.** On Grace Blackwell with ConnectX-8, GPUDirect RDMA needs the correct PCIe Access Control Services (ACS) settings and the correct pair of functions. NVIDIA supplies the tool `rdma_topo` to find them. [GB](#src-GB){: .cite}
{: .prompt-warning }

### Rails {#node-rails}

A training server usually has one NIC for each GPU. A **rail** is the set of all NICs with the same index, such as NIC 0 of each server. In a rail-optimized network, all NICs of one rail connect to the same leaf switch. Traffic between two GPUs with the same index crosses only one switch.

If GPU 0 must send to GPU 3 on a different server, it has two options. It can cross the spine switches. Or it can send by NVLink to a local GPU that is near the correct NIC. NCCL calls the second option **PXN**.

## PCIe: the bus below RDMA {#pcie}

Most RDMA behavior that looks strange is PCIe behavior. You need only five ideas.

### 1. A BAR makes a device look like memory {#pcie-1-a-bar-makes-a-device-look-like-memory}

Each PCIe device has Base Address Registers (**BARs**). A BAR gives the device a range of physical addresses. A CPU store to that range becomes a PCIe write to the device. This is memory-mapped I/O (**MMIO**).

Two BARs are important here. The NIC has a BAR that contains its doorbell registers. The GPU has **BAR1**, a window into GPU memory. GPUDirect RDMA uses BAR1: the NIC writes to a BAR1 address, and the GPU puts the bytes in GPU memory. [GDR](#src-GDR){: .cite}

### 2. MMIO and DMA go in opposite directions {#pcie-2-mmio-and-dma-go-in-opposite-directions}

With MMIO, a processor starts the PCIe transaction. With Direct Memory Access (**DMA**), the device starts it. A doorbell is MMIO. The NIC gets the descriptor and the payload with DMA.

### 3. Writes are posted, and reads are not {#pcie-3-writes-are-posted-and-reads-are-not}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Posted PCIe write compared with non-posted PCIe read" role="img" viewBox="0 0 960 250">
<text class="lane" x="20" y="18">POSTED WRITE</text>
<rect class="hst" height="170" rx="6" width="90" x="20" y="30"/>
<text class="tb th" x="30" y="48">CPU</text>
<rect class="dst" height="170" rx="6" width="90" x="320" y="30"/>
<text class="tb td" x="330" y="48">NIC</text>
<line class="e a" marker-end="url(#ara)" x1="110" x2="318" y1="70" y2="70"/>
<text class="ts" x="130" y="62">MemWr (address, data)</text>
<text class="ts" x="130" y="100">The CPU continues at once.</text>
<text class="ts" x="130" y="116">No reply comes back.</text>
<text class="ts" x="130" y="132">Stays behind older writes.</text>
<text class="lane" x="500" y="18">NON-POSTED READ</text>
<rect class="dst" height="170" rx="6" width="90" x="500" y="30"/>
<text class="tb td" x="510" y="48">NIC</text>
<rect class="acc" height="170" rx="6" width="110" x="830" y="30"/>
<text class="tb ta" x="840" y="48">GPU memory</text>
<line class="e c" marker-end="url(#arc)" x1="590" x2="828" y1="62" y2="62"/>
<text class="ts" x="606" y="54">MemRd (address, length, tag)</text>
<line class="e a" marker-end="url(#ara)" x1="828" x2="592" y1="112" y2="112"/>
<text class="ts" x="630" y="104">CplD (tag, data part 1)</text>
<line class="e a" marker-end="url(#ara)" x1="828" x2="592" y1="142" y2="142"/>
<text class="ts" x="630" y="134">CplD (tag, data part 2)</text>
<text class="ts" x="604" y="172">Wait: approximately 0.5 to 1 µs.</text>
<text class="ts" x="604" y="188">Many reads are open together.</text>
<text class="ts" x="20" y="232">One measurement on a Xeon E5 server: a 64-byte DMA read has a median latency of 547 ns.</text>
</svg></div>
<figcaption>A write is one-way, so it is cheap for the sender. A read needs a round trip. This difference explains most of the design rules below. <a class="cite" href="#src-PB">PB</a></figcaption>
</figure>
</div>

The result for design: **push data with writes, and do not poll across PCIe with reads**. Put a flag in the memory of the processor that polls it.

### 4. Order rules {#pcie-4-order-rules}

PCIe gives an order only between transactions on the **same path**. These are the default rules.

| Second transaction | Can it pass an older write? | Use in RDMA |
| --- | --- | --- |
| Write | No | If the flag is there, the data before it is there |
| Read request | No | A read pushes all older writes to the destination. This is a **flush** |
| Read completion | No | When the read data returns, the older writes in that direction are complete |

The **Relaxed Ordering** bit in the packet header removes the first and third rules for that packet. A write with this bit can pass an older write that is blocked. In virtual machines, this can increase the bandwidth a lot. But it also removes the "flag after data" guarantee.

The rules say nothing about two different destinations. If the NIC writes data to the GPU and a completion to host memory, the completion can be visible first. Read [Order, completion, and visibility on GPU memory](#order) for the solutions.

### 5. Small transactions waste the bus {#pcie-5-small-transactions-waste-the-bus}

Each PCIe packet has approximately 20 to 26 bytes of header. [KA](#src-KA){: .cite} An 8-byte write uses the bus with an efficiency below 30%. Thus CPUs combine stores to a NIC BAR into one 64-byte write. This is **write combining**. A DMA read by the NIC is also better than many MMIO writes by the CPU.

> **Note.** Read the PCIe state before you look at the network. `lspci -vv` shows `LnkSta` (speed and width), `MaxPayload`, and `MaxReadReq`. A NIC that started at x8 in place of x16 is a frequent cause of "half bandwidth".
{: .prompt-info }

## Inside the RDMA NIC {#nic}

An RDMA NIC is a processor with a fixed function. It reads commands from queues in memory, executes a network transport, and writes results to queues in memory. The transport (packets, acknowledgments, retransmission) is in hardware. This is the main difference from a usual NIC.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Block diagram of an RDMA NIC with doorbells, schedulers, context cache, DMA engine and transport" role="img" viewBox="0 0 960 400">
<rect class="bx2" height="320" rx="6" width="150" x="20" y="30"/>
<text class="tb" x="30" y="48">System memory</text>
<text class="ti" x="30" y="64">host or GPU memory</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="100"/>
<text class="ti" text-anchor="middle" x="94" y="116">SQ ring (WQEs)</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="132"/>
<text class="ti" text-anchor="middle" x="94" y="148">RQ ring (WQEs)</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="164"/>
<text class="ti" text-anchor="middle" x="94" y="180">CQ ring (CQEs)</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="196"/>
<text class="ti" text-anchor="middle" x="94" y="212">doorbell records</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="228"/>
<text class="ti" text-anchor="middle" x="94" y="244">payload buffers</text>
<rect class="bx" height="24" rx="3" width="120" x="34" y="264"/>
<text class="ti" text-anchor="middle" x="94" y="280">ICM: contexts</text>
<text class="ts" x="34" y="306">full QPC, MTT, MPT</text>
<text class="lane" x="250" y="18">NIC CHIP</text>
<rect class="bx" height="320" rx="6" width="610" x="240" y="30"/>
<rect class="dst" height="56" rx="6" width="150" x="260" y="50"/>
<text class="tb td" x="270" y="68">Doorbells (UAR)</text>
<text class="ti" x="270" y="84">MMIO pages</text>
<rect class="dst" height="56" rx="6" width="150" x="260" y="128"/>
<text class="tb td" x="270" y="146">WQE fetch</text>
<text class="ti" x="270" y="162">reads the SQ</text>
<rect class="dst" height="40" rx="6" width="150" x="260" y="200"/>
<text class="tb td" x="270" y="218">CQE writer</text>
<rect class="dst" height="50" rx="6" width="150" x="260" y="290"/>
<text class="tb td" x="270" y="308">DMA engine</text>
<text class="ti" x="270" y="324">reads, writes</text>
<rect class="dst" height="100" rx="6" width="170" x="450" y="50"/>
<text class="tb td" x="460" y="68">Scheduler</text>
<text class="ti" x="460" y="84">selects a QP</text>
<text class="ti" x="460" y="99">applies the rate</text>
<text class="ti" x="460" y="114">from congestion control</text>
<rect class="acc" height="154" rx="6" width="170" x="450" y="180"/>
<text class="tb ta" x="460" y="198">Context cache (SRAM)</text>
<text class="ti" x="460" y="214">QPC: QP state, PSN</text>
<text class="ti" x="460" y="229">MPT: key, range, rights</text>
<text class="ti" x="460" y="244">MTT: address map</text>
<text class="ti" x="460" y="259">WQE cache</text>
<rect class="dst" height="130" rx="6" width="170" x="660" y="50"/>
<text class="tb td" x="670" y="68">Send transport</text>
<text class="ti" x="670" y="84">makes packets, adds PSN</text>
<text class="ti" x="670" y="99">keeps packets for retry</text>
<text class="ti" x="670" y="114">starts the timer</text>
<rect class="dst" height="130" rx="6" width="170" x="660" y="204"/>
<text class="tb td" x="670" y="222">Receive transport</text>
<text class="ti" x="670" y="238">checks PSN and rkey</text>
<text class="ti" x="670" y="253">sends ACK or NAK</text>
<text class="ti" x="670" y="268">places data</text>
<rect class="cl" height="130" rx="6" width="66" x="880" y="120"/>
<text class="tb tc" x="890" y="138">Port</text>
<line class="e c" marker-end="url(#arc)" x1="170" x2="258" y1="78" y2="78"/>
<text class="ts" x="178" y="70">doorbell</text>
<line class="e c" marker-end="url(#arc)" x1="258" x2="172" y1="156" y2="156"/>
<line class="e c" marker-end="url(#arc)" x1="258" x2="172" y1="216" y2="180"/>
<line class="e a" marker-end="url(#ara)" marker-start="url(#ara)" x1="258" x2="172" y1="310" y2="244"/>
<line class="e dash" marker-end="url(#arm)" marker-start="url(#arm)" x1="172" x2="448" y1="276" y2="276"/>
<text class="ts" x="300" y="270">cache miss</text>
<line class="e" marker-end="url(#ar)" x1="410" x2="448" y1="78" y2="78"/>
<line class="e" marker-end="url(#ar)" x1="620" x2="658" y1="100" y2="100"/>
<line class="e a" marker-end="url(#ara)" x1="830" x2="878" y1="130" y2="150"/>
<line class="e a" marker-end="url(#ara)" x1="878" x2="832" y1="220" y2="250"/>
<text class="ts" x="20" y="376">The blocks are functional. NVIDIA does not publish the exact internal design. The names QPC, MPT, MTT, and ICM are usual in drivers and papers.</text>
</svg></div>
<figcaption>The NIC keeps only a part of its state on the chip. The full tables are in host memory, in an area that the mlx5 driver calls <b>ICM</b>. When the state is not in the cache, the NIC does a PCIe read first.</figcaption>
</figure>
</div>

### The tables that the NIC reads for each packet {#nic-the-tables-that-the-nic-reads-for-each-packet}

| Table | One entry for each | Contents | Used when |
| --- | --- | --- | --- |
| **QPC** (QP context) | Queue pair | State, peer address, next PSN, ring pointers, rate | Each packet and each doorbell |
| **MPT** (memory protection table) | Memory key | Start, length, access rights, protection domain | Each lkey or rkey check |
| **MTT** (memory translation table) | Page of registered memory | Virtual address to bus address | Each DMA |

The SRNIC paper gives numbers for an older NIC, the ConnectX-5. It has approximately 2 MB of on-chip memory, and one QPC is approximately 375 bytes. Simple division gives 5,600 QPs. But the measured throughput started to decrease at 256 QPs. The paper measured more cache misses and more PCIe traffic at that point. From 128 to 16,384 QPs, a ConnectX-6 lost 46% of its throughput. [SR](#src-SR){: .cite}

Newer NICs are better. NVIDIA shows full 800 Gb/s bandwidth from 1 QP to 4,000 QPs on ConnectX-8, for messages of 64 KB or more. [CX8](#src-CX8){: .cite} With small messages, each message can need a different QPC, so the number of QPs stays important.

### Why page size is important {#nic-why-page-size-is-important}

One MTT entry is 8 bytes and maps one page. Use the calculator to see the size of the table for your registered memory.

<div class="gn">
<div class="stepper" id="mtt">
<div class="srow"><span class="lbl">Registered memory</span><input aria-label="Registered memory size" id="mG" max="8" min="0" type="range" value="4"/><span class="mono" id="mGv"></span></div>
<div class="srow"><span class="lbl">Page size</span><span id="mP"></span></div>
<div class="out3" id="mOut"></div>
</div>
</div>

With 4 KB pages, 4 GB needs 8 MB of MTT. That is larger than the on-chip memory of the ConnectX-5. With 2 MB pages, the same memory needs 16 KB. Thus use huge pages for host memory. The CUDA driver maps GPU memory with large pages, and BAR1 uses 64 KB pages or larger.

### Numbers for current NICs {#nic-numbers-for-current-nics}

| NIC | Port rate | Message rate | Host bus |
| --- | --- | --- | --- |
| ConnectX-5 | 100 Gb/s | up to 200 M messages/s | Gen3 or Gen4 x16 |
| ConnectX-6 | 200 Gb/s | 215 M messages/s [IB](#src-IB){: .cite} | Gen4 x16 |
| ConnectX-7 | 400 Gb/s | 330 to 370 M messages/s [CX7](#src-CX7){: .cite} | Gen5 x16, up to 32 lanes |
| ConnectX-8 | 800 Gb/s | not given in the source | Gen6, 48 lanes, with a PCIe switch [CX8](#src-CX8){: .cite} |

A NIC thus has **two limits**: bytes for each second and messages for each second. At 400 Gb/s and 350 M messages/s, the two limits are equal at 143 bytes. Below that size, the message rate is the limit. In practice, the software reaches its own limit much earlier.

## Verbs objects, and what each one is in hardware {#objects}

**libibverbs** is the usual programming interface. Each object has a direct relation to a table or a ring in [Inside the RDMA NIC](#nic).

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Relation between verbs objects: context, PD, MR, CQ, QP" role="img" viewBox="0 0 960 330">
<rect class="bx" height="300" rx="6" width="920" x="20" y="20"/>
<text class="tb" x="30" y="38">ibv_context</text>
<text class="ti" x="30" y="54">one open NIC port set: gives the doorbell pages (UAR)</text>
<rect class="bx2" height="236" rx="6" width="600" x="40" y="70"/>
<text class="tb" x="50" y="88">PD: protection domain</text>
<text class="ti" x="50" y="104">a QP can use an MR only if the two have the same PD</text>
<rect class="acc" height="160" rx="6" width="170" x="60" y="126"/>
<text class="tb ta" x="70" y="144">MR</text>
<text class="ti" x="70" y="160">address + length</text>
<text class="ti" x="70" y="175">access rights</text>
<text class="ti" x="70" y="190">lkey: local use</text>
<text class="ti" x="70" y="205">rkey: remote use</text>
<text class="ti" x="70" y="220">hardware: MPT + MTT</text>
<rect class="dst" height="160" rx="6" width="170" x="260" y="126"/>
<text class="tb td" x="270" y="144">QP (type RC)</text>
<text class="ti" x="270" y="160">SQ: send queue</text>
<text class="ti" x="270" y="175">RQ: receive queue</text>
<text class="ti" x="270" y="190">QPN: 24-bit number</text>
<text class="ti" x="270" y="205">state: RTS</text>
<text class="ti" x="270" y="220">hardware: QPC</text>
<rect class="bx" height="70" rx="6" width="160" x="460" y="126"/>
<text class="tb" x="470" y="144">SRQ (optional)</text>
<text class="ti" x="470" y="160">shared RQ for</text>
<text class="ti" x="470" y="175">many QPs</text>
<rect class="bx" height="74" rx="6" width="160" x="460" y="212"/>
<text class="tb" x="470" y="230">AH (UD, SRD)</text>
<text class="ti" x="470" y="246">address of a peer</text>
<text class="ti" x="470" y="261">for each request</text>
<rect class="hst" height="80" rx="6" width="220" x="680" y="126"/>
<text class="tb th" x="690" y="144">CQ for sends</text>
<text class="ti" x="690" y="160">ring of 64-byte CQEs</text>
<text class="ti" x="690" y="175">many QPs can use one CQ</text>
<rect class="hst" height="80" rx="6" width="220" x="680" y="224"/>
<text class="tb th" x="690" y="242">CQ for receives</text>
<text class="ti" x="690" y="258">ring of 64-byte CQEs</text>
<text class="ti" x="690" y="273">can be the same CQ</text>
<path class="e" d="M420,126 C440,106 620,106 678,144" marker-end="url(#ar)"/>
<path class="e" d="M430,270 C440,300 600,312 678,276" marker-end="url(#ar)"/>
<line class="e" marker-end="url(#ar)" marker-start="url(#ar)" x1="232" x2="258" y1="206" y2="206"/>
</svg></div>
<figcaption>The verbs objects. You make them one time, at setup. During the transfer, the program touches only the rings and the doorbell.</figcaption>
</figure>
</div>

### Operations {#objects-operations}

| Operation | Who gives the remote address | Remote CPU work | Remote CQE | Response on the wire |
| --- | --- | --- | --- | --- |
| **Send / Receive** | The receiver, in a receive WQE | Must post a receive first | Yes | ACK |
| **Write** | The sender (address + rkey) | None | No | ACK |
| **Write with immediate** | The sender | Must post a receive first | Yes, with a 32-bit value | ACK |
| **Read** | The sender | None | No | The data |
| **Atomic** (fetch-add, compare-swap) | The sender, 8 bytes, aligned | None | No | The old value |

Write, read, and atomic are **one-sided**: the remote software does not take part. Send and receive are **two-sided**. Write with immediate is a mix. The sender gives the data address, but the operation uses one receive WQE for the notification.

### QP types {#objects-qp-types}

| Type | Connection | Reliable | Order | Operations | Maximum message |
| --- | --- | --- | --- | --- | --- |
| **RC** | One QP to one QP | Yes | Yes, in each QP | All | 1 GiB on NVIDIA NICs |
| **UC** | One QP to one QP | No | Lost messages are not sent again | Send, write | 1 GiB on NVIDIA NICs |
| **UD** | One QP to many | No | No | Send only | One MTU, 4 KB maximum |
| **DC** (NVIDIA) | Connects when necessary | Yes | Yes, in one connection | All | Same as RC |
| **SRD** (AWS EFA) | One QP to many | Yes | No | Write, read, send | Different for each operation |

AI systems on InfiniBand and RoCE use RC most of the time. The cost of RC is the number of QPs. If each of N GPUs connects to all peers, each GPU needs N − 1 QPs, multiplied by the QPs for each connection. The same GPU needs only a few SRD QPs.

### Connect two QPs {#objects-connect-two-qps}

An RC QP is a state machine. The software moves it from state to state with `ibv_modify_qp`. The peers first exchange their data on a different channel, usually TCP. This is the **out-of-band** exchange.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="QP state machine from RESET to RTS and ERR" role="img" viewBox="0 0 960 250">
<rect class="bx" height="60" rx="6" width="110" x="20" y="40"/>
<text class="tb" x="30" y="58">RESET</text>
<text class="ti" x="30" y="74">new QP</text>
<rect class="dst" height="60" rx="6" width="150" x="200" y="40"/>
<text class="tb td" x="210" y="58">INIT</text>
<text class="ti" x="210" y="74">can post receives</text>
<rect class="dst" height="60" rx="6" width="170" x="450" y="40"/>
<text class="tb td" x="460" y="58">RTR</text>
<text class="ti" x="460" y="74">can receive</text>
<rect class="acc" height="60" rx="6" width="190" x="740" y="40"/>
<text class="tb ta" x="750" y="58">RTS</text>
<text class="ti" x="750" y="74">can send and receive</text>
<line class="e" marker-end="url(#ar)" x1="130" x2="198" y1="70" y2="70"/>
<line class="e" marker-end="url(#ar)" x1="350" x2="448" y1="70" y2="70"/>
<line class="e" marker-end="url(#ar)" x1="620" x2="738" y1="70" y2="70"/>
<text class="ts" x="186" y="124">port, pkey,</text>
<text class="ts" x="186" y="140">access rights</text>
<text class="ts" x="356" y="124">peer QPN, peer address (LID or GID),</text>
<text class="ts" x="356" y="140">path MTU, receive PSN,</text>
<text class="ts" x="356" y="156">maximum incoming reads, RNR timer</text>
<text class="ts" x="660" y="124">send PSN, timeout, retry count,</text>
<text class="ts" x="660" y="140">RNR retry, maximum reads in flight</text>
<rect class="bx2" height="54" rx="6" width="170" x="450" y="186"/>
<text class="tb" x="460" y="204">ERR</text>
<text class="ti" x="460" y="220">all WQEs flush</text>
<path class="e w" d="M922,102 C922,196 800,212 622,212" marker-end="url(#arw)"/>
<text class="ts tw" x="690" y="236">any fatal error</text>
<path class="e dash" d="M448,214 C200,214 75,180 75,102" marker-end="url(#arm)"/>
<text class="ts" x="130" y="236">reset, then connect again</text>
</svg></div>
<figcaption>QP states. RTR means ready to receive. RTS means ready to send. A QP in the ERR state does not repair itself.</figcaption>
</figure>
</div>

| Parameter | Meaning | Typical value |
| --- | --- | --- |
| `timeout` | Wait time for an ACK: 4.096 µs × 2<sup>timeout</sup> | NCCL default is 20, thus 4.3 s [ENV](#src-ENV){: .cite} |
| `retry_cnt` | Number of retries after a timeout | 7, thus approximately 30 s before an error |
| `rnr_retry` | Retries when the peer has no receive WQE | 7, and 7 means no limit |
| `max_rd_atomic` | Reads and atomics in flight from this QP | 16 on many NICs |
| `path_mtu` | Payload bytes in one packet | 4096 if the fabric permits it |

### Register GPU memory {#objects-register-gpu-memory}

**Registration** does three things. It pins the pages, so their addresses do not change. It gives the bus addresses to the NIC (MTT). And it makes a key with access rights (MPT).

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Two ways to register GPU memory: nvidia-peermem and DMA-BUF" role="img" viewBox="0 0 960 236">
<text class="lane" x="20" y="18">NVIDIA-PEERMEM (OLDER)</text>
<rect class="acc" height="50" rx="6" width="130" x="20" y="30"/>
<text class="tb ta" x="30" y="48">cudaMalloc</text>
<text class="ti" x="30" y="64">pointer</text>
<rect class="hst" height="50" rx="6" width="130" x="190" y="30"/>
<text class="tb th" x="200" y="48">ibv_reg_mr</text>
<text class="ti" x="200" y="64">pointer</text>
<rect class="bx" height="50" rx="6" width="150" x="360" y="30"/>
<text class="tb" x="370" y="48">peermem module</text>
<text class="ti" x="370" y="64">finds the owner</text>
<rect class="bx" height="50" rx="6" width="160" x="550" y="30"/>
<text class="tb" x="560" y="48">NVIDIA driver</text>
<text class="ti" x="560" y="64">pins, maps BAR1</text>
<rect class="dst" height="50" rx="6" width="190" x="750" y="30"/>
<text class="tb td" x="760" y="48">NIC driver</text>
<text class="ti" x="760" y="64">MTT + lkey, rkey</text>
<line class="e" marker-end="url(#ar)" x1="150" x2="188" y1="55" y2="55"/>
<line class="e" marker-end="url(#ar)" x1="320" x2="358" y1="55" y2="55"/>
<line class="e" marker-end="url(#ar)" x1="510" x2="548" y1="55" y2="55"/>
<line class="e" marker-end="url(#ar)" x1="710" x2="748" y1="55" y2="55"/>
<text class="lane" x="20" y="128">DMA-BUF (STANDARD LINUX)</text>
<rect class="acc" height="50" rx="6" width="130" x="20" y="140"/>
<text class="tb ta" x="30" y="158">cudaMalloc</text>
<text class="ti" x="30" y="174">pointer</text>
<rect class="hst" height="50" rx="6" width="290" x="190" y="140"/>
<text class="tb th" x="200" y="158">cuMemGetHandleForAddressRange</text>
<text class="ti" x="200" y="174">file descriptor</text>
<rect class="hst" height="50" rx="6" width="190" x="520" y="140"/>
<text class="tb th" x="530" y="158">ibv_reg_dmabuf_mr</text>
<text class="ti" x="530" y="174">file descriptor + offset</text>
<rect class="dst" height="50" rx="6" width="190" x="750" y="140"/>
<text class="tb td" x="760" y="158">NIC driver</text>
<text class="ti" x="760" y="174">MTT + lkey, rkey</text>
<line class="e" marker-end="url(#ar)" x1="150" x2="188" y1="165" y2="165"/>
<line class="e" marker-end="url(#ar)" x1="480" x2="518" y1="165" y2="165"/>
<line class="e" marker-end="url(#ar)" x1="710" x2="748" y1="165" y2="165"/>
<text class="ts" x="20" y="222">The results are the same: an lkey and an rkey. DMA-BUF does not need an additional kernel module from NVIDIA.</text>
</svg></div>
<figcaption>Two ways to register GPU memory. Use DMA-BUF for new software.</figcaption>
</figure>
</div>

**Register GPU memory with DMA-BUF (from the lab program)**

```cpp
CUdeviceptr buf; int fd; unsigned int on = 1;
const size_t LEN = 2 << 20;
cuMemAlloc(&buf, LEN);
cuPointerSetAttribute(&on, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, buf);   // CUDA copies are then synchronous
cuMemGetHandleForAddressRange(&fd, buf, LEN, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
ibv_mr *mr = ibv_reg_dmabuf_mr(pd, 0, LEN, (uint64_t)buf, fd,
    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
```

> **Caution.** Registration can take milliseconds. [GDR](#src-GDR){: .cite} Do it one time, at setup. Libraries keep a **registration cache**. If you free a buffer and allocate a new one at the same address, the old key is not correct. The cache must see that the buffer changed.
{: .prompt-warning }

> **Note.** An rkey gives almost no security. It is a 32-bit number, and the NIC checks only the key, the address range, the rights, and the PD. RDMA has no encryption by default. Keep the RDMA network isolated.
{: .prompt-info }

## The life of one RDMA write {#life}

This is the most important figure in the document. Select who controls the NIC, and then go through the steps. Look at two things: which processor does the step, and how many times the step crosses PCIe.

<div class="gn">
<div class="stepper" id="flow">
<div class="srow"><span class="lbl">Control by</span>
<button aria-pressed="true" class="chip" data-m="cpu" type="button">CPU</button>
<button aria-pressed="false" class="chip" data-m="gda" type="button">GPU (IBGDA)</button>
<button aria-pressed="false" class="chip" data-m="proxy" type="button">GPU + CPU proxy</button></div>
<div class="scroll fig-in">
<svg aria-label="Interactive map of two nodes" id="flowSvg" role="img" viewBox="0 0 960 350">
</svg></div>
<div aria-live="polite" class="desc" id="flowDesc"></div>
<div class="srow ctl"><button id="fPrev" type="button">← Back</button><button id="fNext" type="button">Next →</button><span class="ts-note" id="fCount"></span></div>
</div>
</div>

The three paths have the same steps on the wire. Only the control steps are different. With CPU control, the WQE and the CQE are in host memory. With IBGDA, they are in GPU memory, and the GPU writes the doorbell across PCIe. With a proxy, the GPU writes one small command, and the CPU does the remaining control work.

> **Note.** Count the PCIe round trips in the critical path. For a write, the NIC reads the WQE (one round trip) and then reads the payload (one round trip). With **BlueFlame** and **inline data**, the CPU pushes the WQE and the payload with the doorbell. Then the NIC needs no read. This gives the minimum latency for very small messages.
{: .prompt-info }

## Queues, doorbells, and completions in bytes {#bytes}

IBGDA means that a GPU kernel writes these bytes. Thus you must know them. This section uses the mlx5 format of NVIDIA ConnectX NICs. Each NIC vendor has a different format. [RC](#src-RC){: .cite}

### The send WQE {#bytes-the-send-wqe}

A **WQE** (work queue entry) has segments of 16 bytes. The send queue has slots of 64 bytes. A write needs three segments, and a fetch-add needs four. Thus each one fits in one slot. All fields are **big-endian**.

<div class="gn">
<figure class="fig" id="fig-wqe">
<div class="scroll">
<svg aria-label="Byte layout of an RDMA write WQE and a fetch-add WQE" role="img" viewBox="0 0 960 330">
<text class="lane" x="130" y="16">BYTES 0-3</text>
<text class="lane" x="325" y="16">4-7</text>
<text class="lane" x="520" y="16">8-11</text>
<text class="lane" x="715" y="16">12-15</text>
<text class="ti" x="14" y="44">0x00 ctrl</text>
<rect class="dst" height="32" rx="3" width="190" x="130" y="24"/>
<text class="ti" text-anchor="middle" x="225" y="44">index&lt;&lt;8</text>
<rect class="dst" height="32" rx="3" width="190" x="325" y="24"/>
<text class="ti" text-anchor="middle" x="420" y="44">QPN&lt;&lt;8</text>
<rect class="dst" height="32" rx="3" width="190" x="520" y="24"/>
<text class="ti" text-anchor="middle" x="615" y="44">flags (last byte)</text>
<rect class="dst" height="32" rx="3" width="190" x="715" y="24"/>
<text class="ti" text-anchor="middle" x="810" y="44">immediate</text>
<text class="ti" x="14" y="82">0x10 raddr</text>
<rect class="cl" height="32" rx="3" width="385" x="130" y="62"/>
<text class="ti" text-anchor="middle" x="322.5" y="82">remote address (64 bits)</text>
<rect class="cl" height="32" rx="3" width="190" x="520" y="62"/>
<text class="ti" text-anchor="middle" x="615" y="82">rkey</text>
<rect class="bx2" height="32" rx="3" width="190" x="715" y="62"/>
<text class="ti" text-anchor="middle" x="810" y="82">reserved</text>
<text class="ti" x="14" y="120">0x20 data</text>
<rect class="acc" height="32" rx="3" width="190" x="130" y="100"/>
<text class="ti" text-anchor="middle" x="225" y="120">byte count</text>
<rect class="acc" height="32" rx="3" width="190" x="325" y="100"/>
<text class="ti" text-anchor="middle" x="420" y="120">lkey</text>
<rect class="acc" height="32" rx="3" width="385" x="520" y="100"/>
<text class="ti" text-anchor="middle" x="712.5" y="120">local address (64 bits)</text>
<text class="ts" x="14" y="152">Write: the size field (ds) is 3. Bytes 0x30 to 0x3f are not used.</text>
<line class="rule" x1="14" x2="940" y1="166" y2="166"/>
<text class="ti" x="14" y="196">0x00-0x1f</text>
<rect class="bx2" height="32" rx="3" width="775" x="130" y="176"/>
<text class="ti" text-anchor="middle" x="517.5" y="196">ctrl + raddr segments, the same as above, with opcode 0x12</text>
<text class="ti" x="14" y="234">0x20 atomic</text>
<rect class="hst" height="32" rx="3" width="385" x="130" y="214"/>
<text class="ti" text-anchor="middle" x="322.5" y="234">value to add (64 bits)</text>
<rect class="hst" height="32" rx="3" width="385" x="520" y="214"/>
<text class="ti" text-anchor="middle" x="712.5" y="234">compare value (64 bits, for compare-swap)</text>
<text class="ti" x="14" y="272">0x30 data</text>
<rect class="acc" height="32" rx="3" width="190" x="130" y="252"/>
<text class="ti" text-anchor="middle" x="225" y="272">byte count = 8</text>
<rect class="acc" height="32" rx="3" width="190" x="325" y="252"/>
<text class="ti" text-anchor="middle" x="420" y="272">lkey</text>
<rect class="acc" height="32" rx="3" width="385" x="520" y="252"/>
<text class="ti" text-anchor="middle" x="712.5" y="272">local address for the old value</text>
<text class="ts" x="14" y="304">Fetch-add: ds is 4. The first word is (index &lt;&lt; 8) | opcode. The second word is (QPN &lt;&lt; 8) | ds.</text>
</svg></div>
<figcaption>Two mlx5 work queue entries. Opcodes: write 0x08, write with immediate 0x09, send 0x0a, read 0x10, compare-swap 0x11, fetch-add 0x12.</figcaption>
</figure>
</div>

This is a real example. The QPN is 0x1a2b, and the WQE index is 5. The program writes 7,168 bytes (one token) and then adds 1 to a counter.

**Two WQEs as the NIC sees them**

```text
WQE 5: RDMA WRITE
  00: 00 00 05 08  00 1a 2b 03  00 00 00 00  00 00 00 00     index 5, opcode 08 | QPN 1a2b, ds 3 | no CQE
  10: 00 00 7f 20  00 00 10 00  00 18 2a 00  00 00 00 00     remote address | rkey
  20: 00 00 1c 00  00 20 1b 00  00 00 7f 10  00 00 40 00     0x1c00 = 7168 bytes | lkey | local address
WQE 6: ATOMIC FETCH-ADD
  00: 00 00 06 12  00 1a 2b 04  00 00 00 08  00 00 00 00     index 6, opcode 12 | ds 4 | 08 = make a CQE
  10: 00 00 7f 20  00 00 90 00  00 18 2a 00  00 00 00 00     counter address | rkey
  20: 00 00 00 00  00 00 00 01  00 00 00 00  00 00 00 00     add 1
  30: 00 00 00 08  00 20 1b 00  00 00 7f 10  00 00 f0 00     8 bytes | lkey | address for the old value
```

### The doorbell: three writes in a fixed order {#bytes-the-doorbell-three-writes-in-a-fixed-order}

1. Write the WQE bytes to the ring.
2. Write the producer index to the **doorbell record** (DBR). This is a 4-byte word in memory. For the send queue, it is word 1 of the record.
3. Write 8 bytes to the **doorbell register** (DB). This is MMIO to a page of the NIC BAR. The page is a **UAR** (user access region).

A barrier is necessary between these steps. If the NIC sees the doorbell before the WQE, it reads old bytes. The comments below are from the source of libmlx5. [RC](#src-RC){: .cite}

**rdma-core: providers/mlx5/mlx5_post_send_body.h, shortened**

```c
/* Make sure that descriptors are written before
 * updating doorbell record and ringing the doorbell */
udma_to_device_barrier();
qp->db[MLX5_SND_DBR] = htobe32(qp->sq.cur_post & 0xffff);

mmio_wc_start();                                    // the DBR goes before the doorbell
if (nreq == 1 && (inl || ctx->prefer_bf) && ...)
    mlx5_bf_copy(bf->reg + bf->offset, ctrl, ...);  // BlueFlame: push the full WQE
else
    mmio_write64_be(bf->reg + bf->offset, *(__be64 *)ctrl);   // push only the first 8 bytes
mmio_flush_writes();
```

Why are there two doorbells? The NIC can drop a write to its doorbell register, for example when too many doorbells come together. Then the NIC uses the doorbell record to recover. [IB](#src-IB){: .cite} The record is the safe copy, and the register is the fast signal. The "reliable doorbell" function of ConnectX-8 makes the record unnecessary.

**BlueFlame** copies the full 64-byte WQE to the NIC with the doorbell. The NIC then does not need a DMA read for the WQE. libmlx5 does this only for one request at a time. For a list of requests, one doorbell and one DMA read of many WQEs use the bus better.

### The completion entry and the owner bit {#bytes-the-completion-entry-and-the-owner-bit}

The NIC writes a 64-byte **CQE** (completion queue entry) for each request that asks for it. The last four bytes are sufficient for a poll.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="CQE last word and owner bit over two laps of the ring" role="img" viewBox="0 0 960 224">
<text class="ti" x="14" y="34">CQE 0x3c</text>
<rect class="dst" height="32" rx="3" width="300" x="130" y="16"/>
<text class="ti" text-anchor="middle" x="280" y="36">wqe_counter (16 bits)</text>
<rect class="bx2" height="32" rx="3" width="190" x="435" y="16"/>
<text class="ti" text-anchor="middle" x="530" y="36">signature</text>
<rect class="acc" height="32" rx="3" width="130" x="630" y="16"/>
<text class="ti" text-anchor="middle" x="695" y="36">opcode (4)</text>
<rect class="hst" height="32" rx="3" width="140" x="765" y="16"/>
<text class="ti" text-anchor="middle" x="835" y="36">owner (1)</text>
<text class="ts" x="130" y="66">which WQE is complete</text>
<text class="ts" x="630" y="66">0x0 = good, 0xd = error, 0xf = invalid</text>
<text class="lane" x="14" y="98">CQ RING OF 8 ENTRIES, CONSUMER INDEX = 10</text>
<rect class="cl" height="32" rx="3" width="90" x="130" y="110"/>
<text class="ti" text-anchor="middle" x="175" y="130">8 : own 1</text>
<rect class="cl" height="32" rx="3" width="90" x="224" y="110"/>
<text class="ti" text-anchor="middle" x="269" y="130">9 : own 1</text>
<rect class="cl" height="32" rx="3" width="90" x="318" y="110"/>
<text class="ti" text-anchor="middle" x="363" y="130">10 : own 1</text>
<rect class="bx2" height="32" rx="3" width="90" x="412" y="110"/>
<text class="ti" text-anchor="middle" x="457" y="130">3 : own 0</text>
<rect class="bx2" height="32" rx="3" width="90" x="506" y="110"/>
<text class="ti" text-anchor="middle" x="551" y="130">4 : own 0</text>
<rect class="bx2" height="32" rx="3" width="90" x="600" y="110"/>
<text class="ti" text-anchor="middle" x="645" y="130">5 : own 0</text>
<rect class="bx2" height="32" rx="3" width="90" x="694" y="110"/>
<text class="ti" text-anchor="middle" x="739" y="130">6 : own 0</text>
<rect class="bx2" height="32" rx="3" width="90" x="788" y="110"/>
<text class="ti" text-anchor="middle" x="833" y="130">7 : own 0</text>
<line class="e a" marker-end="url(#ara)" x1="363" x2="363" y1="172" y2="146"/>
<text class="ts ta" x="318" y="188">poll here: expected owner = (10 / 8) &amp; 1 = 1</text>
<text class="ts" x="14" y="214">The NIC writes owner = lap &amp; 1. The old entries of lap 0 have owner 0, so the reader sees that they are not new.</text>
</svg></div>
<figcaption>The owner bit tells the reader that an entry is new. The reader does not clear the ring, and the NIC does not need a flag write.</figcaption>
</figure>
</div>

### Signaled and unsignaled requests {#bytes-signaled-and-unsignaled-requests}

A CQE costs a DMA write and a poll. Thus most software asks for a CQE only on each Nth request. Because RC completes requests in order, one good CQE shows that all older requests on that QP are complete.

> **Caution.** A send queue slot becomes free only after you poll a CQE for that slot or for a later one. If you post a full ring of unsignaled requests, no CQE comes. The queue stays full and the program stops. Signal at least one request for each half ring.
{: .prompt-warning }

The cost of control is measurable. On a GH200 with ConnectX-7, one CPU thread issued 8-byte writes at these rates. [D1](#src-D1){: .cite}

| Requests for each post call | CQE | Rate | What changed |
| --- | --- | --- | --- |
| 1 | Each request | 4.13 M/s | One doorbell and one CQE for each write |
| 1 | Each 32nd | 4.42 M/s | Fewer CQEs: 7% better |
| 32 | Each 32nd | 18.36 M/s | Fewer doorbells: 4.1 times better |

The doorbell is the expensive part. The WQE is cheap.

## Packets on the wire, and how RC recovers {#wire}

The NIC divides each message into packets of one path MTU. The usual maximum is 4,096 bytes. This section uses **RoCEv2**, which puts RDMA packets in UDP. InfiniBand uses the same transport headers with different link headers.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="RoCEv2 packet layout and the packets of one write of 7168 bytes" role="img" viewBox="0 0 960 250">
<text class="lane" x="14" y="16">FIRST PACKET OF A ROCEV2 WRITE</text>
<rect class="cl" height="36" rx="3" width="90" x="14" y="26"/>
<text class="ti" text-anchor="middle" x="59" y="48">Ethernet 14</text>
<rect class="cl" height="36" rx="3" width="70" x="108" y="26"/>
<text class="ti" text-anchor="middle" x="143" y="48">IP 20</text>
<rect class="cl" height="36" rx="3" width="70" x="182" y="26"/>
<text class="ti" text-anchor="middle" x="217" y="48">UDP 8</text>
<rect class="dst" height="36" rx="3" width="90" x="256" y="26"/>
<text class="ti" text-anchor="middle" x="301" y="48">BTH 12</text>
<rect class="dst" height="36" rx="3" width="90" x="350" y="26"/>
<text class="ti" text-anchor="middle" x="395" y="48">RETH 16</text>
<rect class="acc" height="36" rx="3" width="340" x="444" y="26"/>
<text class="ti" text-anchor="middle" x="614" y="48">payload, up to 4096</text>
<rect class="dst" height="36" rx="3" width="70" x="788" y="26"/>
<text class="ti" text-anchor="middle" x="823" y="48">ICRC 4</text>
<rect class="cl" height="36" rx="3" width="70" x="862" y="26"/>
<text class="ti" text-anchor="middle" x="897" y="48">FCS 4</text>
<text class="ts" x="14" y="82">UDP port 4791. BTH: opcode, destination QPN, PSN, ACK request bit. RETH: remote address, rkey, total length.</text>
<text class="lane" x="14" y="116">ONE TOKEN: 7168 BYTES</text>
<rect class="acc" height="34" rx="3" width="220" x="14" y="126"/>
<text class="ti" text-anchor="middle" x="124" y="147">PSN 100 · FIRST · 4096</text>
<rect class="acc" height="34" rx="3" width="220" x="244" y="126"/>
<text class="ti" text-anchor="middle" x="354" y="147">PSN 101 · LAST · 3072</text>
<text class="ts" x="480" y="148">Only the first packet has a RETH.</text>
<rect class="dst" height="34" rx="3" width="150" x="14" y="176"/>
<text class="ti" text-anchor="middle" x="89" y="197">ACK · PSN 101</text>
<text class="ts" x="180" y="198">The ACK has an AETH (4 bytes). One ACK can confirm many packets.</text>
<text class="ts" x="14" y="236">Other extra headers: immediate 4 bytes, atomic 28 bytes.</text>
</svg></div>
<figcaption>The packets of one write. The receiver NIC finds the memory from the RETH and the PSN, without software.</figcaption>
</figure>
</div>

### Goodput {#wire-goodput}

Each full RoCEv2 packet has 62 bytes of headers and checks. Ethernet adds 20 bytes for the preamble and the gap. The maximum share of the link for the payload is thus:

| Path MTU | Payload share | Maximum on a 400G link |
| --- | --- | --- |
| 1,024 bytes | 1024 / 1106 = 92.6% | 370 Gb/s |
| 4,096 bytes | 4096 / 4178 = 98.0% | 392 Gb/s |

The UCCL authors measured 387.6 Gb/s for a 1 GiB write. [D1](#src-D1){: .cite} That is 98.9% of the limit in the second row. Thus a result of approximately 388 Gb/s on a 400 Gb/s link is correct. A result of 370 Gb/s can mean that the path MTU is 1,024.

### The packet sequence number {#wire-the-packet-sequence-number}

Each packet has a 24-bit **PSN**. The receiver knows the next PSN. In the classic RC design, there are four cases.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Four RC cases: success, packet loss with NAK, lost ACK with timeout, and receiver not ready" role="img" viewBox="0 0 960 372">
<text class="lane" x="20" y="18">A · SUCCESS</text>
<line class="e" marker-end="url(#ar)" x1="40" x2="40" y1="30" y2="270"/>
<line class="e" marker-end="url(#ar)" x1="190" x2="190" y1="30" y2="270"/>
<line class="e a" marker-end="url(#ara)" x1="40" x2="188" y1="50" y2="76"/>
<text class="ts" x="90" y="50">100</text>
<line class="e a" marker-end="url(#ara)" x1="40" x2="188" y1="80" y2="106"/>
<text class="ts" x="90" y="80">101</text>
<line class="e d" marker-end="url(#ard)" x1="190" x2="42" y1="130" y2="156"/>
<text class="ts" x="90" y="162">ACK 101</text>
<text class="ts" x="20" y="296">CQE at the sender</text>
<text class="lane" x="260" y="18">B · PACKET LOST</text>
<line class="e" marker-end="url(#ar)" x1="280" x2="280" y1="30" y2="270"/>
<line class="e" marker-end="url(#ar)" x1="430" x2="430" y1="30" y2="270"/>
<line class="e a" marker-end="url(#ara)" x1="280" x2="428" y1="50" y2="72"/>
<text class="ts" x="330" y="49">100</text>
<line class="e w" x1="280" x2="350" y1="78" y2="90"/>
<text class="ts tw" x="356" y="98">x 101</text>
<line class="e a" marker-end="url(#ara)" x1="280" x2="428" y1="106" y2="128"/>
<text class="ts" x="290" y="124">102</text>
<line class="e w" marker-end="url(#arw)" x1="430" x2="282" y1="140" y2="164"/>
<text class="ts" x="316" y="141">NAK 101</text>
<line class="e a" marker-end="url(#ara)" x1="280" x2="428" y1="178" y2="200"/>
<text class="ts" x="330" y="177">101</text>
<line class="e a" marker-end="url(#ara)" x1="280" x2="428" y1="206" y2="228"/>
<text class="ts" x="340" y="207">102</text>
<text class="ts" x="260" y="296">Go back to PSN 101</text>
<text class="lane" x="500" y="18">C · ACK LOST</text>
<line class="e" marker-end="url(#ar)" x1="520" x2="520" y1="30" y2="270"/>
<line class="e" marker-end="url(#ar)" x1="670" x2="670" y1="30" y2="270"/>
<line class="e a" marker-end="url(#ara)" x1="520" x2="668" y1="50" y2="76"/>
<text class="ts" x="570" y="49">100</text>
<line class="e w" x1="670" x2="600" y1="90" y2="104"/>
<text class="ts tw" x="552" y="112">ACK x</text>
<text class="ts" x="528" y="160">timeout</text>
<text class="ts" x="528" y="176">4.3 s</text>
<line class="e a" marker-end="url(#ara)" x1="520" x2="668" y1="196" y2="220"/>
<text class="ts" x="570" y="196">100</text>
<line class="e d" marker-end="url(#ard)" x1="670" x2="522" y1="234" y2="258"/>
<text class="ts" x="580" y="266">ACK</text>
<text class="ts" x="500" y="296">A duplicate is safe</text>
<text class="lane" x="740" y="18">D · NOT READY</text>
<line class="e" marker-end="url(#ar)" x1="760" x2="760" y1="30" y2="270"/>
<line class="e" marker-end="url(#ar)" x1="910" x2="910" y1="30" y2="270"/>
<line class="e a" marker-end="url(#ara)" x1="760" x2="908" y1="50" y2="76"/>
<text class="ts" x="810" y="49">send</text>
<line class="e w" marker-end="url(#arw)" x1="910" x2="762" y1="90" y2="116"/>
<text class="ts" x="796" y="91">RNR NAK</text>
<text class="ts" x="768" y="152">wait for the</text>
<text class="ts" x="768" y="168">RNR timer</text>
<line class="e a" marker-end="url(#ara)" x1="760" x2="908" y1="196" y2="220"/>
<text class="ts" x="810" y="195">send</text>
<line class="e d" marker-end="url(#ard)" x1="910" x2="762" y1="234" y2="258"/>
<text class="ts" x="820" y="266">ACK</text>
<text class="ts" x="740" y="296">No receive WQE</text>
<line class="rule" x1="20" x2="940" y1="314" y2="314"/>
<text class="ts" x="20" y="336">Time goes down. In case B, packet 102 is correct, but the classic receiver drops it because 101 did not come.</text>
<text class="ts" x="20" y="354">Newer NICs can keep packets that are out of order.</text>
</svg></div>
<figcaption>How RC recovers. The software sees none of cases B, C, and D. It sees only more latency, or after too many retries, an error CQE.</figcaption>
</figure>
</div>

Case C is dangerous for AI jobs. The NCCL default timeout is 4.3 s. One lost packet at the end of a message can stop a collective operation for that time, and all GPUs in the job wait. The exact behavior depends on the NIC, because many NICs also have a faster adaptive retry.

When the retry count is at its limit, the NIC writes a CQE with `IBV_WC_RETRY_EXC_ERR` (status 12). The QP goes to the ERR state. All its other requests complete with `IBV_WC_WR_FLUSH_ERR`. Look for the **first** error, because the flush errors are only a result.

### Reads and atomics use a different resource {#wire-reads-and-atomics-use-a-different-resource}

For a write, the sender can have many messages in flight. For a read or an atomic, the receiver NIC must keep data to answer a possible duplicate. Thus the number of reads and atomics in flight has a limit, usually 16 for each QP. If the round trip is 2 µs, one QP can do a maximum of 16 / 2 µs = 8 M atomics each second.

> **Note.** This limit is important for small-message designs. If each 8-byte signal is a fetch-add, the atomic limit and not the link sets the rate. One signal for many writes is the usual solution.
{: .prompt-info }

## Order, completion, and visibility on GPU memory {#order}

Most RDMA bugs are here. The program works for days and then uses old data one time. To prevent this, keep three questions apart.

| Question | Term | Who answers it |
| --- | --- | --- |
| Which operation does the receiver NIC execute first? | **Order** | The transport (RC, SRD) and the flags |
| When can I use the source buffer again? | **Local completion** | The CQE at the sender |
| When can the other processor read the new data? | **Visibility** | PCIe, the GPU, and the fences in the reader |

### What each event proves {#order-what-each-event-proves}

| Event | It proves | It does not prove |
| --- | --- | --- |
| Sender gets the CQE of an RC write | The peer NIC received the data and sent an ACK. You can use the source buffer again | That a program on the peer GPU can see the data |
| Receiver gets the CQE of a write with immediate | All bytes of this message are in their destination. In host memory, the CPU can read them | For GPU memory, that a running kernel can see them. Old GPUs need a flush |
| Receiver sees a counter change by a fetch-add after the write, on the same QP | The writes before it on the same QP are placed | Anything about writes on a different QP |
| Receiver sees the last byte of the message change | Nothing by the standard. Many NICs write in address order, but this is not a guarantee | That the other bytes are there |

The manual page for `ibv_reg_mr` is clear about the last row. The order of the bytes in one message has no guarantee. Only an event that gives a completion gives a guarantee. `IBV_ACCESS_RELAXED_ORDERING` also removes the order between different writes. [MAN](#src-MAN){: .cite}

### Why a flush is necessary {#order-why-a-flush-is-necessary}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Race between payload in GPU path and completion in host path, and the flush read" role="img" viewBox="0 0 960 330">
<rect class="dst" height="80" rx="6" width="120" x="20" y="60"/>
<text class="tb td" x="30" y="78">NIC</text>
<text class="ti" x="30" y="94">receives data</text>
<rect class="hst" height="70" rx="6" width="180" x="290" y="20"/>
<text class="tb th" x="300" y="38">Host memory</text>
<text class="ti" x="300" y="54">CQE or flag</text>
<rect class="bx2" height="70" rx="6" width="130" x="290" y="140"/>
<text class="tb" x="300" y="158">PCIe path</text>
<text class="ti" x="300" y="174">write in flight</text>
<rect class="acc" height="70" rx="6" width="180" x="520" y="140"/>
<text class="tb ta" x="530" y="158">GPU memory</text>
<text class="ti" x="530" y="174">payload</text>
<rect class="hst" height="70" rx="6" width="160" x="780" y="20"/>
<text class="tb th" x="790" y="38">CPU</text>
<text class="ti" x="790" y="54">polls the CQE</text>
<rect class="acc" height="70" rx="6" width="160" x="780" y="140"/>
<text class="tb ta" x="790" y="158">GPU kernel</text>
<text class="ti" x="790" y="174">reads the payload</text>
<line class="e c" marker-end="url(#arc)" x1="140" x2="288" y1="80" y2="56"/>
<text class="ts" x="186" y="56">2 · CQE</text>
<line class="e a" marker-end="url(#ara)" x1="140" x2="288" y1="124" y2="170"/>
<text class="ts" x="140" y="168">1 · payload</text>
<line class="e a" marker-end="url(#ara)" x1="420" x2="518" y1="175" y2="175"/>
<line class="e c" marker-end="url(#arc)" x1="470" x2="778" y1="55" y2="55"/>
<text class="ts" x="530" y="46">3 · CPU sees the CQE</text>
<line class="e h" marker-end="url(#arh)" x1="860" x2="860" y1="90" y2="138"/>
<text class="ts" x="868" y="118">4 · start</text>
<line class="e w" marker-end="url(#arw)" x1="778" x2="702" y1="190" y2="190"/>
<text class="ts" x="734" y="182">5</text>
<text class="ts tw" x="20" y="232">The race: the CQE path is shorter. Step 5 can read old data, because step 1 did not finish.</text>
<line class="rule" x1="20" x2="940" y1="248" y2="248"/>
<text class="ts" x="20" y="272">The flush: after step 3, the CPU posts a 1-byte RDMA READ of the same GPU memory on a loopback QP.</text>
<text class="ts" x="20" y="290">A PCIe read cannot pass an older write on the same path. Thus when the read completes, the payload is in GPU memory.</text>
<text class="ts" x="20" y="308">Then the CPU starts the kernel. The loopback QP uses the local NIC only. No packet goes to the network.</text>
</svg></div>
<figcaption>The payload and the completion go to two destinations, and PCIe gives no order between them. NCCL solves this with a read.</figcaption>
</figure>
</div>

NCCL does this in `ncclIbIflush`. The rule in the source code is short: "Flush is required on Ampere and earlier". For Hopper and later GPUs, NCCL does not flush, with one exception. [NC](#src-NC){: .cite}

> **Caution.** The exception is a **Data Direct** NIC on a system with C2C, such as ConnectX-8 on GB300. The payload goes by PCIe directly to the GPU. The completion goes by the CPU and C2C. The two paths are again different, so NCCL turns on the flush again. Newer hardware does not always mean simpler rules.
{: .prompt-warning }

### When the reader is a running kernel {#order-when-the-reader-is-a-running-kernel}

The GPUDirect RDMA documentation says that only CUDA APIs on the CPU, such as a kernel launch, put RDMA writes and GPU work in order. A kernel that already runs can see old data or data in an incorrect order. [GDR](#src-GDR){: .cite}

IBGDA needs more than this. Its receiver is a running kernel that polls a counter. GPUNetIO gives the pattern for this case, and it has three parts. [GPN](#src-GPN){: .cite}

1. **Use one path.** Put the counter in the same GPU memory as the payload. Write the payload and then the counter on the same QP, without Relaxed Ordering.
2. **Use an acquire fence.** After the kernel sees the counter, it executes a fence with system scope. Then it reads the payload.
3. **Add a local flush on older GPUs.** Before Hopper, the kernel also posts a **dump** WQE after a receive or a read. The NIC then reads the memory and pushes the older writes. GPUNetIO calls this option MCST.

### Four signal patterns {#order-four-signal-patterns}

| Pattern | Receiver polls | Good | Bad |
| --- | --- | --- | --- |
| Write, then fetch-add on the same QP | A counter in GPU memory | Many senders can use one counter | Limit of atomics in flight, old value comes back |
| Write, then 8-byte inline write | A flag in GPU memory | No atomic limit | One flag for each sender |
| Write with immediate | A CQE | Order is clear, works on SRD | Receiver must post receives, and usually a CPU reads the CQE |
| One message with data and flag | The last word | One WQE | No guarantee by the standard. Use it only on hardware that you tested |

### Order inside the sender {#order-order-inside-the-sender}

The sender has a similar problem. The kernel writes the payload and then posts the WQE. The NIC reads the payload by PCIe. If the payload is still in the GPU store path, the NIC can read old bytes. Thus the kernel must execute a release fence with **system** scope between the payload and the doorbell. A fence with block or device scope is not sufficient, because the NIC is not in that scope.

## A performance model that you can calculate {#perf}

Three formulas explain most RDMA measurements. Let `t0` be the time for a very small message. Let `B` be the maximum bandwidth.

| Formula | Use |
| --- | --- |
| `time(S) = t0 + S / B` | One message of size S |
| `N½ = t0 × B` | The size that gives half of the bandwidth, with one message in flight |
| `in flight = round trip × B` | Bytes that must be in flight to fill the link. This is the bandwidth-delay product (BDP) |

<div class="gn">
<div class="stepper" id="calc">
<div class="srow"><span class="lbl">Message size</span><input aria-label="Message size" id="cS" max="30" min="3" type="range" value="13"/><span class="mono" id="cSv"></span></div>
<div class="srow"><span class="lbl">Time for a small write</span><input aria-label="Small write time" id="cT" max="10" min="1" step="0.1" type="range" value="3.4"/><span class="mono" id="cTv"></span></div>
<div class="srow"><span class="lbl">Link</span><span id="cB"></span></div>
<div class="srow"><span class="lbl">Messages in flight</span><input aria-label="Messages in flight" id="cQ" max="10" min="0" type="range" value="0"/><span class="mono" id="cQv"></span></div>
<div class="out3" id="cOut"></div>
</div>
</div>

### Compare the model with a measurement {#perf-compare-the-model-with-a-measurement}

The UCCL authors measured one write in flight between two GH200 nodes, each with a 400 Gb/s ConnectX-7. [D1](#src-D1){: .cite} [D2](#src-D2){: .cite} For 8 bytes, the CPU path has 0.019 Gb/s. That is 3.4 µs for each write. The maximum is 388 Gb/s. Thus the model gives N½ = 165 KB.

<div class="gn">
<div class="viz" id="bwChart"></div>
</div>

The model is correct at the two ends. In the middle, it is too good: at 256 KiB it gives 239 Gb/s, and the measurement is 159 Gb/s. The model has only one latency and one speed. A real NIC reads the payload in many PCIe requests, and several stages have their own delay. Use the model to find the correct range. The real value can be more than 30% lower.

Look at the order of the lines. The CPU path is faster than the direct GPU path for all sizes between 4 KiB and 4 MiB. With one message in flight, the latency of one post is important, and a CPU posts faster than one GPU thread. One post from the CPU has the lower latency. IBGDA wins when **many** GPU threads post at the same time.

### Where the time goes {#perf-where-the-time-goes}

Half of the round trip of a write with immediate is 2.48 µs for 8 bytes and 2.80 µs for 4 KiB (median). [D1](#src-D1){: .cite} A switch adds approximately 0.13 µs on InfiniBand and 0.4 µs on RoCE. [GIN](#src-GIN){: .cite} Fiber adds 5 µs for each kilometer. Thus in one rack, most of the time is in the two hosts: doorbell, PCIe reads, DMA, and polls.

### The message rate limit {#perf-the-message-rate-limit}

With many small messages, the control path is the limit. The bandwidth is the smaller of two values:

`bandwidth = min(B, message size × message rate)`

For a DeepSeek-V3 token of 7,168 bytes, 400 Gb/s needs 50 × 10<sup>9</sup> / 7168 = **6.98 M messages/s**. One CPU thread that rings one doorbell for each message got 4.1 M/s in the test above. Thus it can fill only 59% of the link. You need batches, more threads, or a better queue.

## Find the problem: from the link to the kernel {#debug}

Go from the bottom to the top. Do not start with NCCL.

**Checks in order**

```bash
ibstat                                   # 1. Port: state Active, rate 400
lspci -vv -s <nic> | grep LnkSta         # 2. Bus: speed and width
nvidia-smi topo -m                       # 3. Path: GPU to NIC is PIX or PXB
show_gids                                # 4. RoCE: the index of the RoCE v2 GID
ib_write_bw -d mlx5_0 --report_gbits <peer>                       # 5. Host memory
ib_write_bw -d mlx5_0 --report_gbits --use_cuda=0 --use_cuda_dmabuf <peer>   # 6. GPU memory
ib_write_lat -d mlx5_0 <peer>            # 7. Latency
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET ./app 2>&1 | grep -i gdr   # 8. Look for GDRDMA
```

Compare steps 5 and 6. If host memory is fast and GPU memory is slow, the cause is the PCIe path. The network is correct.

| Symptom | Probable cause | Check |
| --- | --- | --- |
| Half bandwidth, stable | PCIe width or generation is too low | `LnkSta`, the slot, the BIOS |
| Good with host memory, bad with GPU memory | Incorrect NIC for this GPU, or ACS sends traffic to the CPU | `topo -m`, ACS settings |
| `RETRY_EXC_ERR` (12) | The peer is not reachable: bad GID index, failed link, peer process stopped | GID index, peer log, the counter `local_ack_timeout_err` |
| `RNR_RETRY_EXC_ERR` (13) | The peer did not post a receive WQE | Receive queue depth |
| `REM_ACCESS_ERR` (10) | Bad rkey, address out of range, missing access flag | Exchanged keys, registration cache |
| `LOC_PROT_ERR` (4) | Bad lkey, or the buffer was freed | Life of the buffer |
| `WR_FLUSH_ERR` (5) | Not a cause. An older request failed | Find the first error CQE |
| Program stops, no error | SQ is full and no request is signaled, or a lost signal | Signal interval, ring indexes |
| Bad data, rarely | Missing flush, missing fence, or a signal on a different QP | [Order, completion, and visibility on GPU memory](#order) |
| `ibv_reg_mr` fails on GPU memory | No peermem module or no DMA-BUF support | `lsmod`, driver type |
| Latency peaks of seconds | Packet loss and a timeout | `packet_seq_err`, `out_of_sequence`, link errors |
| Low rate with many peers | Cache misses for QP state | Number of QPs, test with fewer peers |

> **Note.** The numbers in parentheses are the values of `ibv_wc_status`. The NIC counters are in `/sys/class/infiniband/<dev>/ports/1/hw_counters/`.
{: .prompt-info }

## Glossary {#glossary}

Write in the box to filter the terms. The last column gives the section with the full description.

<div class="gn">
<div class="filters"><input type="search" id="gq" placeholder="Filter the terms" aria-label="Filter the terms"> <span id="gn" class="mono"></span></div>
</div>

| Term | Meaning | See |
| --- | --- | --- |
| **ACK** | Acknowledgment. A packet that tells the sender which PSNs arrived. | [Packets on the wire, and how RC recovers](#wire) |
| **ACS** | Access Control Services. PCIe settings that can send peer-to-peer traffic up to the CPU. | [The server node: where the NIC sits](#node) |
| **Adaptive routing** | The switch selects the path by load, not only by hash. |  |
| **AH** | Address handle. The address of a peer, used for each request with UD and SRD. | [Verbs objects, and what each one is in hardware](#objects) |
| **BAR, BAR1** | Base Address Register. A range of bus addresses that a device answers. BAR1 is the window of a GPU into its memory. | [PCIe: the bus below RDMA](#pcie) |
| **BDP** | Bandwidth-delay product. The bytes that must be in flight to fill a link. | [A performance model that you can calculate](#perf) |
| **BlueFlame** | The processor copies the full WQE to the NIC with the doorbell. The NIC does not read the WQE by DMA. | [Queues, doorbells, and completions in bytes](#bytes) |
| **BTH** | Base Transport Header. 12 bytes with the opcode, the destination QPN, and the PSN. | [Packets on the wire, and how RC recovers](#wire) |
| **C2C** | NVLink-C2C. The coherent link between a Grace CPU and a GPU. | [The server node: where the NIC sits](#node) |
| **CNP** | Congestion Notification Packet. The receiver NIC sends it when packets have an ECN mark. |  |
| **Collapsed CQ** | A CQ in which the NIC writes the same entry again and again. The reader looks only at the last index. |  |
| **Compare-swap** | Remote atomic operation. It writes a new value only if the old value is equal to a given value. | [Verbs objects, and what each one is in hardware](#objects) |
| **Control path** | The steps that start and confirm a transfer: WQE, doorbell, CQE. | [Why AI systems use RDMA](#why) |
| **CQ, CQE** | Completion queue, and completion queue entry. The NIC writes them, and the software polls them. | [Queues, doorbells, and completions in bytes](#bytes) |
| **Credit** | Permission to send one more item. It prevents a write over data that is not yet used. |  |
| **Data Direct** | A second PCIe function of the NIC on the PCIe domain of the GPU. The payload does not go through the CPU. | [The server node: where the NIC sits](#node) |
| **Data path** | The steps that move the payload. | [Why AI systems use RDMA](#why) |
| **DBR** | Doorbell record. The producer index in memory. The NIC uses it for recovery. | [Queues, doorbells, and completions in bytes](#bytes) |
| **DC** | Dynamically Connected transport of NVIDIA. One QP connects to different peers when necessary. | [Verbs objects, and what each one is in hardware](#objects) |
| **DCQCN** | A congestion control algorithm for RoCE. It uses ECN marks and CNP packets. |  |
| **DMA** | Direct Memory Access. The device starts the memory transaction. | [PCIe: the bus below RDMA](#pcie) |
| **DMA-BUF** | Linux interface to share a buffer between drivers by a file descriptor. | [Verbs objects, and what each one is in hardware](#objects) |
| **Doorbell (DB)** | A register in the NIC. A write to it tells the NIC that new WQEs are ready. | [Queues, doorbells, and completions in bytes](#bytes) |
| **ECMP** | Equal-cost multi-path. The switch selects one of many equal paths by a hash. |  |
| **ECN** | Explicit Congestion Notification. A switch marks a packet when its queue is long. |  |
| **EFA** | Elastic Fabric Adapter. The NIC for AI and HPC in AWS. |  |
| **EP** | Expert parallelism. Experts are on different GPUs, and tokens move to them. |  |
| **Fence** | An instruction that gives an order to memory operations in one scope. | [Order, completion, and visibility on GPU memory](#order) |
| **Fetch-add** | Remote atomic operation. It adds a value and returns the old value. | [Verbs objects, and what each one is in hardware](#objects) |
| **FIFO (GPU to CPU)** | A queue of small commands from GPU threads to a proxy thread. |  |
| **Flush (GPUDirect)** | A read that pushes older PCIe writes into GPU memory. | [Order, completion, and visibility on GPU memory](#order) |
| **GDAKI** | GPUDirect Async Kernel-Initiated. The direct backend of NCCL GIN. |  |
| **GID** | A 128-bit address of a port. On RoCE, it comes from the IP address. | [Verbs objects, and what each one is in hardware](#objects) |
| **GIN** | GPU-Initiated Networking in NCCL. Kernels call put and signal. |  |
| **GPUDirect RDMA** | A NIC reads and writes GPU memory directly through PCIe. | [Why AI systems use RDMA](#why) |
| **GPUNetIO** | The DOCA library of NVIDIA for network operations from a kernel. |  |
| **IBGDA** | InfiniBand GPUDirect Async. A GPU kernel posts WQEs and rings the doorbell. |  |
| **ICM** | Host memory that the mlx5 NIC uses for its tables. | [Inside the RDMA NIC](#nic) |
| **Immediate data** | A 32-bit value in the packet header. The receiver gets it in the CQE. | [Verbs objects, and what each one is in hardware](#objects) |
| **Incast** | Many senders send to one receiver at the same time. |  |
| **Inline data** | The payload is in the WQE. The NIC does not read it by DMA. | [The life of one RDMA write](#life) |
| **lkey, rkey** | Memory keys. The local NIC checks the lkey, and the remote NIC checks the rkey. | [Verbs objects, and what each one is in hardware](#objects) |
| **Local completion** | The source buffer is free. It does not prove that the peer software can see the data. | [Order, completion, and visibility on GPU memory](#order) |
| **MCST** | The GPUNetIO option that adds a dump WQE to make received data visible on older GPUs. | [Order, completion, and visibility on GPU memory](#order) |
| **MMIO** | Memory-mapped I/O. A processor writes to a device register with a store. | [PCIe: the bus below RDMA](#pcie) |
| **MPT** | Memory protection table. It contains the range and the rights of each key. | [Inside the RDMA NIC](#nic) |
| **MR** | Memory region. A registered range of memory. | [Verbs objects, and what each one is in hardware](#objects) |
| **MRC** | Multipath Reliable Connection. An extension of RC with packet spraying. |  |
| **MTT** | Memory translation table. It maps virtual pages to bus addresses. | [Inside the RDMA NIC](#nic) |
| **MTU** | Maximum payload of one packet. Usually 4,096 bytes for RDMA. | [Packets on the wire, and how RC recovers](#wire) |
| **NAK** | Negative acknowledgment. The receiver tells the sender that a PSN is missing or not permitted. | [Packets on the wire, and how RC recovers](#wire) |
| **Owner bit** | The bit in a CQE that changes on each lap. It shows that the entry is new. | [Queues, doorbells, and completions in bytes](#bytes) |
| **Parity bit** | The bit in a FIFO command with the same function as the owner bit. |  |
| **PD** | Protection domain. QPs and MRs operate together only in the same PD. | [Verbs objects, and what each one is in hardware](#objects) |
| **Peer-to-peer** | PCIe traffic between two devices that does not use host memory. | [The server node: where the NIC sits](#node) |
| **peermem** | nvidia-peermem. The older kernel module for GPU memory registration. | [Verbs objects, and what each one is in hardware](#objects) |
| **PFC** | Priority Flow Control. An Ethernet switch pauses the sender for one traffic class. |  |
| **PIX, PXB, PHB, SYS** | NCCL names for the distance between a GPU and a NIC. | [The server node: where the NIC sits](#node) |
| **Posted write** | A PCIe write. The sender does not wait for a reply. | [PCIe: the bus below RDMA](#pcie) |
| **PSN** | Packet sequence number, 24 bits. | [Packets on the wire, and how RC recovers](#wire) |
| **Proxy** | A CPU thread that posts RDMA requests for a GPU kernel. |  |
| **PXN** | NCCL method: send by NVLink to a GPU that is near the correct NIC. | [The server node: where the NIC sits](#node) |
| **QP, QPN** | Queue pair: a send queue and a receive queue. The QPN is its 24-bit number. | [Verbs objects, and what each one is in hardware](#objects) |
| **QPC** | QP context. The state of one QP in the NIC. | [Inside the RDMA NIC](#nic) |
| **Rail** | All NICs with the same index in each server, on the same leaf switch. | [The server node: where the NIC sits](#node) |
| **RC** | Reliable Connection. The usual QP type, with order and retransmission. | [Verbs objects, and what each one is in hardware](#objects) |
| **Registration** | Pins memory, gives its addresses to the NIC, and makes the keys. | [Verbs objects, and what each one is in hardware](#objects) |
| **Relaxed Ordering** | A PCIe bit that permits a transaction to pass older writes. | [PCIe: the bus below RDMA](#pcie) |
| **RETH** | RDMA Extended Transport Header: remote address, rkey, length. | [Packets on the wire, and how RC recovers](#wire) |
| **RNR** | Receiver Not Ready. The receiver has no receive WQE. | [Packets on the wire, and how RC recovers](#wire) |
| **RoCEv2** | RDMA over Converged Ethernet, in UDP packets with port 4791. | [Packets on the wire, and how RC recovers](#wire) |
| **RTR, RTS** | QP states: ready to receive, ready to send. | [Verbs objects, and what each one is in hardware](#objects) |
| **Signaled request** | A request that makes a CQE. | [Queues, doorbells, and completions in bytes](#bytes) |
| **Signal (NCCL)** | A remote counter that shows that puts are complete at the peer. |  |
| **SQ, RQ** | Send queue and receive queue. | [Queues, doorbells, and completions in bytes](#bytes) |
| **SRD** | Scalable Reliable Datagram. The AWS transport: reliable, no order. |  |
| **SRQ** | Shared receive queue for many QPs. | [Verbs objects, and what each one is in hardware](#objects) |
| **Tail cache** | An old copy of the FIFO tail in GPU memory. It prevents PCIe reads. |  |
| **UAR** | User Access Region. A page of the NIC BAR with doorbell registers. |  |
| **Visibility** | The time when a processor can read the new data. | [Order, completion, and visibility on GPU memory](#order) |
| **WQE** | Work queue entry. The description of one request, in the format of the NIC. | [Queues, doorbells, and completions in bytes](#bytes) |
| **WQEBB** | Basic block of the mlx5 send queue: 64 bytes. | [Queues, doorbells, and completions in bytes](#bytes) |
| **Write combining** | The CPU joins small stores to a device into one larger PCIe write. | [PCIe: the bus below RDMA](#pcie) |
{: #gt}

## Puzzles {#puzzles}

Some puzzles need a calculation. Use paper. Each answer has an explanation, and your browser keeps your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

The UCCL DistML chapters are the starting point of the RDMA text. The facts about structures and algorithms come from the source code, at the commits in the list. Text without a source mark is general knowledge of the InfiniBand, RoCE, and PCIe standards.

- {:#src-D1} **\[D1\]** [UCCL DistML: RDMA](https://uccl-project.github.io/distml/gpu-communication/rdma/). Starting point. Bandwidth, latency, and post-rate measurements (CSV files in the uccl repository).
- {:#src-D2} **\[D2\]** [UCCL DistML: IBGDA](https://uccl-project.github.io/distml/gpu-communication/ibgda/). Starting point. Direct and proxy designs, QP sharing measurements, EFA-GDA.
- {:#src-MAN} **\[MAN\]** [ibv_reg_mr manual page](https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html). Access flags and order rules. See also the manual pages for ibv_post_send and ibv_modify_qp.
- {:#src-RC} **\[RC\]** [rdma-core source, commit 035047a](https://github.com/linux-rdma/rdma-core). providers/mlx5/mlx5dv.h, mlx5_post_send_body.h, cq.c: WQE, CQE, and doorbell.
- {:#src-GDR} **\[GDR\]** [NVIDIA GPUDirect RDMA documentation](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html). BAR1, pinning, lazy unpin, synchronization rules.
- {:#src-GPN} **\[GPN\]** [NVIDIA DOCA GPUNetIO source, commit af636dd](https://github.com/NVIDIA-DOCA/gpunetio). Device verbs: reserve, ready, submit, NIC handlers, MCST.
- {:#src-IB} **\[IB\]** [NVIDIA blog: NVSHMEM and GPUDirect Async, 2022](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/). First public description of IBGDA in NVSHMEM, with measurements.
- {:#src-NC} **\[NC\]** [NCCL source, commit 351f33f](https://github.com/NVIDIA/nccl). Topology and flush rules, GIN proxy and GDAKI backends.
- {:#src-ENV} **\[ENV\]** [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html). GDR level, timeout, retry, buffer size, QPs for each connection.
- {:#src-GIN} **\[GIN\]** [GPU-Initiated Networking for NCCL, 2025](https://arxiv.org/abs/2511.15076). GDAKI and proxy backends, latency measurements on H100.
- {:#src-DS} **\[DS\]** [Insights into DeepSeek-V3, ISCA 2025](https://arxiv.org/abs/2505.09343). Token size, KV cache size, multi-plane network, IBGDA.
- {:#src-SR} **\[SR\]** [SRNIC, NSDI 2023](https://www.usenix.org/system/files/nsdi23-wang-zilong.pdf). On-chip memory, QPC size, cache misses with many QPs.
- {:#src-KA} **\[KA\]** [Design Guidelines for High Performance RDMA Systems, ATC 2016](https://anujkalia.com/doc/atc16/rdma_bench_atc.pdf). PCIe header cost, doorbells, batches, inline data.
- {:#src-PB} **\[PB\]** [Understanding PCIe performance, SIGCOMM 2018](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf). DMA latency and bandwidth measurements.
- {:#src-CX7} **\[CX7\]** [ConnectX-7 specifications](https://docs.nvidia.com/networking/display/connectx7vpi/specifications). Port rate, bus, message rate.
- {:#src-CX8} **\[CX8\]** [ConnectX-8, Hot Chips 2025](https://hc2025.hotchips.org/assets/program/conference/day1/CX8%20HotChips%20Aug25v2.pdf). PCIe Gen6 switch, QP scale, Data Direct.
- {:#src-GB} **\[GB\]** [Grace Blackwell with ConnectX-8: GPUDirect RDMA guide](https://docs.nvidia.com/multi-node-nvlink-systems/grace-blackwell-cx8-gpudirect-rdma-guide/gpudirect_rdma_testing.html). Data Direct functions, ACS, rdma_topo.
- [RDMA Aware Networks Programming User Manual](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf). A full verbs reference with example programs.
- [RDMAmojo](https://www.rdmamojo.com/). Each verb on one page, with the frequent errors.
- [perftest](https://github.com/linux-rdma/perftest). ib_write_bw, ib_write_lat. Read write_lat.c to learn a minimum RDMA loop.
- [Collie, NSDI 2022](https://www.usenix.org/system/files/nsdi22-paper-kong.pdf). How to find performance problems in RDMA hardware.
- [UCCL DistML: congestion](https://uccl-project.github.io/distml/gpu-communication/congestion/). The next step after the fabric section.
- [UCCL: debug NCCL](https://uccl-project.github.io/posts/debug-nccl/). Practical checks for NCCL network problems.

<script src="{{ '/assets/js/nccl-internals-5-rdma-from-first-principles.js' | relative_url }}"></script>
