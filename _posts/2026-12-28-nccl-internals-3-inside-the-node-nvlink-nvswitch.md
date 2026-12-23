---
title: "NCCL Internals: NVLink and NVSwitch"
description: >-
  NVLink multicast, NVLS, symmetric kernels, and copy engines: how NCCL uses the switch inside one node
date: 2026-12-28 08:00:00 -0500
categories: [Blog]
tags: [NCCL, NVLink, GPU, Performance]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=3 %}

Inside a node, or inside a rack such as GB200 NVL72, **NVLink** connects the GPUs through **NVSwitch** chips. All GPUs on the same switches are one **NVLink domain**. In this domain, a GPU can read and write the memory of each other GPU directly.

From the Hopper generation, the switch can do more than move data. It can copy one block to many GPUs, and it can add the blocks of many GPUs. These two functions change the collective algorithms, because one transfer replaces many.

This article shows the parts of NCCL that use these functions: NVLS, the symmetric kernels, and the copy engines. It also shows where they do not help, and it gives the reason. The ring and the tree are in {% include nccl-internals-link.html part=2 text="part 2" %}.

## Multicast: the switch copies and adds {#links}

The links in the node are the fastest links of a GPU cluster. {% include nccl-internals-link.html part=1 anchor="links" text="Part 1" %} compares them with the network.

A normal link moves one block to one GPU. An NVLink switch on Hopper or later can also do this work for a group of GPUs. NCCL calls this **multicast**, or multimem.

<div class="gn">
<figure class="fig nf" id="mcOps">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. GPU 0 stores a block to three GPUs, first with three stores and then with one multicast store. Then it loads and adds blocks, first with three loads and then with one multicast load." role="img" viewBox="0 0 490 262">
</svg></div>
<figcaption><b>The same work, with and without multicast.</b> Look at the link of GPU 0: it carries 3 blocks, or only 1 block.</figcaption>
</figure>
</div>

| Operation | What the switch does | What it saves |
| --- | --- | --- |
| **Multicast store** | Copies one write to each GPU in the group | Bytes that a GPU sends |
| **Multicast load** | Reads the same location on each GPU, and returns the sum | Bytes that a GPU receives |

Multicast works only in one NVLink domain, and each rank must have its own GPU. `NCCL_NVLS_ENABLE=0` disables it. AllReduce, AllGather, and ReduceScatter use it, and their sections show when it helps.

## AllReduce {#allreduce}

Each GPU starts with a full vector. Each GPU ends with the sum of all vectors. {% include nccl-internals-link.html part=2 anchor="allreduce" text="Part 2" %} shows the ring and the tree, which work on all systems. The algorithms here need an NVLink switch or shared access to GPU memory.

How to read the animations: each GPU has one cell for each block of the vector. Each color in a cell is the contribution of one GPU. A cell with all colors is complete. An empty cell shows that the GPU does not need that block now.

The smaller figures show the work of the links: NVLink of one GPU, and one NIC. The text above a bar gives the bytes as a part of the message size. A dashed area shows that the link has completed its work and waits. **Links permit** is the message size divided by the time of the slowest link. **Model** is the bandwidth that NCCL uses for the Simple protocol.

### NVLS {#ar-nvls}

Protocol: Simple. This algorithm needs an NVLink switch that can add and copy (SHARP), and it needs Hopper or a later GPU.

<div class="gn">
<figure class="fig an" data-an="arNvls">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. NVLS AllReduce on 4 GPUs. The switch adds the data in step 1 and copies it in step 2." role="img" viewBox="0 0 860 262">
</svg></div>
<figcaption><b>Two steps for all values of <i>N</i>.</b> The switch does the additions and the copies.</figcaption>
</figure>
</div>

Each GPU is the **head** of one part of the vector. A head reads from a multicast address. The switch gets the data from all GPUs, adds it, and sends one result to the head. Then the head writes to a multicast address, and the switch sends a copy to each GPU.

The general NVLS kernel uses staging buffers. Each GPU first copies its input into a buffer that the switch can use. At the end, it copies the result from a buffer to the output. If you register your buffers with NCCL, it does not make these copies.

<div class="gn">
<figure class="fig lkf" id="lkArNvls">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the ring and of NVLS on one H100 node, and of NVLS on GB200 NVL72." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>The switch decreases the work of NVLink.</b> On one H100 node, each GPU sends 1.125 times the size. A ring sends 1.75 times the size.</figcaption>
</figure>
</div>

**How it uses the links.** The head uses one multicast load, so it receives one sum and not 8 parts. Then it uses one multicast store, so it sends one result and not 8 copies. Both directions of the link get better.

|  | Each GPU sends | Each GPU receives |
| --- | --- | --- |
| **Ring** | 2(*N* − 1)/*N* × *n* | 2(*N* − 1)/*N* × *n* |
| **NVLS** | (1 + 1/*N*) × *n* | (1 + 1/*N*) × *n* |

For NVLS, the GPU sends *n* bytes when the switch reads its input. The 1/*N* is the result that it writes as a head. With 72 GPUs, this part is very small.

The model decreases the speed of the links for NVLS. It uses an efficiency of 0.85 on Hopper and 0.74 on Blackwell.

**How the head knows that the data is ready.** The head must wait until all GPUs wrote their part. Multicast helps here too: one load returns the smallest counter of the group.

<div class="gn">
<figure class="fig nf" id="mcMin">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Four GPUs fill steps of a buffer at different speeds. The switch returns the minimum of the four counters." role="img" viewBox="0 0 490 212">
</svg></div>
<figcaption><b>One load returns the smallest counter.</b> The head can use a step when the slowest GPU is ready.</figcaption>
</figure>
</div>

**The switch must support the addition.** If it cannot add the data type with your operation, NCCL selects a ring or a tree:

| Data type | Sum | Minimum and maximum |
| --- | --- | --- |
| Integers with 32 or 64 bits | Yes | Yes |
| FP16, BF16 | Yes | Yes |
| FP32, FP64 | Yes | No |
| FP8 | Only symmetric kernels on Blackwell or later | Only symmetric kernels on Blackwell or later |
| Integers with 8 bits | No | No |

- **Good:** each GPU sends its vector approximately one time. A ring sends it almost two times. The steps do not increase with *N*.
- **Bad:** the model gives it a fixed start cost of 25 µs.
- **It wins for:** medium and large messages on one node: from 2 MiB on HGX H100, and from 4 MiB on HGX B200. On GB200 NVL72, it wins at all sizes.

### Symmetric kernels {#allreduce-symmetric-kernels}

A symmetric window is memory that all ranks register together with `ncclCommWindowRegister`. Each GPU then knows the address of the buffer on all other GPUs. The kernel can use normal load and store instructions on remote memory, and it needs no staging buffers.

The kernel name tells you how it works. `RSxLD_AGxST` is a ReduceScatter with loads, and then an AllGather with stores. `MC` is multicast by the switch, and `Tma` is a bulk copy with the tensor memory accelerator.

<div class="gn">
<figure class="fig an" data-an="arLL">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Symmetric LL AllReduce. Each GPU multicasts its input, then each GPU adds the copies." role="img" viewBox="0 0 860 262">
</svg></div>
<figcaption><b>Small messages: <code>AGxLLMC_R</code>.</b> Each GPU sends its full input to all GPUs, and all GPUs do the same addition. This wastes bandwidth, but it has only one communication step.</figcaption>
</figure>
</div>

<div class="gn">
<figure class="fig an nar" data-an="arMesh">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Symmetric direct load and store AllReduce on 4 GPUs." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b>Large messages without multicast: <code>RSxLD_AGxST</code>.</b> Each GPU loads its block from all other GPUs, adds it, and stores the result to all other GPUs.</figcaption>
</figure>
</div>

When the switch supports multicast, `RSxLDMC_AGxSTMC` does the same two phases through the switch. Its movement is equal to the NVLS animation. The difference is that the data goes from user buffer to user buffer, with no staging copies.

**How they use the links.** With multicast, NVLink carries the same bytes as for NVLS: 1.125 times the size. The difference is the GPU memory: there are no staging copies, so a few CTAs can fill the links.

**Names and instructions.** `LDMC` is a multicast load, `STMC` is a multicast store, and `LLMC` is a multicast store of LL lines. For barriers, one instruction adds 1 to a counter on each GPU.

With only two GPUs in the domain, NCCL does not use the multicast kernels. Each write then has only one other receiver.

| Kernel | Communication | It wins for (HGX H100 / HGX B200, 1 node) |
| --- | --- | --- |
| `AGxLLMC_R` | All inputs to all GPUs, with LL lines and multicast | 1 KiB to 16 KiB / 1 KiB to 32 KiB |
| `AGxLL_R` | The same, with one store for each GPU | If multicast is not available |
| `RSxLDMC_AGxSTMC` | One multicast load and one multicast store | From 32 KiB / from 64 KiB |
| `RSxTmaLD_AGxTmaST` | Bulk loads and stores to each GPU | Blackwell, without multicast |
| `RSxLD_AGxST` | Loads and stores to each GPU | Without multicast |

> **Caution.** All AllReduce symmetric kernels need one NVLink domain, with fast access between all GPUs. On two or more HGX nodes, AllReduce uses the general kernels, even if your buffers are symmetric.
{: .prompt-warning }

## AllGather {#allgather}

Each GPU starts with one block. Each GPU ends with the blocks of all GPUs. Each GPU must receive *N* − 1 blocks, and no algorithm can avoid this. {% include nccl-internals-link.html part=2 anchor="allgather" text="Part 2" %} shows the ring and PAT.

In these animations, one color is the block of one GPU.

### NVLS {#ag-nvls}

Protocol: Simple. Each GPU writes its block one time, and the switch makes the copies.

<div class="gn">
<figure class="fig an" data-an="agMc">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Multicast AllGather on 4 GPUs. Each GPU writes one time and the switch copies." role="img" viewBox="0 0 860 262">
</svg></div>
<figcaption><b>One write for each GPU.</b> The general NVLS kernel and the symmetric multicast kernels use this movement.</figcaption>
</figure>
</div>

<div class="gn">
<figure class="fig lkf" id="lkAgNvls">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the AllGather ring on one H100 node, and of NVLS on one H100 and one B200 node." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>Multicast does not decrease the work of the busiest direction.</b> The bars show the direction with more bytes.</figcaption>
</figure>
</div>

| One node with *N* GPUs, each with a block of *n* bytes | Each GPU sends | Each GPU receives |
| --- | --- | --- |
| **Ring**, or a store to each GPU | (*N* − 1) × *n* | (*N* − 1) × *n* |
| **NVLS** | *n* | *N* × *n* |

NVLink has separate wires for the two directions, and the direction with more bytes sets the time. NVLS sends much less. But it receives a little more, because the switch also returns the block of the GPU itself.

Thus NVLS does not win the general table for AllGather on these systems. The ring already receives each byte only one time. The model gives NVLS 208 GB/s and Ring / Simple 411 GB/s on HGX H100.

NVLS is still useful, because it needs fewer CTAs. If you set the policy `NCCL_CTA_POLICY_EFFICIENCY` and register the buffers, NCCL can select NVLS for AllGather and ReduceScatter. It does this when NVLS uses no more channels than the winner.

> **Note.** The general NVLS kernel for AllGather and ReduceScatter supports a maximum of 32 GPUs in a node. On NVL72 with 72 ranks, it is not a candidate.
{: .prompt-info }

### Symmetric kernels, one NVLink domain {#allgather-symmetric-kernels-one-nvlink-domain}

The multicast kernels use the same movement as the NVLS animation. Without multicast, each GPU stores its block to each other GPU:

<div class="gn">
<figure class="fig an nar" data-an="agMesh">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Direct store AllGather on 4 GPUs." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b><code>AllGather_ST</code>: all transfers occur at the same time.</b> There is one step for all values of <i>N</i>, but each GPU sends its block <i>N</i> − 1 times.</figcaption>
</figure>
</div>

**Why multicast wins here.** It does not give the links more bandwidth. But one instruction replaces *N* − 1 instructions, so a small number of CTAs can fill the links.

| Kernel | Communication | It wins for (HGX H100 / HGX B200, 1 node) |
| --- | --- | --- |
| `AllGather_LL` | LL lines to each GPU | — / to 2 KiB |
| `AllGather_LLMC` | LL lines with multicast | 1 KiB to 64 KiB / 4 KiB to 16 KiB |
| `AllGather_STMC` | Direct stores with multicast | From 128 KiB / — |
| `AllGather_TmaSTMC` | Bulk copies with multicast | — / from 32 KiB |
| `AllGather_ST`, `AllGather_TmaST` | Stores to each GPU | Without multicast |

### Copy engines for large messages {#allgather-copy-engines-for-large-messages}

On Blackwell, NCCL stops its use of kernels for a large symmetric AllGather. If the block of each GPU is larger than 8 MiB, the copy engines do the call. With 8 GPUs, this is a total of more than 64 MiB.

The copy engines need no CTAs, so your compute kernels can use all of the GPU. Each GPU waits until all GPUs are ready. Then it starts one multicast copy, or one copy for each peer. At the end, the GPUs wait for each other again.

The two methods use NVLink differently. These times come from a small formula in NCCL, for one HGX node with 8 GPUs:

| Block of each GPU | H100, multicast | H100, separate | B200, multicast | B200, separate |
| --- | --- | --- | --- | --- |
| 64 KiB | **22.0 µs** | 34.3 µs | **30.9 µs** | 33.7 µs |
| 1 MiB | **42.1 µs** | 51.9 µs | **41.0 µs** | 43.0 µs |
| 4 MiB | **106 µs** | 108 µs | 73.3 µs | **72.6 µs** |
| 16 MiB | 363 µs | **333 µs** | 202 µs | **191 µs** |

**Multicast starts faster**, because there is only one copy to start. **Separate copies win for large blocks**, because each link receives *N* − 1 blocks and not *N*.

The two methods are equal at 3.3 MiB on B200. The automatic path starts only above 8 MiB, so it usually selects separate copies. `NCCL_CE_COLL_AG_MULTICAST_THRESHOLD` replaces this calculation with a fixed limit.

**On many nodes**, the copy engines move the blocks in the node. At the same time, a CPU thread starts direct network writes on each rail.

This is a fixed limit on the size. NCCL compares no costs here. If multicast is not available but TMA is, the limit is 32 MiB for each GPU. `NCCL_SYM_CE_THRESHOLD` changes the limit. Rubin does not use this rule.

## ReduceScatter {#reducescatter}

Each GPU starts with a full vector. Each GPU ends with its own block of the sum. Each algorithm here is the mirror of an AllGather algorithm. {% include nccl-internals-link.html part=2 anchor="reducescatter" text="Part 2" %} shows the ring and PAT.

### NVLS {#reducescatter-nvls}

Protocol: Simple. Each GPU reads its block one time through the switch.

<div class="gn">
<figure class="fig an" data-an="rsMc">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Multicast load ReduceScatter on 4 GPUs. The switch adds the copies." role="img" viewBox="0 0 860 262">
</svg></div>
<figcaption><b>One read for each GPU.</b> The switch does all additions. The symmetric kernel <code>ReduceScatter_LDMC</code> uses the same movement.</figcaption>
</figure>
</div>

As for AllGather, NVLS does not win the general table here. `NCCL_CTA_POLICY_EFFICIENCY` can select it. On Blackwell with more heads than channels, the model adds 5 µs.

**How it uses the links.** The multicast load decreases the bytes that a GPU receives from *N* − 1 blocks to 1 block. But the switch must read the data of all GPUs. Each GPU thus sends *N* blocks, and this direction sets the time.

The switch must support the data type and the operation, as for AllReduce.

### Symmetric kernels, one NVLink domain {#reducescatter-symmetric-kernels-one-nvlink-domain}

Without multicast, each GPU loads its block from each other GPU:

<div class="gn">
<figure class="fig an nar" data-an="rsMesh">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Direct load ReduceScatter on 4 GPUs." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b><code>ReduceScatter_LD</code>: each GPU pulls its block and adds it.</b> Only the destination does the additions.</figcaption>
</figure>
</div>

| Kernel | Communication | It wins for (HGX H100 / HGX B200, 1 node) |
| --- | --- | --- |
| `ReduceScatter_LL` | LL lines to each GPU | 1 KiB to 64 KiB / 1 KiB to 64 KiB |
| `ReduceScatter_LDMC` | One multicast load. The switch adds. | From 128 KiB / from 128 KiB |
| `ReduceScatter_LD`, `ReduceScatter_TmaLD` | Loads from each GPU | Without multicast, or if the switch cannot add this data type |

There is no LL kernel with multicast here. A small ReduceScatter sends a different block to each GPU, so there is nothing to copy.

## How the symmetric kernels are compared {#symcost}

The symmetric kernels use a different cost model. It must answer two questions at the same time: which kernel, and how many CTAs?

**The base model for one kernel with C CTAs**

```text
bandwidth = softmin(C × bandwidthOfOneCta × multicastFactor, peakLinkBandwidth)
time      = startCost + softplus(busBytes / bandwidth − 1)
cost      = time × (1 + 0.025 × C)
```

**Bus bytes.** This is the number of bytes that the busiest direction of the link must carry. For `RSxLD_AGxST` it is 2<i>n</i>(*N* − 1)/*N*. For the LL kernels, the model uses 9 × *N* × *n*, because the lines are half flags and the loops are not efficient. This is why LL loses quickly when the size increases.

**Number of CTAs.** The model calculates the time for each permitted number of CTAs. It keeps the smallest number that is within 2.5% of the best time.

**CTA price.** When NCCL compares kernels, it adds 2.5% to the cost for each CTA. A kernel that is a little slower but uses fewer CTAs can win. Your compute kernels can then use the other CTAs.

This policy has a large effect. For a 64 MiB AllReduce on one HGX B200 node, the general kernel uses up to 24 channels. The symmetric kernel `RSxLDMC_AGxSTMC` uses 4 CTAs, and the model predicts half of the time.

| 64 MiB on one node | General winner | Time | Symmetric winner | Time |
| --- | --- | --- | --- | --- |
| H100, AllReduce | NVLS / Simple, 16 channels | 272 µs | `RSxLDMC_AGxSTMC`, 2 CTAs | 153 µs |
| H100, AllGather | Ring / Simple, 24 channels | 195 µs | `STMC`, 4 CTAs | 178 µs |
| B200, AllReduce | NVLS / Simple, 24 channels | 188 µs | `RSxLDMC_AGxSTMC`, 4 CTAs | 88.8 µs |
| B200, ReduceScatter | Ring / LL128, 32 channels | 119 µs | `LDMC`, 4 CTAs | 96.2 µs |

> **Caution.** The two models have different constants, so do not use small differences between them. At 1 GiB on HGX B200, the general model gives AllGather 1.35 ms and the symmetric model gives 1.51 ms. NCCL never makes this comparison. With symmetric windows, the symmetric family or the copy engines get the call.
{: .prompt-warning }

For some GPUs, NVIDIA fitted a more exact model to measurements. It adds a cost for each peer and separate terms for compute, transfer, and the peak of the link. AllGather on Blackwell uses it, for example.

## Where the model uses multicast {#map}

This figure shows all selections of NCCL 2.32.7 with default settings, for each system and each size.

<div class="gn">
<figure class="fig" id="mcMap">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. For each of the nine systems, colored bands show the message sizes where the selected kernel uses multicast." role="img" viewBox="0 0 860 322">
</svg></div>
<figcaption><b>Blue: the switch copies. Amber: the switch adds. Orange: the switch does both. Gray: no multicast.</b> The sizes are total sizes. The two symmetric rows for systems with many nodes come from the rules in the source.</figcaption>
</figure>
</div>

Only AllReduce gets multicast with normal buffers, because only there multicast decreases the work of both directions of NVLink. Symmetric kernels also use it for AllGather and ReduceScatter. The other collectives never use it.

## Puzzles {#puzzles}

Some puzzles need a calculation. Use paper. Each answer has an explanation, and your browser keeps your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

All facts about NCCL come from its source code, version 2.32.7 (tag `v2.32.7-1`, commit `351f33fd`). Other versions have different constants and different limits.


**How the tables were made.** The files of NCCL for tuning and topology search were compiled without changes. A small test program described each system: its GPUs, links, NICs, and ranks. Then it called `ncclTopoCompute`, `ncclTuningInit`, and `ncclTuningCompute`. For the P2P tables, it used the channel functions and the round schedule of NCCL. It used Intel CPUs for HGX and Arm CPUs for GB200, with no CollNet, no tuner plugin, and no extra buffer registration. The HGX H100 and HGX B200 systems have 400 Gb/s NICs, and the HGX B300 system has 800 Gb/s NICs.


**How the animations were checked.** Each animation is a schedule on a small model of the buffers. A test made sure that each GPU ends with the correct blocks, and that no contribution is counted two times. The trees come from the tree function of NCCL, and the PAT hops agree with its step generator.

- **\[Selection\]** [enqueue/enqueue.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/enqueue/enqueue.cc), [scheduler/symmetric_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/symmetric_sched.cc), [tuning/tuning.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tuning.cc)
- **\[Cost model\]** [tuning/cost_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/cost_model.cc), [ring.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ring.cc), [tree.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tree.cc), [nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/nvls.cc), [pat.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/pat.cc), [collnet.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/collnet.cc)
- **\[Symmetric model\]** [tuning/sym_model](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/tuning/sym_model), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc)
- **\[Kernels\]** [device](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/device): one file for each collective, sendrecv.h, all_gather_v.h, and the symmetric directory
- **\[Measurements\]** [Crusoe Cloud: Validating InfiniBand performance](https://docs.crusoe.ai/networking/infiniband/validating-infiniband-performance), [Microsoft Azure HPC blog, June 2025](https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/-/4427238)
- **\[Multicast\]** [transport/nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/nvls.cc), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc), [tuning/ce_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ce_model.cc), [device/reduce_kernel.h](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/device/reduce_kernel.h)
- **\[Transports\]** [transport.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport.cc), [plugin/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/net.cc), [transport/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net.cc), [transport/net_socket.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_socket.cc), [plugin/gin.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/gin.cc), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc)
- **\[P2P and copy engines\]** [init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/init.cc) (round schedule), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc) (channels), [scheduler/allgatherv_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/allgatherv_sched.cc), [ce_coll.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/ce_coll.cc)
- **\[Topology\]** [graph/search.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/search.cc), [graph/connect.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/connect.cc), [graph/trees.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/trees.cc)

<script src="{{ '/assets/js/nccl-internals-3-inside-the-node-nvlink-nvswitch.js' | relative_url }}"></script>
