---
title: "NCCL Internals: Collectives"
description: >-
  Overview of NCCL collectives, protocols, and cost model
date: 2026-12-21 08:00:00 -0500
categories: [Blog]
tags: [NCCL, GPU, Distributed, Performance]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=1 %}

I have been working on [PyCCL](https://github.com/meta-pytorch/torchpyimpl/blob/main/docs/backends/pyccl.md) for a few weeks. It is a collective library in [torchpyimpl](https://github.com/meta-pytorch/torchpyimpl). PyCCL is a pure-python comms and collective library that uses raw premitives from PyTorch Symmetric Memory and RDMA api that we recently shipped. 

Building a comms library forces you to answer several questions that NCCL had to solve: 
- Which algorithm to run
- Which protocol to put on the wire
- How many GPU blocks to give the job, etc

So, I started reading the NCCL source code to understand its algorithms, and how its cost and performance model picks a kernel for a given message size. This series came out of that exploration. 

This first post covers the basics that the rest of the series builds on: what the eight collectives do, how you can build one collective from others, which links carry the data, the three wire protocols, and the one-line formula that NCCL uses to estimate the time of each option.

## What are collectives?

Though it is a generic concept, if we talk purely in a GPU context, a **collective** is an operation where every GPU in a group takes part. Each GPU contributes some data, and the operation moves, copies, or adds that data across the GPUs. Collectives are a common operation in distributed training and inference e.g. to sum gradients, to share weights, and to exchange tokens between experts.

On NVIDIA GPUs, the NVIDIA Collective Communications Library (NCCL) provides the capabilities / kernels to run them. However, NCCL does a lot of work under the hood to figure out which kernel or algorithm to use for different group and message sizes, topology, etc. For example, you call `ncclAllReduce` with a pointer, a count, and a communicator, and that's it. NCCL picks the algorithm, the wire protocol, and the number of GPU blocks that move the data. The choicea NCCL makes has several performance implications -- a ring that is great for 1 GB is very slow for 1 KB, and a tree that is great for 1 KB wastes bandwidth at 1 GB. 


Over the series, we will look at each algorithm first, and then at the model that picks between them.

### The eight collectives

Select a collective below to see what it does with the data of 4 GPUs. Each cell is *n* bytes, and the number in it is just an example value.

<div class="gn">
<figure class="fig" id="collFig">
<div aria-label="Collective" id="collB" role="group"></div>
<div class="ahead"><p aria-live="polite" class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<svg aria-label="Animation. Blocks move from the input buffers of 4 GPUs to their output buffers, for the selected collective." role="img" viewBox="0 0 860 320">
</svg>
<div id="collK"></div>
<figcaption>This figure shows only the result. Later parts of the series show the path that the data takes.</figcaption>
</figure>
</div>

| Collective | Input on each GPU | Output on each GPU | Where AI systems use it |
| --- | --- | --- | --- |
| **AllReduce** | *n* bytes | *n* bytes: the sum over all GPUs | Gradients in data-parallel training, tensor-parallel layers |
| **AllGather** | *n* bytes | *N* × *n* bytes: the blocks of all GPUs | Sharded weights (FSDP, ZeRO) before the forward pass |
| **ReduceScatter** | *N* × *n* bytes | *n* bytes: its own block of the sum | Sharded gradients (FSDP, ZeRO) in the backward pass |
| **Broadcast** | *n* bytes on the root | *n* bytes: a copy of the root data | Initial weights, and new weights for inference or RL workers |
| **Reduce** | *n* bytes | *n* bytes on the root: the sum over all GPUs | Metrics, and sums that only one rank needs |
| **AlltoAll** | *N* × *n* bytes | *N* × *n* bytes: one block from each GPU | Mixture-of-experts layers, sequence parallelism |
| **Gather** | *n* bytes | *N* × *n* bytes on the root | Evaluation results, checkpoints on one rank |
| **Scatter** | *N* × *n* bytes on the root | *n* bytes: its own block | Input data that one rank read |

*N* is the number of GPUs, which NCCL calls **ranks**. The **root** is the one rank that has the input or gets the output. Some collectives can be built from others, and we will see how in [the math of the collectives](#math).

> In this series, the message size of AllGather and ReduceScatter is always the total size, *N* × *n*. The general cost model of NCCL uses the same convention, so a 1 MiB block on 8 GPUs counts as an 8 MiB message.
{: .prompt-info }

### The math of the collectives {#math}

Let's write the collectives down as math. Let <i>x</i><sub>r</sub> be the input of GPU *r*, and <i>y</i><sub>r</sub> its output. <i>x</i><sub>r</sub>\[*b*\] is block *b* of that input, and Σ<sub>s</sub> is the sum over all GPUs. Each collective then becomes one short formula:

| Collective | Output on GPU *r* | In words | Mirror |
| --- | --- | --- | --- |
| **AllReduce** | <i>y</i><sub>r</sub> = Σ<sub>s</sub> <i>x</i><sub>s</sub> | Add, then copy to all | AllReduce |
| **AllGather** | <i>y</i><sub>r</sub>\[*b*\] = <i>x</i><sub>b</sub> | Copy all blocks to all | ReduceScatter |
| **ReduceScatter** | <i>y</i><sub>r</sub> = Σ<sub>s</sub> <i>x</i><sub>s</sub>\[*r*\] | Add, then keep one block | AllGather |
| **Broadcast** | <i>y</i><sub>r</sub> = <i>x</i><sub>0</sub> | Copy one input to all | Reduce |
| **Reduce** | <i>y</i><sub>0</sub> = Σ<sub>s</sub> <i>x</i><sub>s</sub> | Add all inputs into one | Broadcast |
| **AlltoAll** | <i>y</i><sub>r</sub>\[*b*\] = <i>x</i><sub>b</sub>\[*r*\] | Exchange rows and columns | AlltoAll |
| **Gather** | <i>y</i><sub>0</sub>\[*b*\] = <i>x</i><sub>b</sub> | Move all blocks to one | Scatter |
| **Scatter** | <i>y</i><sub>r</sub> = <i>x</i><sub>0</sub>\[*r*\] | Move one block to each | Gather |

To get the **mirror** of a collective, reverse all the arrows: a copy becomes an addition, and an addition becomes a copy. This is why most AllGather algorithms in NCCL have a ReduceScatter twin that runs the same steps in the opposite order. Training uses the mirror too: the backward pass of an AllGather is a ReduceScatter.

### Build one collective from two others {#why-build-one-collective-from-two-others}

Select an equation below. The two steps run one after the other, and the last row is the result of the collective on the left side. RS is ReduceScatter and AG is AllGather. In a step called **add**, each GPU adds up its own cells, and no data moves between GPUs.

<div class="gn">
<figure class="fig" id="mathFig">
<div aria-label="Equation" id="mathB" role="group"></div>
<div class="ahead"><p aria-live="polite" class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<svg aria-label="Animation. Two collectives run one after the other on 4 GPUs. The result is equal to the selected collective." role="img" viewBox="0 0 860 376">
</svg>
<figcaption>The cells have the same meaning as in the first figure. All values are examples.</figcaption>
</figure>
</div>

All of these equations give the correct result. Their costs are a different story. The next table counts the bytes that the busiest GPU has to send or receive, in units of *S*, the size of the full vector, for *N* = 8. Here the GPUs do all the adds and copies themselves.

| Equation | Two steps | Best possible | Where NCCL uses it |
| --- | --- | --- | --- |
| AllReduce = ReduceScatter + AllGather | 0.875 + 0.875 = **1.75** | 1.75 | Ring, NVLS, and `RSxLD_AGxST` |
| AllReduce = Reduce + Broadcast | 1 + 1 = **2** | 1.75 | Tree: few steps, for many nodes |
| AllReduce = AllGather + add | **7** | 1.75 | `AGxLL_R`: one step, for very small messages |
| ReduceScatter = AlltoAll + add | **0.875** | 0.875 | `ReduceScatter_LL` and `ReduceScatter_LD` |
| ReduceScatter = Reduce + Scatter | 1 + 0.875 = **1.875** | 0.875 | Not used |
| AllGather = Gather + Broadcast | 0.875 + 1 = **1.875** | 0.875 | Not used |
| Broadcast = Scatter + AllGather | 0.875 + 0.875 = **1.75** | 1 | Not used. NCCL has only a ring. |
| Reduce = ReduceScatter + Gather | 0.875 + 0.875 = **1.75** | 1 | Not used. NCCL has only a ring. |

The numbers come from three facts:

- A ReduceScatter, AllGather, AlltoAll, Gather, or Scatter moves (*N* − 1)/*N* of the vector.
- A Broadcast or Reduce moves the full vector.
- AllGather + add moves *N* − 1 full vectors, because each GPU needs every input.

The table shows the two goals of any algorithm. For large messages, bytes matter most, and ReduceScatter + AllGather is the best you can do. For small messages, steps matter most, and NCCL happily pays 4x more bytes to remove one step. When the NVLink switch does the adds and copies, as in NVLS, the 1.75 drops to 1 + 1/*N*, which is 1.125.

### Split a collective into parts {#why-split-a-collective-into-parts}

Three more rules let NCCL divide the work. We will run into all of them in the algorithms of the next parts:

- **Split the vector.** A collective on a vector is the same as that collective on each slice. So each channel can work on its own slice, and all channels run at the same time.
- **Split the GPUs.** The sum over all GPUs equals the sum of the per-node sums. So NCCL can add over NVLink first and send only one sum per node over the network. NVLSTree, CollNet, and the rail all-to-all use this rule.
- **Split the roots.** An AllGather is *N* Broadcasts, one from each GPU. A ReduceScatter is *N* Reduces, and an AlltoAll is *N* Scatters. This is why a ring keeps all its links busy: it runs *N* chains at the same time.

> Floating-point addition depends on the order of the adds, so two algorithms can give sums that differ in the last few bits.
{: .prompt-warning }

### Two different engines {#why-two-different-engines}

NCCL uses two different engines for the eight collectives. If you are debugging a performance problem, this is probably the most important table in this post:

| Collective | General algorithms | Symmetric kernels | Copy engines | Who decides |
| --- | --- | --- | --- | --- |
| **AllReduce** | Ring, Tree, NVLS, NVLSTree, CollNet | Yes, in one NVLink domain | No | Cost model |
| **AllGather** | Ring, NVLS, PAT, CollNet Direct | Yes | Yes | Cost model, and a size limit for copy engines |
| **ReduceScatter** | Ring, NVLS, PAT, CollNet Direct | Yes | No | Cost model |
| **Broadcast** | Ring | No | No | Cost model, only for the protocol |
| **Reduce** | Ring | No | No | Cost model, only for the protocol |
| **AlltoAll** | Sends and receives | Only if you request it | If you request it | Fixed rules |
| **Gather**, **Scatter** | Sends and receives | No | If you request it | Fixed rules |

### Small, medium, and large {#why-small-medium-and-large}

NCCL has no fixed thresholds for these words. The limits come out of the cost model, and they move with the GPU, the network, and the number of ranks. The idea is always the same though:

| Message | What sets the time | What the algorithm must do |
| --- | --- | --- |
| **Small** | The number of steps, and the wait in each step | Use few steps. Use a protocol that sends data and flags together. |
| **Medium** | Steps and bandwidth together | Keep the steps short, but waste less of the link. |
| **Large** | The bytes that each link must carry | Use all links in both directions. Send each byte as few times as possible. |

## The links that the algorithms use {#links}

Two types of links move the bytes of a collective, and their speeds are very different. A good algorithm gives each link only as much work as it can handle.

| Link | What it connects | Speed for one GPU in the model |
| --- | --- | --- |
| **NVLink** | The GPUs of one NVLink domain: a node, or a full NVL72 rack | 371 GB/s on H100, 722 GB/s on B200 |
| **Network** | GPUs in different nodes. Each HGX GPU usually has its own NIC. | 48 GB/s at 400 Gbit/s, 96 GB/s at 800 Gbit/s |

So NVLink is roughly 8 to 15 times faster than the NIC. Most of the algorithms in this series are, one way or another, an answer to this gap. They use four tricks:

- **Send less on the network.** Add the data in the node first, and send one sum for each node.
- **Use fewer network steps.** A network step costs more than a step inside the node.
- **Use all NICs.** Split the message into channels so that each NIC gets an equal share.
- **Let the NVLink switch copy and add.** One transfer then replaces many.

As we go through the algorithms in the next parts, we will note which of these tricks each one uses, and which link sets its time.

### Transports: how the bytes move {#links-transports-how-the-bytes-move}

The algorithm decides which GPUs talk to each other. A **transport** actually moves the bytes. For each pair of GPUs, NCCL uses the first transport that works:

| Transport | When | Path |
| --- | --- | --- |
| **P2P** | The GPUs can access the memory of each other | NVLink or PCIe, directly from GPU to GPU |
| **SHM** | Same host, but no direct access | Through a buffer in host memory |
| **NET** | Different hosts | A network plugin: RDMA on InfiniBand or RoCE, or TCP |

<div class="gn">
<figure class="fig" id="netPath">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Four chunks move on four paths: NVLink, RDMA with GPUDirect, RDMA without GPUDirect, and TCP." role="img" viewBox="0 0 860 408">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" style="width:20px" viewBox="0 0 20 28">
<rect class="pd" height="18" rx="4" style="stroke:var(--ink);stroke-width:1.2" width="18" x="1" y="5"/>
</svg><span><b>Orange packet:</b> a GPU or a NIC moves the data.</span></div>
<div>
<svg aria-hidden="true" style="width:20px" viewBox="0 0 20 28">
<rect class="pf" height="18" rx="4" style="stroke:var(--ink);stroke-width:1.2" width="18" x="1" y="5"/>
</svg><span><b>Blue packet:</b> the CPU copies the data.</span></div></div>
<figcaption><b>Each box is a location where the data stops.</b> The time scale is not real.</figcaption>
</figure>
</div>

- **RDMA with GPUDirect** is the fast path. A CPU thread in NCCL, the **proxy**, kicks off each transfer, and the NIC reads and writes GPU memory directly. This needs a NIC close to the GPU.
- **GPU-initiated networking (GIN)** is for symmetric kernels. Here the kernel starts the transfer itself. If the NIC can't do that, a CPU thread starts it.
- **TCP** always does the setup: the ranks find each other over TCP sockets. It moves data only when there is no RDMA, or when you set `NCCL_NET=Socket`.

With TCP, the general algorithms stay the same and only their network part changes: the data goes through host memory, and the CPU copies it. NVLink still does the work inside the node.

## The three protocols {#proto}

An algorithm says which GPU sends to which. A **protocol** says how the receiver knows that the data has arrived. The general kernels have three protocols, and picking between them matters as much as picking the algorithm. I wrote about these in more detail in [NCCL Wire Protocols](/posts/nccl-wire-protocols/), so here is the short version.

<div class="gn">
<figure class="fig" id="protoFig">
<div class="ahead"><p class="acap"><b>The sender is on the left, and the receiver is on the right.</b> The receiver can use a payload only after its barrier arrives.</p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. LL sends each small item with a flag. LL128 sends larger items with a small flag. Simple sends plain data and then one counter update." role="img" viewBox="0 0 860 306">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" style="width:26px" viewBox="0 0 26 28">
<rect class="pd" height="22" rx="2" width="11" x="0" y="3"/>
<rect class="pd" height="22" rx="2" width="11" x="13" y="3"/>
</svg><span><b>Payload:</b> your data.</span></div>
<div>
<svg aria-hidden="true" style="width:52px" viewBox="0 0 52 28">
<rect class="pf" height="22" rx="2" width="11" x="0" y="3"/>
<rect class="pf" height="22" rx="2" width="4" x="16" y="3"/>
<circle class="pf" cx="39" cy="14" r="12.5"/>
<text class="cn" style="fill:var(--paper)" text-anchor="middle" x="39" y="17.5">+1</text>
</svg><span><b>Barrier:</b> a flag in LL and LL128, or a counter in Simple. The receiver waits for it.</span></div>
<div>
<svg aria-hidden="true" style="width:26px" viewBox="0 0 26 28">
<rect class="pb" height="22" rx="2" width="11" x="1" y="3"/>
<rect class="pb" height="22" rx="2" width="11" x="14" y="3"/>
</svg><span><b>Payload that must wait:</b> it arrived, but its barrier did not.</span></div></div>
<figcaption><b>LL has the shortest wait, and Simple has the least overhead.</b> The time scale is not real.</figcaption>
</figure>
</div>

| Protocol | What is on the wire | Data share | Good for | Cost |
| --- | --- | --- | --- | --- |
| **LL** (low latency) | 16-byte lines: 8 bytes of data and two 4-byte flags | 50% | Small messages | Half of the bandwidth is lost. |
| **LL128** | 128-byte lines: 120 bytes of data and one 8-byte flag | 93.75% | Medium messages | The 128-byte line must arrive in one piece. Not all paths can guarantee this. |
| **Simple** | Plain data in large chunks, then one counter update | Almost 100% | Large messages | The receiver waits for a full slice and for a memory fence. |

**LL.** The sender writes data and flags in one atomic store, and the receiver polls the flags. When the flags have the right value, the data is also right, so no fence is needed.

**LL128.** One warp writes the full 128-byte line, and the receiver polls only the flag. NCCL turns on LL128 by default only on paths that keep the line in one piece, such as NVLink.

**Simple.** The sender writes a lot of bytes, does a memory fence, and then bumps a counter. The receiver polls the counter and copies the data. The fence and the larger step make the wait longer, and in return almost every byte on the link is data.

In the cost model, a protocol changes two numbers: the latency of each step and the usable bandwidth of the link. Here are the NVLink values for one Ring step:

| Value for Ring on NVLink | LL | LL128 | Simple |
| --- | --- | --- | --- |
| Start cost (`baseLatencies`) | 6.6 µs | 14.0 µs | 8.4 µs |
| Cost of each step (`hwLatencies`) | 0.6 µs | 1.9 µs | 3.4 µs |
| Share of the link bandwidth | 50%, with a fixed limit | 92%, with a limit for each channel | 100% |

## The formula behind each decision {#cost}

For a general kernel, the whole model fits in one line:

**The time of one candidate, in µs**

```text
time = latency × latencyCount + bytes / (1000 × bandwidth)

latency        µs, from fixed constants and the number of steps
bandwidth      GB/s, from the topology search and the algorithm
latencyCount   1 for a single call, more for a large group of calls
```

The factor of 1000 is just unit conversion, because 1 GB/s is 1000 bytes per µs. NCCL computes latency and bandwidth once, when you create the communicator. On each call, it only plugs in the bytes and applies a few corrections.

### Latency: count the steps {#cost-latency-count-the-steps}

Each step waits for the one before it, so the latency is the start cost plus the sum of all the steps. A step inside a node costs less than a step on the network.

| Algorithm | Latency in the model | Steps grow with |
| --- | --- | --- |
| **Ring**, AllReduce | start + (2(*N* − 1) − 2(*M* − 1)) × local + 2(*M* − 1) × network | *N* |
| **Ring**, AllGather or ReduceScatter | start + ((*N* − 1) − (*M* − 1)) × local + (*M* − 1) × network | *N* |
| **Ring**, Broadcast or Reduce | start + *N* × one step. In some systems: start + 1 step | *N*, or nothing |
| **Tree** | start + 2 × ((*N* / *M* − 1) × local + log₂(*M*) × network) | log₂(*M*), plus the GPUs in one node |
| **NVLS**, one node | 25 µs | Nothing |
| **NVLSTree** | 25 + 2 × log₂(*M*) × 20.9 µs | log₂(*M*) |
| **PAT** | 8 + log₂(*M*) × 4 + 2.8 × *N* µs | log₂(*M*), plus a small part for each rank |

*N* is the number of ranks and *M* is the number of nodes.

### Bandwidth: count the bytes on the link {#cost-bandwidth-count-the-bytes-on-the-link}

The topology search finds the number of parallel paths and the speed of each one. Their product is the **bus bandwidth**, and each algorithm gets to use only part of it.

| Algorithm | Bandwidth in the model | Why |
| --- | --- | --- |
| **Ring**, AllReduce | bus × *N* / (2(*N* − 1)) | Each byte passes each link almost two times. |
| **Ring**, AllGather or ReduceScatter | bus × *N* / (*N* − 1) | Each byte passes each link almost one time. |
| **Ring**, Broadcast or Reduce | bus | Each link carries each byte one time. |
| **Tree** | bus × 0.5 × correction | The data goes up and then down. |
| **NVLS**, AllReduce | 2 × bus × efficiency × *N* / (2(*N* − 1)) | The switch adds and copies, so each GPU sends the data only one time. |
| **PAT** | bus × 0.75 | An estimate. The links are not equally busy. |

### An example that you can do on paper {#cost-an-example-that-you-can-do-on-paper}

Let's do one by hand. Take one HGX H100 node with 8 GPUs and run an AllReduce. The topology search finds 12 ring paths at 30 GB/s each, so the bus bandwidth is 360 GB/s. There are 2 × 7 = 14 steps.

| Candidate | Latency | Bandwidth | Time for 8 KiB | Time for 8 MiB |
| --- | --- | --- | --- | --- |
| Ring / LL | 6.6 + 14 × 0.6 = 15.0 µs | min(141, 360 × 0.5) × 8/14 = 80.6 GB/s | **15.1 µs** | 119 µs |
| Ring / LL128 | 14 + 14 × 1.9 = 40.6 µs | 360 × 0.92 × 8/14 = 189 GB/s | 40.6 µs | 84.9 µs |
| Ring / Simple | 8.4 + 14 × 3.4 = 56.0 µs | 360 × 8/14 = 206 GB/s | 56.0 µs | 96.8 µs |
| NVLS / Simple | 25.0 µs | 8 × 40 × 0.85 × 7/8 × 2 × 8/14 = 272 GB/s | 25.0 µs | **55.8 µs** |

Two candidates win in this table: Ring / LL for small messages and NVLS for large ones. They break even when the extra latency of NVLS equals the time that its bandwidth saves:

**The size where Ring / LL and NVLS are equal**

```text
15.0 + S / 80,570 = 25.0 + S / 272,000
S = 10 / (1/80,570 − 1/272,000) = 1.14 × 10⁶ bytes ≈ 1.1 MiB
```

And the real code agrees: it picks Ring / LL at 1 MiB and NVLS at 2 MiB.

## Glossary {#glossary}

| Term | Meaning |
| --- | --- |
| **Algorithm** | The plan of sends, receives, and additions: Ring, Tree, NVLS, NVLSTree, CollNet, or PAT. |
| **Block** | The part of the vector that belongs to one rank. |
| **Bootstrap** | The TCP connections that the ranks use to find each other when you make a communicator. |
| **Bus bandwidth** | The speed of all parallel paths together, before the algorithm uses a part of it. |
| **AllGatherV** | One kernel that does broadcasts with different roots on one ring. NCCL uses it only internally. |
| **Chain** | A ring that does not use the link into its first GPU. |
| **Channel** | One independent copy of the algorithm, with its own connections. One CTA runs it. |
| **Chunk** | A part of a block that moves through the pipeline as one unit. |
| **CollNet** | NCCL algorithms that use a network switch to add data. |
| **Copy engine (CE)** | DMA hardware in the GPU that copies memory without a kernel. |
| **CTA** | Cooperative thread array. A group of GPU threads that runs on one streaming multiprocessor. |
| **GIN** | GPU-initiated networking. The kernel gives commands to the NIC without a CPU proxy. |
| **Head** | The GPU that reads and writes one part of the vector through the switch. |
| **LDMC, STMC** | Load and store with multicast. The switch adds the loads or copies the stores. |
| **LL** | Low-latency protocol. 8 bytes of data and 8 bytes of flags in each line. |
| **LL128** | Protocol with 120 bytes of data and one 8-byte flag in each 128-byte line. |
| **LSA team** | The ranks that can load and store the memory of each other, usually one NVLink domain. |
| **Multicast** | One write that the switch copies to many GPUs. |
| **Node** | For NCCL, a group of ranks with fast local links. An NVL72 rack can be one node. |
| **GPUDirect RDMA** | The NIC reads and writes GPU memory directly, with no copy in host memory. |
| **Hierarchical kernel** | A kernel that uses one method in the NVLink domain and a different method between the nodes. |
| **Incast** | Many senders that write to one receiver at the same time. |
| **Multicast group** | Buffers on many GPUs that have one address. The switch copies a write to all of them, or adds a read from all of them. |
| **NVLS** | NVLink SHARP. The NVLink switch adds and copies data. |
| **PAT** | Parallel aggregated trees. One binary tree for each block, with hops of powers of 2. |
| **Protocol** | The method that tells the receiver that data arrived: LL, LL128, or Simple. |
| **P2P engine** | The part of NCCL that does sends and receives. AlltoAll, Gather, and Scatter use it. |
| **PXN** | A GPU uses the NIC of a different GPU on the same node, through NVLink. |
| **Rail** | The NICs and GPUs with the same local number on all nodes, usually on the same switch. |
| **Rank** | One GPU in the communicator. |
| **Root** | The one rank that has the input or gets the output of a collective. |
| **Round** | One step in the P2P plan. Each GPU has one sender and one receiver in it. |
| **SHARP** | Technology that lets a switch add data. It exists for NVLink and for InfiniBand. |
| **Simple** | Protocol that sends plain data and then updates a counter. |
| **Slice** | The part of a chunk that the Simple protocol sends before it updates the counter. |
| **Symmetric window** | Memory that all ranks register together, so that kernels can use remote addresses. |
| **TMA** | Tensor memory accelerator. Hardware that does bulk copies into the shared memory of a CTA. |
| **Tuner plugin** | A library that can change the cost table and the channel limit for each call. |
| **Transport** | The part of NCCL that moves bytes between two GPUs: P2P, SHM, or NET. |
| **Warp** | 32 GPU threads that run together. |

## Puzzles {#puzzles}

Some of these puzzles need a bit of math, so grab a pen and paper. Each answer comes with an explanation, and your browser keeps track of your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

All facts about NCCL in this series come from its source code, version 2.32.7 (tag `v2.32.7-1`, commit `351f33fd`). Other versions have different constants and limits.


**How the tables were made.** I compiled the tuning and topology search files of NCCL without changes. A small test program described each system: its GPUs, links, NICs, and ranks. Then it called `ncclTopoCompute`, `ncclTuningInit`, and `ncclTuningCompute`. For the P2P tables, it used the channel functions and the round schedule of NCCL. It used Intel CPUs for HGX and Arm CPUs for GB200, with no CollNet, no tuner plugin, and no extra buffer registration. The HGX H100 and HGX B200 systems have 400 Gb/s NICs, and the HGX B300 system has 800 Gb/s NICs.


**How the animations were checked.** Each animation is a schedule on a small model of the buffers. A test checks that each GPU ends up with the correct blocks, and that no contribution is counted twice. The trees come from the tree function of NCCL, and the PAT hops match its step generator.

- **\[Selection\]** [enqueue/enqueue.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/enqueue/enqueue.cc), [scheduler/symmetric_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/symmetric_sched.cc), [tuning/tuning.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tuning.cc)
- **\[Cost model\]** [tuning/cost_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/cost_model.cc), [ring.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ring.cc), [tree.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tree.cc), [nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/nvls.cc), [pat.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/pat.cc), [collnet.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/collnet.cc)
- **\[Symmetric model\]** [tuning/sym_model](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/tuning/sym_model), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc)
- **\[Kernels\]** [device](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/device): one file for each collective, sendrecv.h, all_gather_v.h, and the symmetric directory
- **\[Measurements\]** [Crusoe Cloud: Validating InfiniBand performance](https://docs.crusoe.ai/networking/infiniband/validating-infiniband-performance), [Microsoft Azure HPC blog, June 2025](https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/-/4427238)
- **\[Multicast\]** [transport/nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/nvls.cc), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc), [tuning/ce_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ce_model.cc), [device/reduce_kernel.h](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/device/reduce_kernel.h)
- **\[Transports\]** [transport.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport.cc), [plugin/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/net.cc), [transport/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net.cc), [transport/net_socket.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_socket.cc), [plugin/gin.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/gin.cc), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc)
- **\[P2P and copy engines\]** [init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/init.cc) (round schedule), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc) (channels), [scheduler/allgatherv_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/allgatherv_sched.cc), [ce_coll.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/ce_coll.cc)
- **\[Topology\]** [graph/search.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/search.cc), [graph/connect.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/connect.cc), [graph/trees.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/trees.cc)

<script src="{{ '/assets/js/nccl-internals-1-what-collectives-do.js' | relative_url }}"></script>
