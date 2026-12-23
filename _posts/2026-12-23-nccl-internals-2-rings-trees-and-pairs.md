---
title: "NCCL Internals: Rings, Trees, and Pairs"
description: >-
  How NCCL runs each collective with rings, trees, PAT, and point-to-point rounds
date: 2026-12-23 08:00:00 -0500
categories: [Blog]
tags: [NCCL, GPU, Distributed, Performance]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=2 %}

A collective **algorithm** is a plan of transfers: which GPU sends which block to which GPU, and in which order. Two numbers describe each plan. The first is the number of steps, which sets the time of a small message. The second is the number of bytes that the busiest link must carry, which sets the time of a large message.

NCCL has three basic plans. In a **ring**, each GPU sends to the next GPU, and all links are busy. In a **tree**, the number of steps grows with the logarithm of the number of nodes. In **pairwise rounds**, each GPU sends directly to each other GPU. This article shows these plans for all eight collectives, with an animation of the data flow for each one.

The text uses the formula and the protocols (LL, LL128, and Simple) from {% include nccl-internals-link.html part=1 text="part 1" %}. All times are predictions of the NCCL 2.32.7 model, unless the text says something different.

## Channels, threads, and chunks {#channels}

The winner of the cost table is not yet a full plan. NCCL must also select how many parts of the GPU do the work.

A **channel** is one independent copy of the algorithm, with its own connections. One **CTA** (a group of threads on the GPU) runs each channel. Each channel moves a different part of the message. More channels give more bandwidth, but they also take compute resources and add start cost.

| System, AllReduce | Ring paths from the search | Channels | NVLS channels |
| --- | --- | --- | --- |
| HGX H100, 1 node | 12 paths of 30 GB/s | 24 | 16 |
| HGX H100, 16 nodes | 8 paths of 48 GB/s | 16 | 16 |
| HGX B200, 1 node | 16 paths of 45 GB/s | 32 | 24 |
| GB200 NVL72, 1 rack | 16 paths of 45 GB/s | 32 | 24 |

NCCL makes two copies of each ring path. Thus 12 paths give 24 channels.

### Small messages use fewer channels {#channels-small-messages-use-fewer-channels}

For Ring and Tree, NCCL starts with all channels. It removes channels, one at a time, until each thread has enough bytes. If one channel is still too much, it decreases the number of threads.

**The rule for Ring and Tree**

```text
while bytes < channels × threads × threshold:
    if channels > 1:  channels = channels − 1
    else:             threads  = threads / 2     (to a lower limit)

threshold:  LL = 8 bytes (Ring: 8 × N),  LL128 = 8 bytes,  Simple = 64 bytes
```

| AllReduce on one HGX H100 node | Selected kernel | Channels | Warps in each channel |
| --- | --- | --- | --- |
| 1 KiB | Ring / LL | 1 | 3 |
| 16 KiB | Ring / LL | 1 | 8 |
| 64 KiB | Ring / LL | 2 | 16 |
| 256 KiB | Ring / LL | 8 | 16 |
| 1 MiB | Ring / LL | 24 | 16 |
| 4 MiB | NVLS / Simple | 16 | 20 |

A warp is 32 threads. This is a maximum. The scheduler then gives each channel a minimum of 32 KiB of traffic, so a small call can use fewer.

### Large messages move as a pipeline {#channels-large-messages-move-as-a-pipeline}

A GPU starts to send before it has a full block. It cuts the block into chunks, and each chunk moves through the ring or the tree separately. All links are then busy at the same time.

| Protocol | Staging buffer for each connection | Chunk for Ring |
| --- | --- | --- |
| LL | 512 KiB (256 KiB of data) | 32 KiB of data |
| LL128 | 4.7 MiB | 562.5 KiB of data |
| Simple | 4 MiB | 2 MiB, sent in slices of 1 MiB |

Each buffer has 8 steps. The sender stops when all 8 steps are full, and the receiver returns credits when it reads them. For NVLS and for some trees, NCCL makes the chunks smaller for medium messages. Smaller chunks fill the pipeline sooner.

> **Note.** The animations below show one chunk for each block and one channel. In a real call, many chunks and channels do the same movement at the same time.
{: .prompt-info }

## A race between the kernels {#race}

The explorer shows the predicted time of each candidate. This animation shows what these times mean: all candidates start together, and the fastest one wins.

<div class="gn">
<figure class="fig" id="raceFig">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Seven AllReduce candidates start at the same time. Each lane fills at the predicted speed of that candidate. The message size and the system change in each round." role="img" viewBox="0 0 860 300">
</svg></div>
<figcaption><b>Each lane is one candidate, and a full lane is a completed AllReduce.</b> The light part is fixed time, which is the prediction for 1 KiB. The solid part is the time that the size adds. The lanes show the predictions of the NCCL model.</figcaption>
</figure>
</div>

Look at three things while it runs:

- **Small messages:** almost the full lane is light. The bandwidth has no effect, so the kernel with the fewest and shortest steps wins.
- **Medium messages:** the two parts are similar. Here a small change in the size can change the winner.
- **Large messages:** almost the full lane is solid. Only the bandwidth is important. On 16 nodes, Ring / Simple starts last and wins at 16 GiB.

LL is an example of both effects. It is among the first at 1 KiB, and it is the last at 1 GiB. Half of each LL line is flags, so it cannot use the full link.

## AllReduce {#allreduce}

Each GPU starts with a full vector. Each GPU ends with the sum of all vectors. This collective has the largest set of algorithms, because the reduction can occur in a GPU, in the NVLink switch, or in a network switch.

How to read the animations: each GPU has one cell for each block of the vector. Each color in a cell is the contribution of one GPU. A cell with all colors is complete. An empty cell shows that the GPU does not need that block now.

Most algorithms have a second, smaller figure. It shows the **work of the links**: NVLink of one GPU, and one NIC. The text above a bar gives the bytes as a part of the message size, for the direction with more bytes.

A dashed area shows that the link has completed its work and waits. **Links permit** is our calculation: the message size divided by the time of the slowest link. It ignores the latency. **Model** is the bandwidth that NCCL uses for the Simple protocol.

### Ring {#allreduce-ring}

Protocols: LL, LL128, Simple. This is the basic algorithm of NCCL, and it works on all systems.

<div class="gn">
<figure class="fig an nar" data-an="arRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Ring AllReduce on 4 GPUs. Three reduce steps, then three copy steps." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b>Six steps for 4 GPUs: 3 to add and 3 to copy.</b> Each link is busy in each step, and that is why a ring has good bandwidth.</figcaption>
</figure>
</div>

NCCL cuts the vector into *N* blocks. In the first *N* − 1 steps, each block moves around the ring and collects data. Then each GPU has one complete block. In the last *N* − 1 steps, the complete blocks move around the ring again.

<div class="gn">
<figure class="fig lkf" id="lkArRing">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the AllReduce ring on one H100 node, 16 H100 nodes, and 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>The ring on three systems.</b> On 16 H100 nodes, NVLink and the NIC complete at almost the same time.</figcaption>
</figure>
</div>

**How it uses the links.** NCCL puts the GPUs of a node next to each other in the ring. Thus a ring enters each node one time and leaves it one time. The topology search finds one ring for each NIC, and each ring enters the node at a different GPU.

A GPU thus sends 7 of 8 parts on NVLink and 1 of 8 parts through its NIC. On H100, NVLink is 8 times faster than the NIC, so the ring uses both links almost fully. This is why it is very good for extremely large messages.

On B200, NVLink is 15 times faster, but the ring gives it the same work. NVLink then waits for more than half of the time.

**For small messages**, the bytes are not important, but the steps are. On 16 nodes, 30 of the 254 steps use the network. With LL, these 30 steps take 81 µs of the 312 µs.

- **Good:** each GPU sends only 2(*N* − 1)/*N* × *n* bytes. No algorithm without help from a switch can send less.
- **Bad:** there are 2(*N* − 1) steps. With 128 GPUs, this is 254 steps.
- **It wins for:** small messages on one 8-GPU node (with LL), because 14 short steps cost little. It also wins for extremely large messages on many nodes (with Simple).

### Tree {#allreduce-tree}

Protocols: LL, LL128, Simple. NCCL uses two trees at the same time.

<div class="gn">
<figure class="fig an" data-an="arTree">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Double binary tree AllReduce on 4 nodes. Two mirrored trees each carry one half of the data." role="img" viewBox="0 0 860 300">
</svg></div>
<figcaption><b>Two trees, and each tree carries half of the data.</b> An inner node of one tree is a leaf in the other tree. These are the trees that NCCL makes for 4 nodes.</figcaption>
</figure>
</div>

In one tree, half of the nodes are leaves. A leaf sends its data one time and does no more work, so its link is not used well. NCCL adds a second tree where the leaves and the inner nodes change roles. Now each node has approximately the same load.

The tree connects nodes. In a node, the GPUs make a chain from the GPU that has the network connection. Thus the latency has a part for log₂ of the nodes and a part for the GPUs in one node.

<div class="gn">
<figure class="fig lkf" id="lkArTree">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the AllReduce tree on 2 and 16 H100 nodes, and on 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>A tree moves almost the same bytes as a ring.</b> The values for the NIC are for the node with the most work.</figcaption>
</figure>
</div>

**How it uses the links.** In the node, the chain uses only NVLink. On these systems, only the first GPU of each chain uses the network. The channels use different NICs, so all NICs work.

**The tree saves steps. It sends almost the same bytes as a ring.** On 16 nodes, it needs 8 network steps, and the ring needs 30. With LL, the 8 steps take 40 µs of the 55 µs. The full ring needs 312 µs.

For large messages, the links permit approximately the same bandwidth as for a ring. But the model gives the tree less. On 16 H100 nodes, it limits each tree path to 36 GB/s and then multiplies the result by 0.85.

- **Good:** the network part of the latency grows only with log₂(*M*).
- **Bad:** the model gives a tree half of the bus bandwidth, and less at medium sizes.
- **It wins for:** small and medium messages on two or more nodes. On 16 HGX H100 nodes, Tree / LL wins to 128 KiB, and Tree / LL128 wins to 8 MiB.

AllReduce has more algorithms than the ring and the tree: NVLS and the symmetric kernels, which use the NVLink switch, and NVLSTree and CollNet, which work across many nodes.

## AllGather {#allgather}

Each GPU starts with one block. Each GPU ends with the blocks of all GPUs. There is no reduction, so this is only a question of copies. Each GPU must receive *N* − 1 blocks, and no algorithm can avoid this.

In the small animations, one color is the block of one GPU. In the animations with more than 4 GPUs, the number in a cell identifies the block.

### Ring {#allgather-ring}

Protocols: LL, LL128, Simple. This is the second half of the AllReduce ring.

<div class="gn">
<figure class="fig an nar" data-an="agRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Ring AllGather on 4 GPUs in three steps." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b><i>N</i> − 1 steps, and each link carries one block in each step.</b> Each GPU receives only the bytes that it needs.</figcaption>
</figure>
</div>

With one GPU in each node and registered buffers, the NICs can send directly from the user buffer. Then one warp controls the network, and the other warps do the local copy.

<div class="gn">
<figure class="fig lkf" id="lkAgRing">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the AllGather ring on one H100 node, 16 H100 nodes, and 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>Half of the AllReduce work, with the same balance.</b> On 16 H100 nodes, the NIC completes a little later than NVLink.</figcaption>
</figure>
</div>

**How it uses the links.** Each ring enters a node one time, so each block goes into each node only one time. The GPUs then send it to each other on NVLink. No algorithm can send fewer bytes to a node, so the ring is difficult to improve.

- **It wins for:** almost all sizes in the general table. Only the protocol changes. On one HGX H100 node, LL wins to 4 MiB, LL128 wins at 8 MiB and 16 MiB, and Simple wins from 32 MiB.

### PAT {#allgather-pat}

Protocol: Simple. PAT (parallel aggregated trees) is for many nodes. NCCL enables it by default when each node has one GPU in the communicator.

<div class="gn">
<figure class="fig an nar" data-an="agPat">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. PAT AllGather on 8 ranks. Hops of 4, then 2, then 1." role="img" viewBox="0 0 490 416">
</svg></div>
<figcaption><b>Three hops for 8 ranks, because log₂ 8 = 3.</b> The messages get larger: 1 block, then 2 blocks, then 4 blocks.</figcaption>
</figure>
</div>

Each block has its own binary tree, and all *N* trees run at the same time. The distance of each hop is a power of 2. Thus a rank talks to only log₂(*N*) peers. If two or more blocks go to the same peer, PAT puts them in one network message. This is the aggregation in its name.

The animation shows one hop distance at a time. The real kernel mixes these hops in a pipeline. One thread calculates the steps, and the other warps do the copies.

**How it uses the links.** With one GPU in each node, all hops use the NIC. PAT and the ring both send *N* − 1 blocks. On 16 nodes, PAT needs 4 network steps and the ring needs 15.

The model gives PAT 36 GB/s and the ring 51 GB/s, because the links are not equally busy in PAT. Thus PAT wins only while the steps are more important than the bytes.

- **It wins for:** small and medium messages with one GPU in each node. With 16 such nodes, the table selects PAT to 8 MiB. Ring / LL128 and then Ring / Simple win after that.
- **In the 1 KiB case:** PAT needs 69 µs, and the best ring needs 82 µs.
- **With more GPUs in each node:** PAT can use NVLS in the node, but the default model gives it an extremely high cost. You must select it yourself.

AllGather has more algorithms too: NVLS, the symmetric kernels, the copy engines, and the rail ring.

## ReduceScatter {#reducescatter}

Each GPU starts with a full vector. Each GPU ends with its own block of the sum. This is an AllGather in the opposite direction, with additions. Each algorithm thus has a mirror in the AllGather section, and the general model gives almost the same times.

### Ring {#reducescatter-ring}

Protocols: LL, LL128, Simple. This is the first half of the AllReduce ring.

<div class="gn">
<figure class="fig an nar" data-an="rsRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Ring ReduceScatter on 4 GPUs in three steps." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b><i>N</i> − 1 steps.</b> The partial sums move around the ring. In the last step, each GPU gets its own complete block.</figcaption>
</figure>
</div>

In each step, a GPU receives a partial sum, adds its own data, and sends the result to the next GPU. The kernel does these three operations in one loop. The data does not go to main memory between them.

**How it uses the links.** The bytes are the same as for the AllGather ring: 0.87 times the size on NVLink and 0.12 times the size on each NIC. A partial sum has the same size as a block. Thus the node sends one sum and not 8 contributions.

- **It wins for:** almost all sizes in the general table, as for AllGather. LL wins first, then LL128, then Simple.

### PAT {#reducescatter-pat}

Protocol: Simple. The rules are the same as for AllGather, but the hops are in the opposite order.

<div class="gn">
<figure class="fig an nar" data-an="rsPat">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. PAT ReduceScatter on 8 ranks. Hops of 1, then 2, then 4." role="img" viewBox="0 0 490 416">
</svg></div>
<figcaption><b>The messages get smaller: 4 partial sums, then 2, then 1.</b> The height of the orange color shows how many of the 8 contributions a block has. Blue is complete.</figcaption>
</figure>
</div>

A block that must go a distance of 7 goes 1, then 2, then 4. At each stop, the rank adds its own data. A block with a distance of 4 goes directly. Partial sums for different destinations can go in the same network message.

- **It wins for:** small and medium messages with one GPU in each node. With 16 such nodes, the limit is 8 MiB, as for AllGather.

ReduceScatter has more algorithms too: NVLS, the symmetric kernels, and the rail all-to-all.

## Broadcast {#broadcast}

One GPU, the root, has a vector. Each GPU ends with a copy of it. There is no reduction.

A tree looks like the natural algorithm for a broadcast. NCCL does not use it. In version 2.32, the only general algorithm for Broadcast is the ring, with LL, LL128, or Simple. The cost model selects only the protocol.

### Ring, used as a chain {#broadcast-ring-used-as-a-chain}

<div class="gn">
<figure class="fig an nar" data-an="brRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Pipelined chain Broadcast from GPU 0 through GPU 1, GPU 2, and GPU 3." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b>The chunks follow each other through the chain.</b> The last link of the ring, from GPU 3 to the root, is not used.</figcaption>
</figure>
</div>

The root sends chunk after chunk to the next GPU. Each GPU writes a chunk to its output and sends it on. The last GPU only receives.

This is a pipeline. If the message has many chunks, all links are busy for most of the time. Each link carries the full message one time, so the bandwidth is equal to the bandwidth of the bus.

- **Good:** on large messages, the time is almost equal to one copy of the data over the links, for any number of GPUs.
- **Bad:** the first chunk must go through *N* − 1 GPUs. For a small message on many nodes, this wait is the full cost.

The chunk for Simple is only 512 KiB here. For the other rings, it is 2 MiB. A smaller chunk fills the chain sooner.

<div class="gn">
<figure class="fig lkf" id="lkBrRing">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the broadcast chain on one H100 node, 16 H100 nodes, and 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>Each link carries the message one time.</b> The channels divide the message between 8 NICs.</figcaption>
</figure>
</div>

**How it uses the links.** The chain goes through all GPUs of a node before it goes to the next node. The message thus enters each node only one time. On H100, NVLink and the NIC are almost equally busy.

**Why not multicast?** A broadcast looks like the perfect case: one sender, and the same data for all GPUs. The switch could replace 7 steps with one. But NCCL 2.32 has no multicast kernel for Broadcast.

### What the model calculates {#broadcast-what-the-model-calculates}

| System | LL | LL128 | Simple |
| --- | --- | --- | --- |
| HGX H100, 1 node | 7.2 µs, 141 GB/s | 15.9 µs, 331 GB/s | 11.8 µs, 360 GB/s |
| HGX H100, 2 nodes | 49.8 µs, 39 GB/s | 78 µs, 294 GB/s | 232 µs, 384 GB/s |
| HGX H100, 16 nodes | 352 µs, 20.4 GB/s | 526 µs, 294 GB/s | 1800 µs, 384 GB/s |
| GB200 NVL72, 1 rack | 49.8 µs, 282 GB/s | 151 µs, 640 GB/s | 296 µs, 720 GB/s |

**A large jump in the latency.** One node has 7.2 µs, and NVL72 has 49.8 µs. The model has two rules, and the topology search decides which rule applies. If all ring channels visit the GPUs in the same order, the model adds only one step. If the order is different, it adds *N* steps.

This limit is a rule of the model. The hardware has no such limit. In the two cases, the first chunk goes through the same type of chain.

**The effect on the protocol.** With only one step, Simple has less latency than LL128, and also more bandwidth. Thus LL128 can never win on one HGX node. The change is directly from LL to Simple:

**Broadcast on one HGX H100 node: the size where LL and Simple are equal**

```text
7.2 + S / 141,000 = 11.8 + S / 360,000
S = 4.6 / (1/141,000 − 1/360,000) = 1.07 × 10⁶ bytes ≈ 1.0 MiB
```

| System | LL | LL128 | Simple |
| --- | --- | --- | --- |
| HGX H100, 1 node | to 1 MiB | — | from 2 MiB |
| HGX B200, 1 node | to 2 MiB | — | from 4 MiB |
| HGX H100, 2 nodes | to 1 MiB | 2 MiB to 128 MiB | from 256 MiB |
| HGX H100, 16 nodes | to 2 MiB | 4 MiB to 1 GiB | from 2 GiB |
| GB200 NVL72, 1 rack | to 32 MiB | 64 MiB to 512 MiB | from 1 GiB |

### Many roots in one group: AllGatherV {#broadcast-many-roots-in-one-group-allgatherv}

Put two or more broadcasts with different roots between `ncclGroupStart` and `ncclGroupEnd`. NCCL then puts them all in one kernel, which the code calls **AllGatherV**.

<div class="gn">
<figure class="fig an nar" data-an="gvRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Two broadcasts with roots GPU 0 and GPU 2 that share one ring." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b>Two broadcasts share the ring.</b> Each root starts at a different location, so the links that one broadcast does not use carry the other one.</figcaption>
</figure>
</div>

The kernel has a list of broadcasts. It moves one chunk of the first, then one chunk of the second, and then starts again at the first. The sizes can be different. This gives you an AllGather with a different size for each rank, which the NCCL API does not have.

- **One root:** if all broadcasts in the group have the same root, NCCL uses the normal chain.
- **Protocol:** NCCL asks the cost table of AllGather. It uses the size of the largest broadcast multiplied by *N*.
- **Configuration:** a broadcast with its own resource limits or its own algorithm selection does not go into this kernel. `NCCL_ALLGATHERV_ENABLE=0` disables it.

> **Caution.** NCCL asks the full AllGather table, but then it always runs the ring. With one GPU in each node, the table can return PAT for small messages. PAT has only the Simple protocol, so the ring then also uses Simple. This comes from the source code, and we did not measure the effect.
{: .prompt-warning }

## Reduce {#reduce}

Each GPU has a full vector. Only the root gets the sum. This is a Broadcast in the opposite direction, with additions.

### Ring, used as a chain {#reduce-ring-used-as-a-chain}

<div class="gn">
<figure class="fig an nar" data-an="rdRing">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Pipelined chain Reduce that ends at GPU 0." role="img" viewBox="0 0 470 300">
</svg></div>
<figcaption><b>The sum collects one more contribution at each GPU.</b> The GPU after the root starts the chain, and the root is the last GPU.</figcaption>
</figure>
</div>

Protocols: LL, LL128, Simple. Each GPU in the middle receives a partial sum, adds its own data, and sends the result. It does not write to its output buffer. Only the root writes a result.

NCCL has no tree, no NVLS, and no symmetric kernel for Reduce. The model uses the same formula as for Broadcast, so the tables in the Broadcast section apply here too.

**How it uses the links.** The bytes are the same as for Broadcast, in the opposite direction. The sum of a node leaves the node one time. The NVLink switch could add the data, but NCCL has no kernel for this in Reduce.

### Reduce or AllReduce? {#reduce-reduce-or-allreduce}

An AllReduce has better algorithms than a Reduce. Thus a Reduce is not always faster, even if it does less work. Compare the predictions for small messages:

| 8 KiB | Reduce | AllReduce |
| --- | --- | --- |
| HGX H100, 1 node | Ring / LL, 7.3 µs | Ring / LL, 15.1 µs |
| HGX H100, 16 nodes | Ring / LL, 353 µs | Tree / LL, 56.5 µs |
| GB200 NVL72, 1 rack | Ring / LL, 49.8 µs | NVLS / Simple, 25.0 µs |

On 16 nodes, the chain goes through 128 GPUs, and the tree needs only a few network steps. If a small Reduce on many nodes is slow, measure an AllReduce and ignore the result on the other ranks. Do the same test for a small Broadcast: set the input to zero on all ranks but the root.

> **Note.** These numbers are predictions. The comparison of two collectives is not something that NCCL does. Measure both on your system before you change your code.
{: .prompt-info }

## The point-to-point engine {#p2p}

AlltoAll, Gather, and Scatter have no algorithms of their own. NCCL changes them into sends and receives. `ncclSend` and `ncclRecv` in one group use the same engine. Thus this section applies to all of them.

### Rounds: who talks to whom {#p2p-rounds-who-talks-to-whom}

Each GPU has a list of rounds. In one NVLink domain, GPU *r* sends to GPU *r* + *d* in round *d*, and it receives from GPU *r* − *d*. Each GPU then has exactly one sender and one receiver in each round. No GPU gets data from two senders in the same round.

On more than one node, NCCL makes groups of up to 8 GPUs. First it goes through the 8 GPUs of one group, and then it goes to the next group. The distance between the groups is 0, 1, 3, 6, 10, 15, and so on. This order spreads the traffic over the network.

### Channels: how rounds run in parallel {#p2p-channels-how-rounds-run-in-parallel}

The rounds do not wait for each other. Each round starts at a different channel, and one channel can serve up to 8 peers at the same time. The warps of the CTA are divided between these peers. One half sends, and the other half receives.

<div class="gn">
<figure class="fig" id="p2pFig">
<div class="ahead"><p class="acap"></p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Each of the eight rounds is one diagonal of the matrix of senders and receivers. Each round uses four different channels of the 32 channels." class="nar" role="img" viewBox="0 0 490 262">
</svg></div>
<figcaption><b>Eight rounds fill 32 channels exactly.</b> This is the plan for one HGX node with blocks from 32 KiB to 64 MiB. Each number is the round.</figcaption>
</figure>
</div>

The rounds that share a channel at the same time must be in the same group of 8 rounds. Other rounds on that channel wait.

| System | P2P channels | Maximum channels for each peer | What this gives |
| --- | --- | --- | --- |
| HGX H100 or B200, 1 node | 32 | 32 | 8 rounds × 4 channels: all rounds run together |
| HGX H100 or B200, 2 nodes | 16 | 4 | 2 groups of 8 peers |
| HGX H100 or B200, 16 nodes | 16 | 1 | 16 groups of 8 peers, one group in each channel |
| HGX B300, 16 nodes | 32 | 2 | The same, with 2 channels for each peer |
| GB200 NVL72, 1 rack | 32 | 32 | 72 rounds on 32 channels, so a channel does 2 or 3 rounds, one after the other |

On 16 HGX nodes, one kernel can serve all 128 peers at the same time: 16 channels with 8 peers in each.

### Protocol: a fixed rule {#p2p-protocol-a-fixed-rule}

The cost table does not contain sends and receives. NCCL uses these rules:

- **Between nodes:** always Simple. The shared network buffers have no area for LL by default.
- **On NVLink, small:** LL, if each channel has 16 KiB or less. `NCCL_P2P_LL_THRESHOLD` changes this limit.
- **On NVLink, large:** Simple. Very large messages get more channels.
- **LL128:** never. The P2P kernel does not have it.

| Bytes for each peer | HGX H100 or B200, 1 node | 16 nodes: peer on the same node |
| --- | --- | --- |
| To 8 KiB | LL, 1 channel | LL, 1 channel |
| 16 KiB | LL, 2 channels | LL, 1 channel |
| 32 KiB to 128 KiB | LL, 4 channels | Simple, 1 channel |
| 256 KiB to 64 MiB | Simple, 4 channels | Simple, 1 channel |
| 128 MiB | Simple, 8 channels | Simple, 1 channel |
| 256 MiB | Simple, 16 channels | Simple, 1 channel |
| From 512 MiB | Simple, 32 channels | Simple, 1 channel |

On the 16 nodes, a peer on a different node always gets Simple on one channel. These numbers come from the functions in NCCL that make the plan. As before, they ran on descriptions of the systems.

### Registered buffers {#p2p-registered-buffers}

With registered buffers, Simple can write directly to the buffer of the receiver on NVLink. This removes one copy. Between nodes, the NIC can read the user buffer directly, but only if PXN is not in use. The next section shows PXN.

> **Note.** An AlltoAllV has a different size for each pair of ranks. NCCL has no function for it. Make it from `ncclSend` and `ncclRecv` calls in one group. The engine is the same.
{: .prompt-info }

## AlltoAll {#alltoall}

Each GPU has a different block for each other GPU. It is a transpose of a matrix: the rows are the senders, and the columns are the receivers. No block has two receivers, so multicast cannot help. No data is added, so a switch cannot decrease the traffic.

### Pairwise exchange {#alltoall-pairwise-exchange}

<div class="gn">
<figure class="fig an nar" data-an="aaP2p">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. AlltoAll on 4 GPUs in four rounds." role="img" viewBox="0 0 470 344">
</svg></div>
<figcaption><b>One send and one receive for each GPU in each round.</b> The top row is the send buffer, and →2 is the block for GPU 2. In the bottom row, ←1 is the block from GPU 1.</figcaption>
</figure>
</div>

The animation shows the rounds one after the other. In a real call on one HGX node, all rounds run at the same time on different channels.

- **Good:** each block moves one time, directly to its destination. No algorithm sends fewer bytes.
- **Bad:** the number of messages of each GPU grows with *N*. With 1024 GPUs and small blocks, most of the time is message overhead.

There is no prediction from NCCL for AlltoAll. You can calculate a lower limit from the link speed:

**Our lower limit for the time. This is not an NCCL formula.**

```text
one NVLink domain:   (N − 1) × block / NVLink bandwidth
many nodes:          (N − GPUs per node) × block / NIC bandwidth of one GPU

example, 16 HGX H100 nodes, 1 MiB for each peer:
(128 − 8) × 1,048,576 bytes / 48 GB/s = 2.6 ms
```

### PXN: fewer flows between the nodes {#aa-pxn}

PXN means that a GPU uses the NIC of a different GPU on the same node. It is on by default when the GPUs of a node have NVLink.

<div class="gn">
<figure class="fig an" data-an="aaPxn">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. PXN. Three GPUs of node 0 send nine blocks to three GPUs of node 1 on three rails." role="img" viewBox="0 0 860 384">
</svg></div>
<figcaption><b>NVLink changes the rail, and then the network goes straight.</b> A number in the second row of node 0 is the GPU that wrote the block.</figcaption>
</figure>
</div>

A rail connects the NICs with the same local number, usually through one switch. A block for GPU 5 must arrive on rail 2. Without PXN, GPU 0 can send it from its own NIC, and the packet must then change the rail in a higher switch.

With PXN, GPU 0 writes the block through NVLink into a buffer on GPU 2. This GPU has the NIC on rail 2. The NIC then sends the block on its own rail.

<div class="gn">
<figure class="fig lkf" id="lkAaPxn">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of AlltoAll on 16 nodes, without PXN and with PXN." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>PXN uses time that NVLink does not need.</b> All three cases use 16 nodes with 8 GPUs.</figcaption>
</figure>
</div>

**How it uses the links.** On 16 nodes, 120 of the 128 blocks of each GPU must go through the NIC. No algorithm can decrease this, so the NIC always sets the time.

NVLink has almost no work without PXN. With PXN it carries 112 blocks, but it still waits for 88% of the time on H100. Thus the additional copy costs little, and the network gets easier traffic.

PXN has a second advantage. Blocks from different GPUs for the same destination are now at one NIC. The proxy thread on the CPU can put them in one grouped receive. This decreases the number of messages, and that is important for small blocks.

The cost is one more copy through NVLink. `NCCL_PXN_DISABLE=1` disables PXN. `NCCL_P2P_PXN_LEVEL` controls when sends use it.

PXN needs GPUDirect RDMA. With TCP, each GPU sends through its own host memory, and the proxy cannot use the NIC of a different GPU.

### Symmetric kernel: `AlltoAll_LL` {#alltoall-symmetric-kernel-alltoall-ll}

NCCL 2.32 has a special kernel for small blocks. It is not automatic. You must name it in `NCCL_SYM_KERNEL`, or NCCL uses the P2P engine.

- **How it works:** each GPU writes LL lines into a scratch area on each other GPU. The receiver polls the flags and copies the data out. There are no credits and no acknowledgements.
- **Between nodes:** the kernel uses GPU-initiated networking (GIN). If the NIC supports it, the GPU starts the network writes itself. If not, a CPU thread starts them. All GPUs must be able to reach each other on the network.
- **Limit:** the full call must fit in the scratch area. With the default of 256 KiB and 8 GPUs, the limit is 4672 bytes for each peer. `NCCL_SYMK_LL_SCRATCH_SIZE` increases it, up to 1 MiB for each peer.
- **Rubin:** this kernel is not available.

> **Caution.** If you request this kernel and it cannot do the call, the call fails. It does not go back to the P2P engine.
{: .prompt-warning }

### Copy engines {#alltoall-copy-engines}

<div class="gn">
<figure class="fig an nar" data-an="aaCe">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Copy engine AlltoAll on 4 GPUs. All blocks move at the same time." role="img" viewBox="0 0 470 344">
</svg></div>
<figcaption><b>All copies are in one batch, and they go directly to the output buffers.</b> There is no GPU kernel and no staging buffer.</figcaption>
</figure>
</div>

This path needs the policy `NCCL_CTA_POLICY_ZERO` and a symmetric window for the receive buffer. The GPUs wait for each other, start the copies, and then wait for each other again. For AlltoAll, there is no automatic size limit as for AllGather.

On more than one node, a **hierarchical** version does two things at the same time. The copy engines move the blocks in the node, and a CPU thread starts the network writes for the other nodes. Then each GPU waits for the arrival signals. This version needs a symmetric window for both buffers.

### Which one, and when? {#alltoall-which-one-and-when}

| Block for each peer | What sets the time | What to do |
| --- | --- | --- |
| **Small**, to some KB | The number of messages | Keep PXN on. Test `AlltoAll_LL`. |
| **Medium** | Messages and bandwidth | Use the default. Register the buffers. |
| **Large** | The slowest link: NVLink in a node, the NIC between nodes | Use the default. If the kernel takes compute time from your model, test the copy engines. |

## Scatter {#scatter}

The root has one block for each GPU. Each GPU gets its own block.

<div class="gn">
<figure class="fig an nar" data-an="scRoot">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Scatter from GPU 0 to seven other GPUs." role="img" viewBox="0 0 490 416">
</svg></div>
<figcaption><b>The root does all sends.</b> The other GPUs each have one receive.</figcaption>
</figure>
</div>

The root makes *N* sends, and one of them is a copy to itself. Each other rank makes one receive. The P2P engine then uses the rules from its own section. One channel serves up to 8 peers, and different channels serve different peers.

**The limit is the root.** All bytes leave from one GPU. In one node, its time is at least (*N* − 1) × *n* divided by the bandwidth of its NVLink.

<div class="gn">
<figure class="fig lkf" id="lkScRoot">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the root in a Scatter on one H100 node, and on 16 H100 nodes without and with PXN." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>PXN gives the root 8 NICs.</b> The bars show the root and its busiest NIC.</figcaption>
</figure>
</div>

**How it uses the links.** On many nodes, PXN has a large effect. The root writes each block through NVLink to the local GPU that is on the correct rail. All 8 NICs of the node then send for the root.

Without PXN, one NIC must send 120 blocks. With PXN, each NIC sends only 15. The links then permit 8 times more bandwidth, and NVLink and the NICs are equally busy.

- **Small blocks:** LL in one node, and Simple between nodes.
- **Large blocks:** Simple, with the direct path from the root to each GPU.
- **Copy engines:** with `NCCL_CTA_POLICY_ZERO`, a symmetric receive window, and one NVLink domain, the root does one batch of copies. The other GPUs do not copy, but they wait in the two synchronization steps.

## Gather {#gather}

Each GPU has one block. The root gets all of them, in rank order.

<div class="gn">
<figure class="fig an nar" data-an="gaRoot">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Gather from seven GPUs to GPU 0." role="img" viewBox="0 0 490 416">
</svg></div>
<figcaption><b>This is a Scatter in the opposite direction.</b> The root has <i>N</i> receives, and each other rank has one send.</figcaption>
</figure>
</div>

**The limit is again the root.** But here, *N* − 1 senders write to one receiver at the same time. This is an **incast**. On NVLink, the switch divides the bandwidth of the receiver between the senders. On the network, the NICs and the switches must slow down the senders.

<div class="gn">
<figure class="fig lkf" id="lkGaRoot">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the root in a Gather on one H100 node, on 16 H100 nodes, and on 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>On many nodes, one NIC receives almost all the data.</b> The bars show the links of the root.</figcaption>
</figure>
</div>

**How it uses the links.** PXN cannot help the root here. NCCL uses PXN only on the side that sends, and all senders select the rail of the root. Thus 120 blocks arrive through one NIC.

On 16 nodes, the links thus permit a Gather 8 times less bandwidth than a Scatter. If the root has more than one NIC, the limit is higher.

- **Credits:** with staging buffers, a sender stops when its buffer is full. Thus the root controls the speed.
- **Copy engines:** each GPU writes its block directly to the root. The conditions are the same as for Scatter.

### Gather or AllGather? {#gather-gather-or-allgather}

An AllGather gives the result to all GPUs, and it uses all links. A Gather uses only the links of the root. In one NVLink domain, each GPU must receive the same number of bytes in an AllGather as the root in a Gather. Thus a large AllGather can take approximately the same time.

Use Gather when the memory is important. Only the root needs *N* × *n* bytes for the output.

> **Note.** Registered buffers have one difference. For AlltoAll, normal registration with `ncclCommRegister` is sufficient for the direct path. For Gather and Scatter, NCCL uses the direct path only in a captured CUDA graph.
{: .prompt-info }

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

<script src="{{ '/assets/js/nccl-internals-2-rings-trees-and-pairs.js' | relative_url }}"></script>
