---
title: "NCCL Internals: Hierarchical Collectives"
description: >-
  How NVLink in the node and RDMA between the nodes become one pipeline, in NCCL and in MSCCL++
date: 2027-01-11 08:00:00 -0500
categories: [Blog]
tags: [NCCL, NVLink, RDMA, GPU]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=8 %}

A GPU cluster has two types of link. **Scale-up** links, such as NVLink, connect the GPUs of one node or rack. **Scale-out** links, such as InfiniBand and Ethernet, connect the nodes. For one GPU, the scale-up links are approximately 8 to 15 times faster.

A **hierarchical collective** uses a different method on each type of link, and it connects the two into one pipeline. NCCL uses this method on systems with many nodes, and the method needs everything from the earlier parts: the algorithms, the switch, RDMA, and the network engines.

This article starts with four rules for such a collective, with a small example in numbers. Then it shows the hierarchical algorithms of NCCL, and compares four real implementations of the same idea. A calculator at the end shows which tier sets the time on your system.

## How to build a hierarchical collective {#hier}

Now put the parts together. You have N scale-up domains with g GPUs each. Inside a domain, NVLink is fast. For HGX H100, a GPU has 450 GB/s in each direction on NVLink, and usually 50 GB/s on its NIC. A good algorithm does as much work as possible on NVLink.

### Rule 1: reduce before you cross {#r1}

Each GPU owns one part of the message, the **slice**. In the first phase, the GPUs of one node add their data for each slice. After this, one value goes across the network in place of g values.

<div class="gn">
<figure class="fig" id="tier">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Two nodes with four GPUs each do an AllReduce in three phases. The cells show the values." role="img" viewBox="0 0 860 396">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="cell" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>One GPU.</b> The value of this GPU only.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="part2" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Node sum.</b> Four GPUs are in the value.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="full2" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Final sum.</b> All eight GPUs are in the value.</span></div></div>
<figcaption>AllReduce on 2 nodes with 4 GPUs. GPU 0 starts with 1 in all blocks, GPU 1 starts with 2, and so on.</figcaption>
</figure>
</div>

The three phases have names that you know:

1. **Up:** a ReduceScatter inside each node. Each GPU gets the node sum of its slice.
2. **Across:** an AllReduce between the GPUs with the same local number. Each group of these GPUs is a **rail**.
3. **Down:** an AllGather inside each node. Each GPU gets the slices of the other GPUs.

`AllReduce(N × g) = ReduceScatter(g) + AllReduce(N) on g rails + AllGather(g)`

Compare this with a ReduceScatter where each GPU sends directly to all others. Without the first phase, the network carries g times more data. For 8 GPUs in a node, that is 8 times more.

> **Be careful.** A flat ring is good for the network. It crosses each node border only one time, so it also has almost the minimum number of bytes. Its problem is the number of steps: 2 × (N × g − 1), one after the other.
{: .prompt-info }

### Rule 2: use all rails at the same time {#r2}

In a rail network, each GPU has its own NIC, and all NICs with number k connect to the same switch. Thus phase 2 runs g times in parallel, one time for each rail. No rail waits for a different rail. Phase 1 makes this possible, because it gives each GPU an equal slice.

### Rule 3: do not wait for a full phase {#r3}

If each phase waits for the one before, the links take turns, and each one is idle for much of the time. Cut the slice into chunks. When chunk 0 is reduced, send it, and reduce chunk 1 at the same time. Then the slowest link sets the time.

### Rule 4: the handoff must be correct {#handoff}

The two tiers meet in GPU memory. At this point, you need three guarantees. Most errors in hierarchical kernels are here.

| Handoff | What can go wrong | Who gives the guarantee |
| --- | --- | --- |
| **NVLink → NIC**: the NIC reads data that peers wrote | The NIC sends old data | The peers signal with release order, or the packets have flags. Then the thread that posts reads the signal first. |
| **NIC → GPU**: the kernel reads data that the NIC wrote | The kernel adds old data | CPU proxy: the flush, then the tail. GIN: a strong signal. MSCCL++: the atomic add, or a flag in each packet. |
| **Credit**: a buffer is used again | New data destroys data that is in use | CPU proxy: head and `done`. GIN: credits of the inbox. MSCCL++ plans: two scratch buffers, used in turn. |

## AllReduce on many nodes {#allreduce}

The next sections show how NCCL uses the four rules in its own algorithms.

How to read the animations: each GPU has one cell for each block of the vector. Each color in a cell is the contribution of one GPU. A cell with all colors is complete. An empty cell shows that the GPU does not need that block now.

The smaller figures show the work of the links: NVLink of one GPU, and one NIC. The text above a bar gives the bytes as a part of the message size. A dashed area shows that the link has completed its work and waits. **Links permit** is the message size divided by the time of the slowest link. **Model** is the bandwidth that NCCL uses for the Simple protocol.

### NVLSTree {#ar-nvlstree}

Protocol: Simple. This is NVLS in each node and a double tree between the nodes.

<div class="gn">
<figure class="fig an" data-an="arNvlsTree">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. NVLSTree AllReduce on 2 nodes with 2 GPUs each." role="img" viewBox="0 0 860 324">
</svg></div>
<figcaption><b>The switch does the work in the node, and only the heads use the network.</b> Each half uses a different tree, with a different root node.</figcaption>
</figure>
</div>

The network carries only one sum for each node. The latency grows with log₂(*M*), and the chain in the node is not necessary.

This is a **hierarchical** algorithm: it uses a different method for each type of link.

1. **NVLink, up:** the head gets the sum of its node with one multicast load.
2. **Network:** the heads send one sum for each node through a double tree, with RDMA or TCP.
3. **NVLink, down:** the head gives the result to its node with one multicast store.

<div class="gn">
<figure class="fig lkf" id="lkArNvlsTree">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of NVLSTree on 2 and 16 H100 nodes, and on 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>The slowest link changes with the number of nodes.</b> On 2 nodes, NVLink sets the time. On 16 nodes, the NIC sets it. On B200, the model gives 1% more than our limit, because the two calculations are not the same.</figcaption>
</figure>
</div>

**How it uses the links.** Each GPU is a head for 1/8 of the message, so each NIC gets an equal part. A node has up to two children in one tree, and it is a leaf in the other tree. A NIC thus sends up to 0.25 times the size.

With only 2 nodes, each NIC sends half of this: 0.125 times the size. The limit is then NVLink and not the network.

**Compared with a ring**, the network carries approximately the same bytes. But there are only 8 network steps on 16 nodes, and NVLink has less work.

**All links work at the same time.** NVLink does not wait until the network is ready. The kernel cuts the message into chunks and divides its warps into four groups:

<div class="gn">
<figure class="fig" id="hierPipe">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. A time chart with four rows: scatter, reduce, broadcast, and gather. Six chunks move through the rows, and the rows overlap." role="img" viewBox="0 0 860 258">
</svg></div>
<figcaption><b>Four groups of warps in one CTA, on a node that is not the root.</b> Blue is work in the node, and orange also uses the network. The time scale is not real.</figcaption>
</figure>
</div>

- **Scatter** copies the input into staging buffers that the switch can read.
- **Reduce** reads the node sum with a multicast load. It writes the sum into the network buffer.
- **Broadcast** takes the final sum from the network. It writes the sum to all local GPUs with a multicast store.
- **Gather** copies the result from the staging buffers to the output.

Registered buffers remove the work of Scatter and Gather. On the root node, one group does the jobs of Reduce and Broadcast.

- **It wins for:** large messages on two or more nodes. On 16 HGX H100 nodes, it wins from 16 MiB to 4 GiB. After that, Ring / Simple has a little more bandwidth in the model (194 GB/s and 183 GB/s).

### CollNet Direct and CollNet Chain {#allreduce-collnet-direct-and-collnet-chain}

Protocol: Simple. These need a network switch that can add data, such as InfiniBand with SHARP, and a CollNet plugin. `NCCL_COLLNET_ENABLE=1` enables them.

<div class="gn">
<figure class="fig an" data-an="arColl">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. CollNet Direct AllReduce on 2 nodes with 2 GPUs each. The network switch adds the data of the nodes." role="img" viewBox="0 0 860 324">
</svg></div>
<figcaption><b>The network switch makes the sum of all nodes.</b> The network part is one trip up and one trip down, for any number of nodes.</figcaption>
</figure>
</div>

- **Direct:** each GPU sends each part directly to the GPU that is the head for that part. This design supports a maximum of 8 GPUs in each node.
- **Chain:** the GPUs of a node make a chain. The sum moves along the chain to the head, then to the network, and then back along the chain.
- **NVLS with CollNet:** if you have both types of switch, the NVLink switch replaces the local exchange. This is the only way to use plain NVLS on more than one node.

<div class="gn">
<figure class="fig lkf" id="lkArColl">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of CollNet Direct on 16 H100 and 16 B200 nodes, and of NVLS with CollNet on 16 H100 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>The NIC sends only 0.125 times the size, for any number of nodes.</b> On H100, NVLink then sets the time.</figcaption>
</figure>
</div>

**How it uses the links.** Each node sends its sum one time and receives the result one time. In a large tree, a busy node sends twice as many bytes. The network is also only two steps away.

The work moves from the network to NVLink. That is why the combination with NVLS is useful: the switch decreases the NVLink bytes from 1.75 to 1.125 times the size.

### Compare the link use {#allreduce-compare-the-link-use}

These values are for a large AllReduce on 16 HGX H100 nodes. The bytes are parts of the message size, for one GPU and one NIC:

| Algorithm | NVLink | NIC | Network steps | Links permit | Model |
| --- | --- | --- | --- | --- | --- |
| **Ring** | 1.74 | 0.25 | 30 | 194 GB/s | 194 GB/s |
| **Tree** | 1.75 | 0.25 | 8 | 192 GB/s | 122 GB/s |
| **NVLSTree** | 1.125 | 0.25 | 8 | 192 GB/s | 183 GB/s |
| **CollNet Direct** | 1.75 | 0.125 | 2 | 212 GB/s | Not calculated |
| **NVLS with CollNet** | 1.125 | 0.125 | 2 | 330 GB/s | Not calculated |

**With a slow network**, the NIC sets the time of a ring, a tree, and NVLSTree. Assume that 8 GPUs share one NIC that uses TCP at 100 Gbit/s. The node can send 12.5 GB/s, and a ring sends 1.98 times the size from each node.

The result is 6.3 GB/s, which is 31 times less than with one RDMA NIC for each GPU. NVLink has almost no effect then.

## AllGather on many nodes {#allgather}

Each GPU starts with one block and ends with the blocks of all GPUs. The general algorithm is the {% include nccl-internals-link.html part=2 anchor="allgather" text="ring of part 2" %}. With symmetric windows, NCCL has a hierarchical kernel.

### Rail ring: symmetric kernel for many nodes {#ag-rail}

With symmetric windows and GPU-initiated networking (GIN), one kernel does the network and the node together.

<div class="gn">
<figure class="fig an" data-an="agRail">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Rail ring AllGather on 3 nodes with 2 GPUs each." role="img" viewBox="0 0 860 316">
</svg></div>
<figcaption><b><code>AllGather_RailRing_LsaSTMC</code>: a ring between the nodes, and multicast in each node.</b> A rail connects the GPUs that have the same local number.</figcaption>
</figure>
</div>

One warp controls the network ring. If the NIC supports it, the GPU starts the network writes itself, with no CPU proxy. The other warps multicast each block in the node when it arrives.

<div class="gn">
<figure class="fig lkf" id="lkAgRail">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use of the normal ring on 16 H100 nodes, and of the rail ring on 16 H100 and 16 B200 nodes." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>Both links are almost equally busy on H100.</b> The model values are only for the general ring, because the rail ring is not in that table.</figcaption>
</figure>
</div>

**How it uses the links.** Each GPU has its own network ring on its own rail. It sends 15 blocks through its NIC: its own block and the blocks that arrived. NVLink gives each of them to the other 7 GPUs with one multicast store.

The normal ring has 127 steps, and the rail ring has only 15. The network and NVLink work at the same time: while one warp sends 1 MiB chunks, the other warps multicast the chunks that arrived.

**With TCP**, NCCL needs GDRCopy for this kernel, and a CPU thread copies the data. Without it, the symmetric family is not available on many nodes, and the general ring does the call.

> **Caution.** For AllGather on two or more nodes, this is the only symmetric kernel in the default configuration. Thus it gets all sizes when both buffers are symmetric. The cost table has no influence on this decision.
{: .prompt-warning }

### An error in the time units that does no harm {#allgather-an-error-in-the-time-units-that-does-no-harm}

In NCCL 2.32.7, the cost of this kernel is calculated in seconds, but the code stores it in a variable for µs. The log can thus show a very small time, such as 0.0002. The ReduceScatter branch in the same file multiplies by 10⁶, and this branch does not. The selection does not change, because there is no other candidate in the table.

## ReduceScatter on many nodes {#reducescatter}

Each GPU starts with a full vector and ends with its own block of the sum. A ReduceScatter can decrease the network bytes very much, because the sum of a node is as small as the block of one GPU.

### Rail all-to-all: symmetric kernel for many nodes {#rs-rail}

<div class="gn">
<figure class="fig an" data-an="rsRail">
<div class="ahead"><p class="acap"> </p><span aria-hidden="true" class="abar"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Rail all-to-all ReduceScatter on 3 nodes with 2 GPUs each." role="img" viewBox="0 0 860 316">
</svg></div>
<figcaption><b><code>ReduceScatter_RailA2A</code>: add in the node first, then send directly to the destination.</b> Orange cells are partial sums, and blue cells are complete.</figcaption>
</figure>
</div>

The kernel has two stages, and they run as a pipeline with chunks of 128 KiB. In stage 0, each GPU makes the node sum of the blocks that other nodes need. Then it writes these sums into an inbox on the destination GPU. In stage 1, it makes the node sum of its own block and adds the data from its inbox.

<div class="gn">
<figure class="fig lkf" id="lkRsRail">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Link use on 16 H100 nodes of an exchange without a node sum, of RailA2A_LsaLD, and of RailA2A_LsaLDMC." role="img" viewBox="0 0 860 174">
</svg></div>
<figcaption><b>The sum in the node removes 7 of 8 parts of the network work.</b> The first case is an example and not a kernel of NCCL. All three use 16 HGX H100 nodes.</figcaption>
</figure>
</div>

**How it uses the links.** Without a node sum, each GPU sends a separate contribution to 120 GPUs in other nodes. The NIC has almost all the work, and NVLink waits.

With a node sum, each GPU first collects the data of its node on NVLink. It then sends only 15 sums, one to each node on its rail. The fast link does more work, and the slow link does 8 times less.

Both versions send the same bytes on the network. They differ only in the node, and the cost table selects between them:

- **`LsaLD`** loads from each local GPU and adds in the kernel. This reads many more bytes.
- **`LsaLDMC`** lets the switch add. On Blackwell, the model gives the `LsaLD` version a large penalty for each CTA, so `LsaLDMC` wins when it is available.

**With TCP**, the rule is the same as for the rail ring of AllGather: the kernel is available only with GDRCopy.

## Four real implementations {#four-real-implementations}

The next figure shows the order of work for each implementation. Each row is one resource. Each number is a chunk. Select an implementation.

<div class="gn">
<figure class="fig" id="lane">
<div aria-label="Select" id="laneB" role="group"></div>
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. A time chart with rows for the NVLink, the GPU kernel, the control path, and the NIC. Chunks move through the rows." role="img" viewBox="0 0 860 356">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pf" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Control.</b> A command, a signal, or a counter.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pc" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Compute.</b> The GPU adds or copies local data.</span></div></div>
<figcaption>The order of work. The lengths are examples, so do not compare the total times. Compare who does the control work, and what operates in parallel.</figcaption>
</figure>
</div>

### A. NCCL NVLSTree with the CPU proxy {#i-nvls}

This is the usual AllReduce between nodes on NVSwitch systems. The switch reduces the data inside the node. A tree connects the nodes, and the CPU proxy moves the data between them. [The NCCL article](#ar-nvlstree) shows the tree.

- **Up:** the switch adds the data of the node and gives the result to one GPU, the head of the channel.
- **Handoff:** the head writes to a slot and advances the tail. The proxy sees it and posts the send.
- **Across:** the proxy of the next node flushes and advances the tail. The kernel there adds its own node sum.
- **Down:** the final result returns through the tree. Each head gives it to the switch, and the switch copies it to all GPUs.
- **Rails:** different channels have different heads. Thus all GPUs and all NICs work.

With UCCL-Tran, this algorithm does not change. Only the last part of the control path changes: the proxy calls the UCCL engine, and the chunk uses many paths.

### B. NCCL rail kernels with GIN {#i-rail}

These kernels contain the two tiers in one kernel, with no CPU proxy in the algorithm. One warp of each CTA operates the network. The other warps operate NVLink. [RA](#src-RA-e){: .cite} [RR](#src-RR-e){: .cite}

- **ReduceScatter, stage 0:** the worker warps read the same block from all GPUs of the node and add them. They write the result to an outbox. The network warp sends it to the rail peer that owns the block.
- **ReduceScatter, stage 1:** the worker warps reduce their own block. Then the network warp waits for the signals, and the workers add the data from the inbox.
- **AllGather:** the network warp runs a ring on the rail. When a chunk of 1 MiB arrives, the network warp sends it to the next node. At the same time, the other warps copy it to the node with multicast.

Look at the AllGather. One signal of the NIC starts two actions: the next network hop, and the NVLink multicast. No CPU thread is between them. This is the best example of the value of IBGDA in a collective.

Put the two together, and you have a hierarchical AllReduce: `RailA2A`, then `RailRing`. NCCL does not have this combination in one kernel. Your program can call the two collectives one after the other.

### C. NCCL copy engines with the RMA proxy {#i-ce}

The AllGather uses a direct exchange on the rail. One operation in the stream starts the puts to all other nodes. For each chunk, the stream waits for its signal. Then the copy engine sends the chunk to the other GPUs of the node. A ring is also there, but it is off by default.

### D. An MSCCL++ plan {#i-ms}

The AllReduce plan for several nodes has the same three phases. It is for small messages, so it accepts more bytes to get fewer steps. [MA](#src-MA-e){: .cite}

**The plan of MSCCL++, shortened from allreduce_multi_nodes.py**

```python
# 1. Up: send each slice to its owner in the node, as packets over NVLink.
mem[peer, me].put_packets(scratch[peer][...], input[slice_of(peer)], tb_group=...)
rank.reduce(input[my_slice], [scratch[me][...] for each local peer], packet=True)

# 2. Across: send my node sum to the same local rank on each other node.
port[me, remote].put_packets(scratch[remote][...], scratch[me][...], tb=0)
rank.reduce(input[my_slice], [scratch[me][...] for each remote node], packet=True)

# 3. Down: send the final slice to all GPUs in the node.
mem[peer, me].read_put_packets(scratch[peer][...], scratch[me][...], tb_group=...)
```

- **Packets on the two tiers.** Half of each packet is data, and the other half has a flag. The receiver polls the packets, so the network step needs no separate signal and no flush.
- **One network step.** Each GPU sends its full slice to all other nodes. A tree or a ring needs more steps.
- **More bytes.** For 4 nodes, each NIC sends 6 times the slice. The minimum is 1.5 times the slice. For small messages, this is a good exchange.
- **Engine.** The plan uses port channels with the host backend, so a CPU thread posts the put.

### The same idea for AlltoAll and experts {#i-a2a}

An AlltoAll cannot reduce, but it can still use two tiers. In MSCCL++, the hierarchical dispatch for experts sends a token one time to a **gateway** GPU in the remote domain. The gateway copies it through NVLink to all GPUs there that need it. The network part uses the device backend.

NCCL has a similar idea, PXN. A GPU gives its data through NVLink to the GPU that is near the correct NIC. {% include nccl-internals-link.html part=2 anchor="aa-pxn" text="The NCCL article" %} explains PXN. UCCL-EP and DeepEP also use NVLink inside the domain and the network only between domains.

### Side by side {#hier-side-by-side}

|  | A. NVLSTree | B. Rail kernels | C. Copy engines | D. MSCCL++ plan |
| --- | --- | --- | --- | --- |
| **Collective** | AllReduce | ReduceScatter, AllGather | AllGather, AlltoAll | AllReduce, or your own |
| **Up** | Switch adds | Warps read and add, or the switch adds | None | Packets to the owner, then add |
| **Across** | Tree | Direct exchange (RS), ring (AG) | Direct exchange | Direct exchange |
| **Down** | Switch multicast | Switch multicast | Copy engine, unicast or multicast | Packets to each peer |
| **Engine** | CPU proxy, with any plugin | GIN, direct or proxy | RMA proxy | Port channel, host |
| **NIC → GPU** | Flush and tail | Strong signal | Strong signal, stream waits | Flag in each packet |
| **Best for** | General use | Large messages in windows | Free compute units | Small messages |

### Calculate the time of each tier {#calc}

Use this model to see which tier sets the time of a large AllReduce. It is a simple calculation. The model of NCCL is more complex. Change the values to agree with your system.

<div class="gn">
<div class="stepper" id="hc">
<div class="srow"><span class="lbl">Message size</span><input aria-label="Message size" id="hS" max="33" min="16" type="range" value="28"/><span class="mono" id="hSv"></span></div>
<div class="srow"><span class="lbl">Nodes (N)</span><input aria-label="Nodes" id="hN" max="9" min="1" type="range" value="3"/><span class="mono" id="hNv"></span></div>
<div class="srow"><span class="lbl">GPUs in a node (g)</span><span id="hG"></span></div>
<div class="srow"><span class="lbl">NVLink, one direction</span><input aria-label="NVLink bandwidth" id="hU" max="900" min="50" step="10" type="range" value="360"/><span class="mono" id="hUv"></span></div>
<div class="srow"><span class="lbl">NIC of one GPU</span><span id="hB"></span></div>
<div class="srow"><span class="lbl">Work inside the node</span><span id="hM"></span></div>
<div class="srow"><span class="lbl">Chunk for the network</span><span id="hC"></span></div>
<div class="srow"><span class="lbl">Time of one handoff</span><input aria-label="Handoff time" id="hL" max="20" min="1" step="0.5" type="range" value="4"/><span class="mono" id="hLv"></span></div>
<div id="hBars"></div>
<div class="out3" id="hOut"></div><p class="simout" id="hTxt"></p></div>
</div>

The formulas are short. S is the message size, and all values are for one GPU and one direction:

| Part | Bytes | Reason |
| --- | --- | --- |
| NVLink, GPU to GPU | 2 × S × (g − 1) / g | ReduceScatter and AllGather in the node |
| NVLink, with the switch | S + S / g | The GPU sends S for the sum, and sends its slice one time for multicast |
| Network | 2 × (S / g) × (N − 1) / N | ReduceScatter and AllGather on the rail |
| Time without a pipeline | NVLink time + network time | The links take turns |
| Time with a pipeline | The larger of the two, plus the time of the first chunk | The links operate together |

Try 2 nodes with GPU-to-GPU work in the node and 400 Gb/s NICs. NVLink is the slower tier here. This is a surprise for many people. Then select the switch and 4 or more nodes. Now the network sets the time.

## Puzzles {#puzzles}

Some puzzles need a calculation. Use paper. Each answer has an explanation, and your browser keeps your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

All facts about NCCL come from its source code, version 2.32.7 (tag `v2.32.7-1`, commit `351f33fd`). Other versions have different constants and different limits.


**How the tables were made.** The files of NCCL for tuning and topology search were compiled without changes. A small test program described each system: its GPUs, links, NICs, and ranks. Then it called `ncclTopoCompute`, `ncclTuningInit`, and `ncclTuningCompute`. For the P2P tables, it used the channel functions and the round schedule of NCCL. It used Intel CPUs for HGX and Arm CPUs for GB200, with no CollNet, no tuner plugin, and no extra buffer registration. The HGX H100 and HGX B200 systems have 400 Gb/s NICs, and the HGX B300 system has 800 Gb/s NICs.


**How the animations were checked.** Each animation is a schedule on a small model of the buffers. A test made sure that each GPU ends with the correct blocks, and that no contribution is counted two times. The trees come from the tree function of NCCL, and the PAT hops agree with its step generator.


The facts come from source code: NCCL 2.32.7 (tag `v2.32.7-1`), MSCCL++ 0.9.0 (commit `89910fa`, 2026-12-18), and UCCL (commit `0ac872f`, 2026-12-19). Other versions are different, because the three projects change quickly.


The text about the network engines has no new measurements. The times in its figures and in the calculator are examples or calculations. Where the text gives a measured value, it names the source.

- **\[Selection\]** [enqueue/enqueue.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/enqueue/enqueue.cc), [scheduler/symmetric_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/symmetric_sched.cc), [tuning/tuning.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tuning.cc)
- **\[Cost model\]** [tuning/cost_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/cost_model.cc), [ring.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ring.cc), [tree.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/tree.cc), [nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/nvls.cc), [pat.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/pat.cc), [collnet.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/collnet.cc)
- **\[Symmetric model\]** [tuning/sym_model](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/tuning/sym_model), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc)
- **\[Kernels\]** [device](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/device): one file for each collective, sendrecv.h, all_gather_v.h, and the symmetric directory
- **\[Measurements\]** [Crusoe Cloud: Validating InfiniBand performance](https://docs.crusoe.ai/networking/infiniband/validating-infiniband-performance), [Microsoft Azure HPC blog, June 2025](https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/-/4427238)
- **\[Multicast\]** [transport/nvls.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/nvls.cc), [sym_kernels.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/sym_kernels.cc), [tuning/ce_model.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/tuning/ce_model.cc), [device/reduce_kernel.h](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/device/reduce_kernel.h)
- **\[Transports\]** [transport.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport.cc), [plugin/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/net.cc), [transport/net.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net.cc), [transport/net_socket.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_socket.cc), [plugin/gin.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/plugin/gin.cc), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc)
- **\[P2P and copy engines\]** [init.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/init.cc) (round schedule), [graph/paths.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/paths.cc) (channels), [scheduler/allgatherv_sched.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/scheduler/allgatherv_sched.cc), [ce_coll.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/ce_coll.cc)
- **\[Topology\]** [graph/search.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/search.cc), [graph/connect.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/connect.cc), [graph/trees.cc](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/graph/trees.cc)
- {:#src-RA-e} **\[RA\]** NCCL rail ReduceScatter: [reduce_scatter_gin.cuh](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/device/symmetric/reduce_scatter_gin.cuh)
- {:#src-RR-e} **\[RR\]** NCCL rail AllGather: [all_gather_gin.cuh](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/device/symmetric/all_gather_gin.cuh)
- {:#src-MA-e} **\[MA\]** MSCCL++ plans for several nodes: [allreduce_multi_nodes.py](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/python/mscclpp/default_algos/allreduce_multi_nodes.py), [default plans](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/python/mscclpp/__main__.py), [hierarchical dispatch](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/src/ext/ep/dispatch/hierarchical_dispatch.cu)

<script src="{{ '/assets/js/nccl-internals-8-hierarchical-collectives.js' | relative_url }}"></script>
