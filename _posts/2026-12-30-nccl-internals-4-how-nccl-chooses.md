---
title: "NCCL Internals: Algorithm Selection"
description: >-
  The cost model, constants, and corrections that NCCL uses to select an algorithm
date: 2026-12-30 08:00:00 -0500
categories: [Blog]
tags: [NCCL, GPU, Performance]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=4 %}

For each call, NCCL has many candidates: several algorithms, three protocols, and different numbers of channels. It selects one of them in a few steps, and the main step is a **cost model**. The model calculates a time for each candidate, and the candidate with the lowest time wins.

If you know this model, you can predict which kernel runs. You can also find the cause when a collective is slow, and change the selection for a test.

This article follows the decision from start to finish. It shows the steps, the constants, and the corrections. An explorer contains the output of the real NCCL tuning code for several systems. Then the article follows one AllReduce of 64 MiB from the call to the last copy, and compares the model with published measurements. The formula itself is in {% include nccl-internals-link.html part=1 anchor="cost" text="part 1" %}.

## How NCCL selects a kernel {#select}

NCCL 2.32 has four families of data movers. They have different rules, and NCCL does not compare all of them in one table.

| Family | What moves the data | When it is a candidate |
| --- | --- | --- |
| **General kernels** | A GPU kernel that uses staging buffers and the connections of a ring, a tree, or NVLS | Always. This is the family that `NCCL_ALGO` controls. |
| **Symmetric kernels** | A GPU kernel that loads and stores directly in the user buffers of other GPUs | The user registered the buffers as symmetric windows. |
| **Copy engines (CE)** | The DMA engines of the GPU, with no kernel | Symmetric windows, and the user asks for it. For a large AllGather on Blackwell it is automatic. |
| **Point-to-point (P2P) engine** | One GPU kernel that does many sends and receives | AlltoAll, Gather, Scatter, and `ncclSend` / `ncclRecv` |

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Selection flow. A call goes first to the copy engine check. AlltoAll, Gather, and Scatter then go to the point-to-point engine. The other collectives go to the symmetric kernel table, then to the general kernel table, and then to channel selection." role="img" viewBox="0 0 960 420">
<rect class="bx2" height="60" rx="6" width="150" x="20" y="30"/>
<text class="tb" x="32" y="55">Collective call</text>
<text class="ti" x="32" y="74">func, count, buffers</text>
<rect class="bx" height="60" rx="6" width="190" x="230" y="30"/>
<text class="tb" x="242" y="55">Copy engine rule?</text>
<text class="ti" x="242" y="74">a rule, not a cost</text>
<rect class="bx" height="60" rx="6" width="200" x="480" y="30"/>
<text class="tb" x="492" y="55">Symmetric kernel?</text>
<text class="ti" x="492" y="74">windows and valid kernel</text>
<rect class="bx" height="60" rx="6" width="200" x="740" y="30"/>
<text class="tb" x="752" y="55">General kernels</text>
<text class="ti" x="752" y="74">group calls of similar size</text>
<line class="e" marker-end="url(#ar)" x1="170" x2="228" y1="60" y2="60"/>
<line class="e" marker-end="url(#ar)" x1="420" x2="478" y1="60" y2="60"/>
<line class="e" marker-end="url(#ar)" x1="680" x2="738" y1="60" y2="60"/>
<text class="ts" x="440" y="50">no</text>
<text class="ts" x="700" y="50">no</text>
<line class="e d" marker-end="url(#ard)" x1="325" x2="325" y1="90" y2="138"/>
<text class="ts" x="333" y="118">yes</text>
<line class="e a" marker-end="url(#ara)" x1="580" x2="580" y1="90" y2="138"/>
<text class="ts" x="588" y="118">yes</text>
<line class="e c" marker-end="url(#arc)" x1="840" x2="840" y1="90" y2="138"/>
<rect class="dst" height="66" rx="6" width="190" x="230" y="140"/>
<text class="tb td" x="242" y="165">DMA copies</text>
<text class="ti" x="242" y="184">no GPU kernel</text>
<rect class="acc" height="66" rx="6" width="200" x="480" y="140"/>
<text class="tb ta" x="492" y="165">Symmetric cost table</text>
<text class="ti" x="492" y="184">best kernel and CTA count</text>
<rect class="cl" height="66" rx="6" width="200" x="740" y="140"/>
<text class="tb tc" x="752" y="165">General cost table</text>
<text class="ti" x="752" y="184">7 algorithms × 3 protocols</text>
<line class="e c" marker-end="url(#arc)" x1="840" x2="840" y1="206" y2="244"/>
<line class="e a" x1="580" x2="580" y1="206" y2="276"/>
<line class="e a" marker-end="url(#ara)" x1="580" x2="458" y1="276" y2="276"/>
<rect class="bx" height="60" rx="6" width="200" x="740" y="246"/>
<text class="tb" x="752" y="271">Channels and warps</text>
<text class="ti" x="752" y="290">fewer for small messages</text>
<rect class="bx2" height="60" rx="6" width="226" x="230" y="246"/>
<text class="tb" x="242" y="271">Launch the kernel</text>
<text class="ti" x="242" y="290">one CTA for each channel</text>
<path class="e c" d="M740,294 L458,294" marker-end="url(#arc)"/>
<path class="e" d="M440,60 L448,60 L448,232 L200,232 L200,366 L228,366" marker-end="url(#ar)" style="stroke-dasharray:5 4"/>
<text class="ts" x="212" y="336">AlltoAll, Gather, Scatter: no cost table</text>
<rect class="bx" height="60" rx="6" width="290" x="230" y="344"/>
<text class="tb" x="242" y="369">P2P engine</text>
<text class="ti" x="242" y="388">fixed rules for protocol and channels</text>
</svg></div>
<figcaption><b>NCCL asks its questions in a fixed order.</b> A symmetric kernel is not compared with a general kernel. The first family that can do the call gets it. AlltoAll, Gather, and Scatter leave this path early.</figcaption>
</figure>
</div>

1. **Remove the simple cases.** A call with count 0 does nothing. A communicator with one rank does a local copy.
2. **Check the copy engines.** If the policy is `NCCL_CTA_POLICY_ZERO` and the copy engines can do the call, NCCL uses them. On Blackwell, a large symmetric AllGather also goes here.
3. **Send three collectives to the P2P engine.** AlltoAll, Gather, and Scatter become a list of sends and receives. The next steps do not apply to them.
4. **Try the symmetric kernels.** NCCL calculates a time for each symmetric kernel that is valid. The kernel with the lowest cost gets the call.
5. **Use the general kernels for the rest.** NCCL first groups calls of the same type if their sizes are within a factor of 4. Then it makes one selection for the group.
6. **Fill the cost table.** The model gives a time to each pair of algorithm and protocol. A tuner plugin can then change these times. The lowest time wins.
7. **Select the channels.** A small message gets fewer channels and fewer threads.

> **Note.** All times come from formulas with fixed constants. NCCL makes no measurement of your system while it runs. NVIDIA fitted the constants on its own systems, and the topology search supplies the link speeds.
{: .prompt-info }

> **Caution.** A symmetric LL kernel has one more condition. If only one of the two buffers is in a symmetric window, NCCL also checks the general table. If the best general kernel does not use LL, the general kernel gets the call.
{: .prompt-warning }

## Constants and corrections {#cost}

{% include nccl-internals-link.html part=1 anchor="cost" text="Part 1" %} gives the formula: the time is the latency plus the bytes divided by the bandwidth. This section gives the constants in that formula, and the corrections that NCCL adds.

### Where the constants come from {#cost-where-the-constants-come-from}

| Constant | Hopper | Blackwell | Meaning |
| --- | --- | --- | --- |
| LL limit, one node | 141 GB/s | 282 GB/s | Maximum total LL bandwidth |
| LL limit, 2 nodes / more nodes | 39 / 20.4 GB/s | The same | For Intel and Arm hosts. With AMD hosts, the limits are 22.5 and 19 GB/s. The GPU type has no effect. |
| LL128 limit for each ring channel | 36.7 GB/s | 40 GB/s | The speed at which one CTA can do LL128 |
| NVLS efficiency | 0.85 | 0.74 | The part of the link speed that NVLS gets |
| NVLink, for each link | 20.6 GB/s | 40.1 GB/s | Used by the topology search. Each GPU has 18 links. |
| Ring network step, LL / LL128 / Simple | 2.7 / 4.0 / 14.0 µs | The same | Time for one step on the network |
| Tree network step, LL / LL128 / Simple | 5.0 / 8.5 / 14.0 µs | The same | Time for one level on the network |

### Corrections for real behavior {#cost-corrections-for-real-behavior}

A straight line does not fit all sizes. The model adds these corrections:

- **Tree dip.** A tree does not get its full bandwidth at medium sizes. A table with 24 entries decreases the bandwidth, down to a factor of 0.4 for LL and 0.5 for Simple.
- **Ring plateau.** For Ring / Simple, the latency increases by a factor of 1.4 when each rank and channel has 64 bytes or more. This applies to AllReduce on many nodes. A similar rule applies to one Blackwell node.
- **LL128 rules.** If the path cannot keep a 128-byte line in one piece, NCCL removes LL128 from the table.
- **FP8 data.** For FP8 reductions on more than 8 ranks, the model multiplies the Ring time by 1024. Many small additions in FP8 lose precision, so NCCL avoids the ring.

> **Note.** Rubin GPUs use a different model for the general kernels. It simulates how chunks move through the steps of a pipeline. The numbers in this series are for Hopper and Blackwell.
{: .prompt-info }

> **Caution.** The model does not know that TCP has a high latency. The internal plugins for RDMA and TCP both report a latency of 0. The model sees only the link speed. For small messages on TCP, the prediction is thus much too low.
{: .prompt-warning }

## Watch the winner change with the size {#explore}

This tool shows the result of the real NCCL code. The tuning code and the topology search of NCCL 2.32.7 ran on descriptions of these systems, for five collectives and 25 message sizes. The times are what NCCL predicts when it makes its decision. The section [Model and measurements](#measured) compares them with real results.

<div class="gn">
<figure class="fig viz mx" id="mx">
<div class="mctl"><label>System <select id="mxY"></select></label><span id="mxF"></span><span id="mxP"></span><button class="chip pbtn" type="button">Pause</button></div>
<div class="vt" id="mxN"></div>
<div class="vs">Predicted time for each candidate. Both axes are logarithmic. The band below shows the kernel that NCCL selects.</div>
<div class="leg" id="mxL"></div>
<div class="scroll">
<svg aria-label="Line chart of the predicted time of each candidate against the message size" id="mxS" role="img" viewBox="0 0 860 300">
</svg>
<svg aria-label="Band of the selected kernel for each message size" id="mxB" role="img" viewBox="0 0 860 34">
</svg></div>
<div class="msz"><label for="mxZ">Message size</label><input id="mxZ" max="24" min="0" type="range" value="16"/><b id="mxV"></b><span id="mxW"></span></div>
<div id="mxR"></div>
<details><summary>Show the selection as a table</summary>
<div class="tbl"><table id="mxT"></table></div></details>
<figcaption><b>The bars show the speed of each candidate compared with the fastest one at this size.</b> Click the chart or move the slider to select a size. This stops the sweep.</figcaption>
</figure>
</div>

AlltoAll, Gather, and Scatter are not in this tool, because NCCL has no cost table for them. Try these four experiments:

- **HGX H100, 1 node, AllReduce.** Find the size where NVLS gets better than Ring / LL. Compare it with the 1.1 MiB that you calculated.
- **HGX H100, AllReduce, from 1 node to 16 nodes.** Ring / LL is the best small kernel on one node. On 16 nodes, its latency is 312 µs, and Tree / LL needs only 55 µs.
- **GB200 NVL72, AllReduce.** With 72 GPUs, a ring needs 142 steps. NVLS has no steps that grow with *N*, so it wins at all sizes.
- **Broadcast, HGX H100, from 1 node to 2 nodes.** On one node, LL128 never wins. On two nodes, it wins from 2 MiB to 128 MiB. The Broadcast section gives the reason.

## Small, medium, and large on real systems {#map}

These tables show the selection of NCCL 2.32.7 for default settings. Sizes are total message sizes. The test used powers of 2, so each limit is between two values.

### General kernels {#map-general-kernels}

<table><thead>
<tr><th>System</th><th>Collective</th><th>Small</th><th>Medium</th><th>Large</th></tr></thead><tbody>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">AllReduce</td><td class="wrap"><code>Ring / LL</code> to 1 MiB</td><td class="wrap">—</td><td class="wrap"><code>NVLS / Simple</code> from 2 MiB</td></tr>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 4 MiB</td><td class="wrap"><code>Ring / LL128</code> 8 MiB to 16 MiB</td><td class="wrap"><code>Ring / Simple</code> from 32 MiB</td></tr>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 1 MiB</td><td class="wrap">—</td><td class="wrap"><code>Ring / Simple</code> from 2 MiB</td></tr>
<tr><td class="wrap">HGX H100, 2 nodes</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 128 KiB</td><td class="wrap"><code>Tree / LL128</code> 256 KiB to 1 MiB</td><td class="wrap"><code>NVLSTree / Simple</code> from 2 MiB</td></tr>
<tr><td class="wrap">HGX H100, 2 nodes</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 512 KiB</td><td class="wrap"><code>Ring / LL128</code> 1 MiB to 32 MiB</td><td class="wrap"><code>Ring / Simple</code> from 64 MiB</td></tr>
<tr><td class="wrap">HGX H100, 2 nodes</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 1 MiB</td><td class="wrap"><code>Ring / LL128</code> 2 MiB to 128 MiB</td><td class="wrap"><code>Ring / Simple</code> from 256 MiB</td></tr>
<tr><td class="wrap">HGX H100, 16 nodes</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 128 KiB</td><td class="wrap"><code>Tree / LL128</code> 256 KiB to 8 MiB<br/><code>NVLSTree / Simple</code> 16 MiB to 4 GiB</td><td class="wrap"><code>Ring / Simple</code> from 8 GiB</td></tr>
<tr><td class="wrap">HGX H100, 16 nodes</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 256 MiB</td><td class="wrap"><code>Ring / Simple</code> from 512 MiB</td></tr>
<tr><td class="wrap">HGX H100, 16 nodes</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 1 GiB</td><td class="wrap"><code>Ring / Simple</code> from 2 GiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">AllReduce</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap">—</td><td class="wrap"><code>NVLS / Simple</code> from 4 MiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 8 MiB</td><td class="wrap"><code>Ring / LL128</code> 16 MiB to 64 MiB</td><td class="wrap"><code>Ring / Simple</code> from 128 MiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap">—</td><td class="wrap"><code>Ring / Simple</code> from 4 MiB</td></tr>
<tr><td class="wrap">HGX B200, 2 nodes</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 128 KiB</td><td class="wrap"><code>Tree / LL128</code> 256 KiB to 2 MiB</td><td class="wrap"><code>NVLSTree / Simple</code> from 4 MiB</td></tr>
<tr><td class="wrap">HGX B200, 2 nodes</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 512 KiB</td><td class="wrap"><code>Ring / LL128</code> 1 MiB to 32 MiB</td><td class="wrap"><code>Ring / Simple</code> from 64 MiB</td></tr>
<tr><td class="wrap">HGX B200, 2 nodes</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 1 MiB</td><td class="wrap"><code>Ring / LL128</code> 2 MiB to 256 MiB</td><td class="wrap"><code>Ring / Simple</code> from 512 MiB</td></tr>
<tr><td class="wrap">HGX B200, 16 nodes</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 128 KiB</td><td class="wrap"><code>Tree / LL128</code> 256 KiB to 8 MiB</td><td class="wrap"><code>NVLSTree / Simple</code> from 16 MiB</td></tr>
<tr><td class="wrap">HGX B200, 16 nodes</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 512 MiB</td><td class="wrap"><code>Ring / Simple</code> from 1 GiB</td></tr>
<tr><td class="wrap">HGX B200, 16 nodes</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 2 GiB</td><td class="wrap"><code>Ring / Simple</code> from 4 GiB</td></tr>
<tr><td class="wrap">HGX B300, 16 nodes</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 128 KiB</td><td class="wrap"><code>Tree / LL128</code> 256 KiB to 16 MiB<br/><code>NVLSTree / Simple</code> 32 MiB to 2 GiB</td><td class="wrap"><code>Ring / Simple</code> from 4 GiB</td></tr>
<tr><td class="wrap">HGX B300, 16 nodes</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 1 GiB</td><td class="wrap"><code>Ring / Simple</code> from 2 GiB</td></tr>
<tr><td class="wrap">HGX B300, 16 nodes</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 2 MiB</td><td class="wrap"><code>Ring / LL128</code> 4 MiB to 4 GiB</td><td class="wrap"><code>Ring / Simple</code> from 8 GiB</td></tr>
<tr><td class="wrap">GB200 NVL72, 1 rack</td><td class="wrap">AllReduce</td><td class="wrap" colspan="3"><code>NVLS / Simple</code> at all sizes</td></tr>
<tr><td class="wrap">GB200 NVL72, 1 rack</td><td class="wrap">AllGather, ReduceScatter, Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 32 MiB</td><td class="wrap"><code>Ring / LL128</code> 64 MiB to 512 MiB</td><td class="wrap"><code>Ring / Simple</code> from 1 GiB</td></tr>
<tr><td class="wrap">B200, 16 nodes, 1 GPU each</td><td class="wrap">AllReduce</td><td class="wrap"><code>Tree / LL</code> to 64 KiB</td><td class="wrap"><code>Tree / LL128</code> 128 KiB to 4 MiB<br/><code>Ring / LL128</code> 8 MiB to 64 MiB</td><td class="wrap"><code>Ring / Simple</code> from 128 MiB</td></tr>
<tr><td class="wrap">B200, 16 nodes, 1 GPU each</td><td class="wrap">AllGather, ReduceScatter</td><td class="wrap"><code>PAT / Simple</code> to 8 MiB</td><td class="wrap"><code>Ring / LL128</code> 16 MiB to 32 MiB</td><td class="wrap"><code>Ring / Simple</code> from 64 MiB</td></tr>
<tr><td class="wrap">B200, 16 nodes, 1 GPU each</td><td class="wrap">Broadcast, Reduce</td><td class="wrap"><code>Ring / LL</code> to 256 KiB</td><td class="wrap"><code>Ring / LL128</code> 512 KiB to 2 MiB</td><td class="wrap"><code>Ring / Simple</code> from 4 MiB</td></tr>
</tbody>
</table>

### Symmetric kernels, one NVLink domain {#map-symmetric-kernels-one-nvlink-domain}

<table><thead>
<tr><th>System</th><th>Collective</th><th>Small</th><th>Large</th></tr></thead><tbody>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">AllReduce</td><td class="wrap"><code>AGxLLMC_R</code> to 16 KiB</td><td class="wrap"><code>RSxLDMC_AGxSTMC</code> from 32 KiB</td></tr>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">AllGather</td><td class="wrap"><code>LLMC</code> to 64 KiB</td><td class="wrap"><code>STMC</code> from 128 KiB</td></tr>
<tr><td class="wrap">HGX H100, 1 node</td><td class="wrap">ReduceScatter</td><td class="wrap"><code>LL</code> to 64 KiB</td><td class="wrap"><code>LDMC</code> from 128 KiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">AllReduce</td><td class="wrap"><code>AGxLLMC_R</code> to 32 KiB</td><td class="wrap"><code>RSxLDMC_AGxSTMC</code> from 64 KiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">AllGather</td><td class="wrap"><code>LL</code> to 2 KiB<br/><code>LLMC</code> 4 KiB to 16 KiB</td><td class="wrap"><code>TmaSTMC</code> from 32 KiB</td></tr>
<tr><td class="wrap">HGX B200, 1 node</td><td class="wrap">ReduceScatter</td><td class="wrap"><code>LL</code> to 64 KiB</td><td class="wrap"><code>LDMC</code> from 128 KiB</td></tr>
<tr><td class="wrap">GB200 NVL72, 1 rack</td><td class="wrap">AllReduce</td><td class="wrap"><code>AGxLLMC_R</code> to 4 KiB</td><td class="wrap"><code>RSxLDMC_AGxSTMC</code> from 8 KiB</td></tr>
<tr><td class="wrap">GB200 NVL72, 1 rack</td><td class="wrap">AllGather</td><td class="wrap" colspan="2"><code>STMC</code> at all sizes</td></tr>
<tr><td class="wrap">GB200 NVL72, 1 rack</td><td class="wrap">ReduceScatter</td><td class="wrap"><code>LL</code> to 64 KiB</td><td class="wrap"><code>LDMC</code> from 128 KiB</td></tr>
</tbody>
</table>

### What to remember {#map-what-to-remember}

- **One node, AllReduce:** Ring / LL, then NVLS. The steps of a short ring are cheap.
- **Many nodes, AllReduce:** Tree / LL, then Tree / LL128, then NVLSTree. The network steps set the time, so a tree is better than a ring.
- **AllGather and ReduceScatter:** a ring at almost all sizes, with LL, LL128, and Simple in this order. With one GPU in each node, PAT replaces the ring for small and medium messages.
- **Broadcast and Reduce:** always a ring that is used as a chain. Only the protocol changes.
- **AlltoAll, Gather, Scatter:** no table. LL for small blocks on NVLink, and Simple for all other cases.
- **Symmetric windows:** LL for small messages and multicast for large messages.
- **Very large messages:** the latency is not important, so the kernel with the highest bandwidth wins.

## One message from start to finish {#walk}

This section follows one call through all the parts that this series has explained so far. The call is an AllReduce of 64 MiB of FP32 data with the sum operation. It runs on two HGX H100 nodes with 16 GPUs, and the buffers are normal.

<div class="gn">
<figure class="fig" id="walkFig">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation in ten steps. The CPU selects a kernel and launches it. Then one chunk moves through the NVLink switch of node 0 and the network to the root in node 1. The result goes back to all GPUs." role="img" viewBox="0 0 860 372">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" style="width:24px" viewBox="0 0 24 28">
<rect class="cell" height="22" rx="3" style="stroke:var(--ink)" width="22" x="1" y="3"/>
<rect class="pd" height="18" width="9" x="3" y="5"/>
</svg><span><b>Orange:</b> data of node 0.</span></div>
<div>
<svg aria-hidden="true" style="width:24px" viewBox="0 0 24 28">
<rect class="cell" height="22" rx="3" style="stroke:var(--ink)" width="22" x="1" y="3"/>
<rect class="pf" height="18" width="9" x="12" y="5"/>
</svg><span><b>Blue:</b> data of node 1.</span></div>
<div>
<svg aria-hidden="true" style="width:24px" viewBox="0 0 24 28">
<rect class="cell" height="22" rx="3" style="stroke:var(--ink)" width="22" x="1" y="3"/>
<rect class="pd" height="18" width="9" x="3" y="5"/>
<rect class="pf" height="18" width="9" x="12" y="5"/>
</svg><span><b>Orange and blue:</b> the sum of the two nodes.</span></div></div>
<figcaption><b>The path of one chunk of 128 KiB.</b> In this channel, GPU 3 is the head and node 1 is the root. The time scale is not real: the other 511 chunks move at the same time.</figcaption>
</figure>
</div>

### On the CPU {#walk-on-the-cpu}

1. **Call.** `ncclAllReduce` examines the arguments and makes a task. If you use a group, NCCL waits for the end of the group.
2. **Select.** The model calculates a time for each candidate. NVLSTree / Simple wins with 339 µs. Ring / LL128 is next with 504 µs.
3. **Cut.** The message is large, so NCCL uses all 16 channels. The chunk size is 128 KiB.
4. **Launch.** NCCL starts one kernel with 16 CTAs on each GPU. It also gives the network jobs to the proxy thread.

### On the GPUs and the network {#walk-on-the-gpus-and-the-network}

1. **Scatter.** Each GPU copies its part of the chunk into a staging buffer in its own memory.
2. **Reduce.** The head does one multicast load. The switch reads the 8 staging buffers and returns their sum.
3. **Send.** The head writes the sum into a network buffer. The proxy sees it and gives the job to the NIC.
4. **Add at the root.** The head in node 1 already has the sum of its own node. It adds the sum from node 0, and the chunk is complete.
5. **Return.** The root does a multicast store in node 1 and sends the result to node 0. There, the head does a multicast store.
6. **Gather.** Each GPU copies the result from the staging buffer to the output buffer.

### The numbers {#walk-the-numbers}

| Quantity | Calculation | Result |
| --- | --- | --- |
| Data for each channel | 64 MiB / 16 channels | 4 MiB |
| Data for each loop of a channel | 8 heads × 128 KiB | 1 MiB |
| Loops in each channel | 4 MiB / 1 MiB | 4 |
| Chunks in the full message | 16 × 8 × 4 | 512 |
| Chunks for each head | 512 / 8 | 64, which is 8 MiB |
| Data that each NIC sends | 4 MiB of sums and 4 MiB of results | 8 MiB |
| Warps in one CTA, node is not the root | 6 scatter, 5 gather, 5 reduce, 4 broadcast | 20 |
| Warps in one CTA, node is the root | 8 scatter, 7 gather, 5 reduce and broadcast | 20 |

Each NIC sends two types of data because there are two trees. Node 0 is the root for the even channels, and node 1 is the root for the odd channels.

### Where the 339 µs go {#walk-where-the-339-us-go}

| Part | Calculation | Time |
| --- | --- | --- |
| Fixed time | 25 + 2 × log₂(2) × 20.9 | 67 µs |
| Copy time | 64 MiB / 246 GB/s | 273 µs |
| **Total** |  | **339 µs** |

The network is not the slowest part in this prediction. At 48 GB/s, a NIC needs only 175 µs for its 8 MiB. The NVLink part of NVLS sets the limit of 246 GB/s.

### The same call with 8 KiB {#walk-the-same-call-with-8-kib}

The size changes almost all the decisions:

|  | 8 KiB | 64 MiB |
| --- | --- | --- |
| **Kernel** | Tree / LL | NVLSTree / Simple |
| **Channels** | 2 | 16 |
| **Who adds the data** | The GPUs, along a chain and a tree | The NVLink switch, and then the root head |
| **Predicted time** | 26 µs | 339 µs |
| **Copy time in the total** | 3% | 80% |

## Does the model agree with measurements? {#measured}

All times before this section, and all times in parts 1 to 3, are predictions. There was no cluster for this work, so this section compares the model with results that other people made available.

### One table, 22 sizes {#measured-one-table-22-sizes}

Crusoe Cloud shows the `nccl-tests` output that you can expect from two HGX H100 nodes with InfiniBand. This is the same system as "HGX H100, 2 nodes" in the explorer.

<div class="gn">
<figure class="fig viz mx" id="cmp">
<div class="mctl"><label>System <select id="cmpY"></select></label><label>Collective <select id="cmpF"><option value="ar">AllReduce</option><option value="ag">AllGather</option><option value="rs">ReduceScatter</option><option value="bc">Broadcast</option><option value="rd">Reduce</option></select></label><button class="chip" id="cmpR" style="margin-left:auto" type="button">Show the example again</button></div>
<div class="vt">Measured and predicted time</div>
<div class="vs"><b>Solid line with dots:</b> measured. <b>Dashed line:</b> the fastest candidate of the model. <b>Thin lines:</b> all candidates. Both axes are logarithmic.</div>
<div class="scroll">
<svg aria-label="Line chart that compares measured times with the predictions of the model for each message size" id="cmpS" role="img" viewBox="0 0 860 316">
</svg></div>
<label class="cmpl" for="cmpT">Output of nccl-tests</label><textarea autocomplete="off" id="cmpT" rows="7" spellcheck="false"></textarea><p class="vs" id="cmpM" role="status"></p>
<details open=""><summary>Show the numbers</summary>
<div class="tbl cmpw"><table><thead><tr><th>Size</th><th>Measured</th><th>Model</th><th>Selected by the model</th><th>Measured / model</th><th>Nearest candidate</th></tr></thead><tbody id="cmpB"></tbody></table></div></details>
<figcaption><b>Replace the text in the box with your own results.</b> The number after the nearest candidate is the measured time divided by its prediction. The page reads the first time column. Your data stays in your browser.</figcaption>
</figure>
</div>

The shape agrees, but the model is too fast:

- **To 64 KiB,** the measured times are 7 to 12 µs longer. The difference is almost constant, so the missing part is in the fixed time.
- **From 128 KiB to 1 MiB,** the two agree best. The measured time is 1.0 to 1.2 times the prediction.
- **From 2 MiB,** the measured time is usually 1.2 to 1.5 times the prediction.
- **At 32 MiB,** the factor is 2.7. The two adjacent sizes do not show this, so it is possibly noise or a bad selection.

### What the large sizes tell us {#measured-what-the-large-sizes-tell-us}

The model says that NVLSTree is the best kernel for large messages. But look at the column for the nearest candidate. From 256 MiB, the measured times are within 5% of the prediction for **Ring / Simple**.

There are two likely reasons. The test possibly used a ring, or NVLSTree was only as fast as a ring. The page does not give the NCCL version or the selected kernel, so we cannot say which one.

This is a good example of the procedure for your own system. Compare the result with **all** candidates, including those that did not win. Then print the decision.

### Two more points {#measured-two-more-points}

Microsoft published results for Azure nodes with 8 H100 GPUs each, with NCCL 2.26.5. Both are for an AllReduce of 16 GiB:

| System | Measured bus bandwidth | Model | Difference |
| --- | --- | --- | --- |
| 1 node, 8 GPUs | 481 GB/s | 476 GB/s | 1% |
| 128 GPUs | 367 GB/s | 377 GB/s | 3% |

For one node, the model selects NVLS. For 128 GPUs, we used the prediction for 16 nodes, and the model selects Ring / Simple. At this size the model is very good. Microsoft does not give the selected kernels.

> **Caution.** Do not use the model to promise a time. NCCL uses it only to put the candidates in order. An error that is the same for all candidates does not change the selection.
{: .prompt-warning }

### Measure your own system {#measured-measure-your-own-system}

**Measure the default selection and each candidate (2 nodes with 8 GPUs, Open MPI)**

```bash
run() { mpirun -np 16 -N 8 "$@" ./build/all_reduce_perf -b 1K -e 16G -f 2 -g 1; }

run > default.txt
for c in ring:LL ring:LL128 ring:Simple tree:LL tree:LL128 tree:Simple nvlstree:Simple
do
  run -x NCCL_ALGO=${c%:*} -x NCCL_PROTO=${c#*:} > ${c%:*}-${c#*:}.txt
done
```

Paste one of these files into the box above. Use the files for the candidates to find the sizes where `default.txt` is not the fastest. At these sizes, the model selects the wrong kernel for your system.

Use `nvls` as an alternative to `nvlstree` on one node. Your data stays in your browser.

## See the decision and change it {#debug}

### See it {#debug-see-it}

**Print the tuning table and each decision**

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING ./my_program
```

When you make a communicator, NCCL prints latency and bandwidth for each collective, algorithm, and protocol. These are the two numbers of the formula. Then it prints one line for each decision:

**The two types of line**

```text
AllReduce: 8388608 Bytes -> Algo NVLS proto SIMPLE channel{Lo..Hi}={0..15}
AllReduce [Symmetric]: 8388608 Bytes -> Kernel AllReduce_RSxLDMC_AGxSTMC nchannels 2 ...
```

AlltoAll, Gather, and Scatter do not print this line, because they have no decision of this type. If the line contains `[Symmetric]`, a symmetric kernel did the call. If you do not see it, check the window registration first.

### See which link the data uses {#debug-see-which-link-the-data-uses}

**Run with NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=INIT,NET,P2P. The numbers here are examples.**

```text
Using network IB
Channel 00/0 : 7[7] -> 8[0] [send] via NET/IB/0/GDRDMA      RDMA with GPUDirect
Channel 00/0 : 7[7] -> 8[0] [send] via NET/IB/0             RDMA through host memory
Channel 00/0 : 7[7] -> 8[0] [send] via NET/Socket/0         TCP
Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM                   NVLink or PCIe
NVLS multicast support is available on dev 0, transport enabled, symmetric multimem enabled
```

The text on the right is our explanation. If you expect RDMA and you see `Socket`, or if `GDRDMA` is missing, correct this first. No algorithm setting can repair a slow link.

- **GPUDirect:** by default, the GPU and the NIC must be below the same PCIe switches, or use a fast C2C link. `NCCL_NET_GDR_LEVEL` changes this limit.
- **Setup:** `NCCL_SOCKET_IFNAME` selects the interface for the TCP setup. If NCCL stops during initialization, examine this first.
- **TCP data:** one connection is often too slow. `NCCL_SOCKET_NTHREADS` and `NCCL_NSOCKS_PERTHREAD` add threads and connections.
- **Multicast:** `NCCL_NVLS_ENABLE=0` disables it for all families. `NCCL_ALGO=^nvls,nvlstree` disables it only for the general kernels.

### Change it {#debug-change-it}

| Variable | What it does | Example |
| --- | --- | --- |
| `NCCL_ALGO` | Permits or removes algorithms, for all collectives or for one | `allreduce:tree,nvls` or `^ring` |
| `NCCL_PROTO` | Permits or removes protocols | `^LL128` |
| `NCCL_SYM_KERNEL` | Selects symmetric kernels by name | `AllReduce_RSxLD_AGxST` |
| `NCCL_SYM_CTAS` | Sets the number of CTAs for symmetric kernels | `8` |
| `NCCL_MAX_CTAS`, `NCCL_MIN_CTAS` | Limits the number of channels | `16` |
| `NCCL_THREAD_THRESHOLDS` | Changes the bytes for each thread in the channel rule | `8 8 64` |
| `NCCL_PAT_ENABLE` | `0` disables PAT, `1` enables it, `2` is automatic | `0` |
| `NCCL_P2P_LL_THRESHOLD` | Changes the LL limit for sends and receives, in bytes for each channel | `32768` |
| `NCCL_PXN_DISABLE` | `1` disables PXN | `1` |
| `NCCL_ALLGATHERV_ENABLE` | `0` disables the shared kernel for broadcasts with different roots | `0` |
| `NCCL_SYM_CE_THRESHOLD` | Changes the size limit for the automatic copy engine path | `16777216` |

> **Caution.** Use these variables only to find a problem. Remove them after that. `NCCL_ALGO=ring` can repair one size and make all other sizes slower. A tuner plugin can change the cost for each size, so it is a better permanent solution.
{: .prompt-warning }

### A procedure for a slow collective {#debug-a-procedure-for-a-slow-collective}

1. Print the decision for the slow size. Write down the algorithm, the protocol, and the number of channels.
2. Find the latency and the bandwidth of that pair in the tuning table. Calculate the predicted time.
3. If the measured time is near the prediction, the selection is possibly wrong. Force the second candidate and measure again.
4. If the measured time is much longer, the system is slower than the model thinks. Check the links, the NICs, and other work on the GPU.
5. If the topology lines show fewer paths than you expect, correct the topology first. All predictions depend on it.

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

<script src="{{ '/assets/js/nccl-internals-4-how-nccl-chooses.js' | relative_url }}"></script>
