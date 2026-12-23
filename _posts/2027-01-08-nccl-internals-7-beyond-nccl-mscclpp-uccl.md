---
title: "NCCL Internals: MSCCL++ and UCCL"
description: >-
  Going beyond NCCL: exploring the internals of UCCL and MSCCL++
date: 2027-01-08 08:00:00 -0500
categories: [Blog]
tags: [MSCCL++, UCCL, RDMA, GPU]
pin: true
math: false
author: ks
---

{% include nccl-internals.html part=7 %}

NCCL is a complete library: it contains the algorithms, the kernels, and the network engine. Two open projects make a different division of the work. **MSCCL++** gives you channels, which are small building blocks that you call in your own kernel. It also runs collectives from plans, which are programs in a small language. **UCCL** replaces the network part. One of its components works below an unchanged NCCL, and one gives GPU-initiated transfers on NICs that have no hardware support for them.

This article shows how both projects work inside, from their source code. Then it looks at the reasons for them: transports that deliver packets out of order, networks with unequal paths, and AI workloads such as expert parallelism and disaggregated serving. The last section helps you to select an engine. The descriptions use the proxy and IBGDA designs of {% include nccl-internals-link.html part=6 text="part 6" %}.

## MSCCL++: channels and plans {#mscclpp}

MSCCL++ is a library of Microsoft for GPU communication. It has two levels. The low level is a set of **channels** that you use in your own kernel. The high level is a set of collectives, and a language to write new ones. [MP](#src-MP-e){: .cite}

### Three channels for two domains {#mscclpp-three-channels-for-two-domains}

| Channel | Domain | How it moves data | How it signals |
| --- | --- | --- | --- |
| **MemoryChannel** | Scale-up | GPU threads write directly to the memory of the peer | An atomic add across NVLink, with release order |
| **SwitchChannel** | Scale-up | The NVSwitch adds or copies (multicast) | Separate semaphores |
| **PortChannel** | Scale-out | A port, usually an RDMA NIC, moves the data | An RDMA atomic add, or an immediate value |

A memory channel and a port channel have almost the same calls. Thus one kernel can use the two tiers with the same code style. This is the main idea for hierarchical collectives.

**A kernel that uses the two tiers, shortened**

```cpp
// Scale-up: threads of the block copy over NVLink.
memChan.put(dstOff, srcOff, bytes, threadIdx.x, blockDim.x);
__syncthreads();
if (threadIdx.x == 0) {
  memChan.signal();
  // Scale-out: one thread gives one command.
  portChan.putWithSignal(dstOff, srcOff, bytes);
  portChan.wait();                      // data of the remote peer is here
}
```

### The host backend {#mscclpp-the-host-backend}

A port channel with the host backend uses a queue, the FIFO. The GPU writes a 16-byte trigger, and a CPU thread reads it. The queue has 512 entries. {% include nccl-internals-link.html part=6 anchor="a-gpu-to-cpu-queue-and-a-proxy" text="RDMA and IBGDA Deep Dive" %} explains this queue, its credits, and its parity bit.

The CPU thread is the proxy service. Its loop is very short: poll the queue, execute one trigger, and free the entry. A trigger can be a put, a signal, a flush, an add, or a fixed combination. One trigger for a put and a signal costs only one queue entry.

The signal has two forms:

| Mode | Signal | Who tells the GPU |
| --- | --- | --- |
| `host` (default) | RDMA atomic add | The NIC writes to the GPU. The receiver does not need a CPU thread. |
| `host-no-atomic` | Write with an immediate value, 0 bytes | A receiver thread polls the completion queue and writes the value to the GPU with GDRCopy. |

`MSCCLPP_IBV_MODE` selects the mode. If a NIC has no atomic operations, MSCCL++ changes to the second mode by itself.

### The device backend {#gpunetio}

Version 0.9 has a second backend for the same channel. GPU threads write the WQEs and ring the doorbell with DOCA GPUNetIO. It is the same library that GDAKI uses in NCCL. You do not need a proxy service. [MG](#src-MG-e){: .cite}

**The same send with the device backend, shortened from the MSCCL++ guide**

```cpp
using Chan = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device>;

__global__ void send(Chan ch, size_t bytes) {
  if (threadIdx.x != 0) return;
  ch.putWithSignal<Chan::Concurrency::Exclusive>(0, bytes);
  ch.flush<Chan::Concurrency::Exclusive>();
}
```

- It needs a Hopper GPU or newer, and an RDMA NIC with a BlueFlame register.
- You select who can use the QP: the full device, one block, or one thread at a time (`Exclusive`).
- In `Exclusive` mode, a put up to 512 KiB uses BlueFlame. The thread writes the WQE directly to the NIC, so the NIC does not read it from memory.
- A signal is always an atomic add. The receiver applies it only after the data of the earlier writes is in place. A plain write does not give this guarantee.

> **Caution.** A kernel selects the backend when you compile it. `deviceHandle<Host>` and `deviceHandle<Device>` are different types. NCCL is different: it selects the GIN backend at run time, and the kernel stays the same.
{: .prompt-warning }

### Plans: a collective as a program {#mscclpp-plans-a-collective-as-a-program}

You can write a collective in Python. You say which chunk goes through which channel, and in which order. MSCCL++ changes the program to a **plan**, a JSON file. One general kernel, the executor, reads the plan and executes it. You do not compile a new kernel for a new algorithm.

MSCCL++ also has the API of NCCL. A program can load it without a change. For each call, MSCCL++ first looks for a plan with the correct collective, number of ranks, and size. Then it looks at its own kernels. If there is no match, it calls NCCL.

> **Caution.** In version 0.9.0, the built-in selection for more than one node is empty. Only plans cover this case. The default installation has AllReduce plans for 2 and 4 nodes with 8 GPUs each, up to 2 MiB. All other sizes and collectives go to NCCL.
{: .prompt-warning }

## UCCL: a new transport below, a new proxy above {#uccl}

UCCL is a project with separate parts. Two of them are important here, and they solve different problems. [UR](#src-UR-e){: .cite}

| Part | Problem | Position |
| --- | --- | --- |
| **UCCL-Tran** | One connection uses one path, so a busy path makes a collective slow | Below NCCL, as a network plugin |
| **UCCL-EP** | IBGDA does not operate on all NICs | Below DeepEP, in place of IBGDA |
| UCCL-P2P | Transfers of KV caches and weights | For point-to-point transfers. This series does not explain it. |

### UCCL-Tran: many paths in software {#tran}

A network between racks has many equal paths. A switch selects the path from a hash of the packet header. All packets of one QP have the same header, so they use the same path. If two large flows get the same path, each one gets half of the speed. [UT](#src-UT-e){: .cite}

UCCL-Tran replaces the network plugin. NCCL, its algorithms, and its kernels do not change. You set `NCCL_NET_PLUGIN`. The CPU proxy of NCCL calls `isend`, and the call goes to a UCCL engine thread.

The engine cuts each message into chunks of 64 KiB. It sends the chunks through many QPs, and each QP has a different path. To select a QP, it takes two at random and uses the one with the lower round-trip time.

<div class="gn">
<figure class="fig" id="spray">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Twelve chunks go through one busy path in the top panel, and through six paths in the bottom panel." role="img" viewBox="0 0 860 372">
</svg></div>
<div class="pkey">
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="pd" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Payload.</b> The data of the message.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 30 20" width="30">
<line class="e w" x1="1" x2="29" y1="10" y2="10"/>
</svg><span><b>Busy path.</b> Other traffic uses it.</span></div>
<div>
<svg aria-hidden="true" height="20" viewBox="0 0 20 20" width="20">
<rect class="part2" height="18" rx="4" width="18" x="1" y="1"/>
</svg><span><b>Early chunk.</b> It arrived before a chunk with a lower number.</span></div></div>
<figcaption>The same 12 chunks with one path and with six paths. In this example, the busy path has one third of its speed. This value is an assumption.</figcaption>
</figure>
</div>

Chunks now arrive in a different order. Thus the engine must do the work that the NIC did before:

- Each chunk has a sequence number in its immediate value. The receiver records which chunks are there, and sends acknowledgments.
- The default QP type is UC, which has no retransmission in the NIC. If a chunk is lost, the engine sends only that chunk again.
- The engine controls the rate. The default method uses the round-trip time (TIMELY). A build option selects a different one, such as Swift or EQDS.

All of this is CPU work, but a chunk of 64 KiB is large. At 400 Gb/s, the engine handles only 763,000 chunks in one second. Four engine threads share this work by default.

| Setting | Default | Effect |
| --- | --- | --- |
| `UCCL_NUM_ENGINES` | 4 | Engine threads |
| `UCCL_PORT_ENTROPY` | 32 | QPs, and thus paths, in one connection context |
| `UCCL_CHUNK_SIZE_KB` | 64 | Size of one chunk |
| `UCCL_RCMODE` | off | Uses RC QPs, where the NIC does the retransmission |

The authors report up to 2.5 times the AllReduce speed of NCCL, on six HGX H100 servers in two racks. [UR](#src-UR-e){: .cite} This is their own measurement. Do not expect this in one rack with a network that has no busy paths.

> **Limit.** The plugin does not tell NCCL that its registrations are global. NCCL can then keep the staging copy that a registered buffer usually removes.
{: .prompt-warning }

### UCCL-EP: GPU commands on any NIC {#ep}

DeepEP is a library for mixture-of-experts models. Its kernels send thousands of small messages to peers that the model selects at run time. DeepEP uses IBGDA for this. UCCL-EP keeps the kernels, but changes the engine. [UE](#src-UE-e){: .cite}

GPU threads write 16-byte commands to queues in CPU memory. Four CPU threads for each GPU read them. There are four types of command: write, atomic, quiet, and barrier. The CPU uses the standard verbs library, so each RDMA NIC operates.

The difficult part is the order. A DeepEP kernel writes the data and then adds to a counter at the receiver. On EFA, the counter can arrive first, because EFA has no order between messages. EFA also has no atomic add for this use. UCCL-EP repairs this in the receiver:

<div class="gn">
<figure class="fig" id="efa">
<div class="ahead"><p class="acap"> </p><button class="chip pbtn" type="button">Pause</button></div>
<div class="scroll">
<svg aria-label="Animation. Writes with sequence numbers arrive in the wrong order. The receiver proxy holds an early one." role="img" viewBox="0 0 860 400">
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
<figcaption>Order on a NIC that has no order. The receiver proxy applies the counters in the order of their numbers.</figcaption>
</figure>
</div>

The sequence number has 4 bits, so the receiver can hold up to 16 values for one counter. On NICs with order and atomics, such as ConnectX, the proxy uses the native atomic add. Then the receiver proxy does not do this work.

### Newer parts {#uccl-newer-parts}

The repository also has experiments. `uccl_gin` gives a GIN-style interface (`put`, counters, `quiet`) above the CPU proxies. `ukernel` has a collective planner with RDMA and local backends. They are not ready for production, so this series does not compare them.

## Transports without order: SRD and MRC {#unordered}

RC gives order, and order has a cost. Switches usually keep one connection on one path, because different paths can change the order of packets. If that path is congested, the connection is slow, and the other paths stay empty. New transports remove the order and use all paths.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Single path flow compared with packet spraying" role="img" viewBox="0 0 960 270">
<text class="lane" x="20" y="18">ONE FLOW, ONE PATH (RC ON ECMP)</text>
<rect class="dst" height="50" rx="6" width="90" x="20" y="100"/>
<text class="tb td" x="30" y="118">NIC A</text>
<rect class="dst" height="50" rx="6" width="90" x="350" y="100"/>
<text class="tb td" x="360" y="118">NIC B</text>
<rect class="cl" height="36" rx="6" width="110" x="170" y="30"/>
<text class="tb tc" x="180" y="48">spine 1</text>
<rect class="cl" height="36" rx="6" width="110" x="170" y="106"/>
<text class="tb tc" x="180" y="124">spine 2</text>
<rect class="cl" height="36" rx="6" width="110" x="170" y="182"/>
<text class="tb tc" x="180" y="200">spine 3</text>
<line class="e a" marker-end="url(#ara)" x1="110" x2="168" y1="112" y2="54"/>
<line class="e a" marker-end="url(#ara)" x1="280" x2="348" y1="54" y2="112"/>
<line class="e dash" x1="110" x2="168" y1="125" y2="125"/>
<line class="e dash" x1="280" x2="348" y1="125" y2="125"/>
<line class="e dash" x1="110" x2="168" y1="140" y2="198"/>
<line class="e dash" x1="280" x2="348" y1="198" y2="140"/>
<text class="ts" x="20" y="246">Order is simple. Other paths stay empty.</text>
<text class="lane" x="510" y="18">EACH PACKET SELECTS A PATH (SRD, MRC)</text>
<rect class="dst" height="50" rx="6" width="90" x="510" y="100"/>
<text class="tb td" x="520" y="118">NIC A</text>
<rect class="dst" height="50" rx="6" width="90" x="850" y="100"/>
<text class="tb td" x="860" y="118">NIC B</text>
<rect class="cl" height="36" rx="6" width="110" x="670" y="30"/>
<text class="tb tc" x="680" y="48">plane 1</text>
<rect class="cl" height="36" rx="6" width="110" x="670" y="106"/>
<text class="tb tc" x="680" y="124">plane 2</text>
<rect class="cl" height="36" rx="6" width="110" x="670" y="182"/>
<text class="tb tc" x="680" y="200">plane 3</text>
<line class="e a" marker-end="url(#ara)" x1="600" x2="668" y1="112" y2="54"/>
<line class="e a" marker-end="url(#ara)" x1="780" x2="848" y1="54" y2="112"/>
<line class="e a" marker-end="url(#ara)" x1="600" x2="668" y1="125" y2="125"/>
<line class="e a" marker-end="url(#ara)" x1="780" x2="848" y1="125" y2="125"/>
<line class="e a" marker-end="url(#ara)" x1="600" x2="668" y1="140" y2="198"/>
<line class="e a" marker-end="url(#ara)" x1="780" x2="848" y1="198" y2="140"/>
<text class="ts" x="510" y="246">The load is equal. Packets arrive in any order.</text>
</svg></div>
<figcaption>Flow hashing and packet spraying. With packet spraying, the receiver NIC must put each packet in its place without a wait for the packets before it.</figcaption>
</figure>
</div>

### AWS EFA and SRD {#unordered-aws-efa-and-srd}

**SRD** (Scalable Reliable Datagram) is reliable, but it does not give order between messages. One QP can send to many peers. Each request names its peer with an address handle. There are no native atomics. [EFA](#src-EFA){: .cite}

Thus "write, then counter" is not safe. The counter can arrive before the data. There are three solutions.

- **Put the signal on the data message.** A write with immediate makes a CQE only when that message is complete.
- **Count the messages.** The receiver knows how many writes to expect, and it waits for the count. EFA-GDA uses hardware counters for this. [D2](#src-D2){: .cite}
- **Use sequence numbers.** A receiver thread holds the signal until all older messages are there. UCCL-EP does this in the proxy. [UC](#src-UC){: .cite}

In the NCCL API, a **strong** signal shows that all older puts to the same peer are complete. A **weak** signal shows only that its own put is complete. EFA-GDA supports only weak signals. Code that uses strong signals must change.

### MRC {#unordered-mrc}

**MRC** (Multipath Reliable Connection) extends RoCE RC. It keeps the connection and the verbs interface, but it changes how packets move. [MR](#src-MR){: .cite}

| Function | RoCE RC, classic | MRC |
| --- | --- | --- |
| Path | One path for each QP | Each packet has an entropy value that selects the path |
| Packet out of order | Drop and NAK, or limited support | Put in memory immediately |
| Loss recovery | Go back, or timeout | Selective ACK, NACK from a trimmed packet |
| Lossless fabric (PFC) | Usually necessary | Not necessary |
| Operations | All | Write, and write with immediate |
| Completion order | Order of the requests | A write with immediate completes only after the older writes are complete |

MRC removes the order of the **packets**, but it keeps a point of order: the write with immediate. This is the important pattern for new AI networks. Let the data move in any order, and give the software one event that is safe.

## The fabric: what happens between the NICs {#fabric}

| Topic | InfiniBand | RoCEv2 |
| --- | --- | --- |
| Link loss protection | Credits: a sender transmits only if the receiver has buffer space | PFC: a switch sends a pause frame |
| Address | LID in a subnet, GID between subnets | IP address, as a GID |
| Port-to-port latency of a switch | Approximately 130 ns [GIN](#src-GIN){: .cite} | Approximately 400 ns [GIN](#src-GIN){: .cite} |
| Path selection | Subnet manager, adaptive routing | ECMP hash, or adaptive routing on some switches |
| Congestion control | ECN marks, NIC algorithm | ECN marks and CNP packets, DCQCN or a different algorithm |
| Who operates it | A subnet manager | Usual Ethernet tools |

### Problem 1: too little entropy {#fabric-problem-1-too-little-entropy}

An Ethernet switch uses a hash of the packet header to select the path (**ECMP**). All packets of one QP have the same hash, so they use one path. AI jobs have few connections, and each one is very large. Two large flows on one path get half of the bandwidth each, while other paths are empty.

<div class="gn">
<div class="stepper" id="ecmp">
<div class="srow"><span class="lbl">Flows (QPs) for each NIC</span><span id="eQ"></span><button class="chip" id="eRoll" type="button">New hash</button></div>
<div class="scroll fig-in">
<svg aria-label="ECMP load on eight uplinks" id="eSvg" role="img" viewBox="0 0 960 190">
</svg></div>
<div class="out3" id="eOut"></div>
</div>
</div>

This is a simulation with random hashes. Eight NICs send at full rate through eight uplinks. More QPs for each connection make the load more equal. Meta used this method, and also made the switches include the destination QP number in the hash. [ME](#src-ME){: .cite} The cost is more QPs, and data of one message on different QPs has no order.

### Problem 2: incast {#fabric-problem-2-incast}

In an incast, many senders send to one receiver at the same time. The last switch port gets more data than it can send. Its buffer fills. Then PFC stops the senders, or packets are lost. A pause can also stop flows that go to other receivers.

Meta found DCQCN difficult to tune for training. They used a limit at the receiver: the collective library sends only when the receiver gives a credit. [ME](#src-ME){: .cite} Notice the pattern. The NCCL "clear to send", the FIFO credit, and the window in UCCL-EP are the same idea at different levels.

### Problem 3: one slow link stops all GPUs {#fabric-problem-3-one-slow-link-stops-all-gpus}

A collective operation ends when the slowest rank ends. Thus one bad cable with many retransmissions makes the full job slow. Monitor the bandwidth and the retransmission counters on each NIC.

## How AI systems use these parts {#patterns}

### NCCL collectives: the proxy that everyone uses {#patterns-nccl-collectives-the-proxy-that-everyone-uses}

In a usual NCCL all-reduce, one proxy thread on the CPU operates the NIC. The kernel and the proxy exchange head and tail counters. The message uses several steps. The default buffer is 4 MiB for each connection and protocol, and NCCL divides it into parts. [ENV](#src-ENV){: .cite}

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="NCCL network transport sequence from GPU kernel to NIC and back" role="img" viewBox="0 0 960 280">
<text class="lane" x="20" y="18">SENDER NODE</text>
<text class="lane" x="510" y="18">RECEIVER NODE</text>
<rect class="acc" height="100" rx="6" width="190" x="20" y="30"/>
<text class="tb ta" x="30" y="48">GPU kernel</text>
<text class="ti" x="30" y="64">reduces a chunk,</text>
<text class="ti" x="30" y="79">copies to the buffer</text>
<rect class="hst" height="80" rx="6" width="190" x="20" y="170"/>
<text class="tb th" x="30" y="188">Send proxy</text>
<text class="ti" x="30" y="204">isend(), test()</text>
<rect class="dst" height="80" rx="6" width="130" x="290" y="100"/>
<text class="tb td" x="300" y="118">NIC</text>
<rect class="dst" height="80" rx="6" width="130" x="510" y="100"/>
<text class="tb td" x="520" y="118">NIC</text>
<rect class="acc" height="100" rx="6" width="200" x="740" y="30"/>
<text class="tb ta" x="750" y="48">GPU kernel</text>
<text class="ti" x="750" y="64">waits for the tail,</text>
<text class="ti" x="750" y="79">reads the chunk</text>
<rect class="hst" height="80" rx="6" width="200" x="740" y="170"/>
<text class="tb th" x="750" y="188">Receive proxy</text>
<text class="ti" x="750" y="204">irecv(), test(), iflush()</text>
<line class="e c" marker-end="url(#arc)" x1="80" x2="80" y1="130" y2="168"/>
<text class="ts" x="88" y="154">1 · tail++</text>
<line class="e c" marker-end="url(#arc)" x1="210" x2="300" y1="220" y2="182"/>
<text class="ts" x="226" y="236">3 · post</text>
<line class="e a" marker-end="url(#ara)" x1="210" x2="288" y1="80" y2="122"/>
<text class="ts" x="228" y="76">4 · DMA</text>
<line class="e a" marker-end="url(#ara)" x1="420" x2="508" y1="140" y2="140"/>
<text class="ts" x="456" y="132">5</text>
<line class="e a" marker-end="url(#ara)" x1="640" x2="738" y1="120" y2="80"/>
<text class="ts" x="640" y="76">6 · DMA</text>
<line class="e c" marker-end="url(#arc)" x1="738" x2="600" y1="226" y2="182"/>
<text class="ts" x="620" y="236">2 · credit</text>
<line class="e d" marker-end="url(#ard)" x1="640" x2="738" y1="162" y2="196"/>
<text class="ts" x="690" y="166">7 · CQE</text>
<line class="e h" marker-end="url(#arh)" x1="840" x2="840" y1="168" y2="132"/>
<text class="ts" x="848" y="154">8 · flush, tail++</text>
<text class="ts" x="20" y="272">Step 2: the receiver sends the buffer address and rkey first (a "clear to send"). Only then does the sender post the write.</text>
</svg></div>
<figcaption>The NCCL network path for one chunk. The CPU operates the NIC, but the kernel gives the pace.</figcaption>
</figure>
</div>

For large messages, this design is sufficient. Many chunks are in flight, so the proxy latency is hidden. The cost is visible only with small messages or with many peers.

### NCCL device API and GIN {#patterns-nccl-device-api-and-gin}

**GIN** (GPU-Initiated Networking) came with NCCL 2.28. A kernel calls `put`, `signal`, `waitSignal`, and `flush`. The host API makes the communicator and registers the memory as a window. The backend is direct (GDAKI) or a proxy. [GIN](#src-GIN){: .cite} [DA](#src-DA){: .cite}

| GIN object | Meaning | RDMA below (GDAKI) |
| --- | --- | --- |
| Window | Registered memory on all ranks | MR, with the rkeys of all peers |
| Context | Independent set of network resources | QPs and CQ in GPU memory |
| Counter | Local completion: the source buffer is free | CQE at the sender |
| Signal | Remote completion: the data is at the peer | Fetch-add after the write |
| `flush` | Waits for local completion only | Polls the CQ |

> **Caution.** A `flush` in GIN does not prove that the data is at the peer GPU. Only a signal proves this. Two puts without a signal have no order between them.
{: .prompt-warning }

### DeepEP: expert parallelism {#patterns-deepep-expert-parallelism}

DeepEP uses two kernels. The low-latency kernel sends each token directly to each target GPU. It is for decode. The high-throughput kernel uses two hops and is for prefill and training.

<div class="gn">
<figure class="fig">
<div class="scroll">
<svg aria-label="Expert parallel dispatch with direct sends and with two hops using NVLink and rails" role="img" viewBox="0 0 960 300">
<text class="lane" x="20" y="18">LOW LATENCY: DIRECT</text>
<rect class="bx" height="90" rx="6" width="180" x="20" y="34"/>
<text class="tb" x="30" y="52">Node 0</text>
<rect class="acc" height="40" rx="3" width="70" x="34" y="66"/>
<text class="ti" text-anchor="middle" x="69" y="90">GPU 0</text>
<rect class="acc" height="40" rx="3" width="70" x="116" y="66"/>
<text class="ti" text-anchor="middle" x="151" y="90">GPU 1</text>
<rect class="bx" height="90" rx="6" width="180" x="260" y="34"/>
<text class="tb" x="270" y="52">Node 1</text>
<rect class="acc" height="40" rx="3" width="70" x="274" y="66"/>
<text class="ti" text-anchor="middle" x="309" y="90">GPU 2</text>
<rect class="acc" height="40" rx="3" width="70" x="356" y="66"/>
<text class="ti" text-anchor="middle" x="391" y="90">GPU 3</text>
<path class="e a" d="M69,106 C90,190 270,190 305,108" marker-end="url(#ara)"/>
<path class="e a" d="M69,106 C90,240 340,240 390,108" marker-end="url(#ara)"/>
<line class="e d" marker-end="url(#ard)" x1="106" x2="114" y1="86" y2="86"/>
<text class="ts" x="20" y="236">One write for each token and peer.</text>
<text class="ts" x="20" y="254">Many peers, small messages.</text>
<text class="lane" x="510" y="18">HIGH THROUGHPUT: TWO HOPS</text>
<rect class="bx" height="90" rx="6" width="180" x="510" y="34"/>
<text class="tb" x="520" y="52">Node 0</text>
<rect class="acc" height="40" rx="3" width="70" x="524" y="66"/>
<text class="ti" text-anchor="middle" x="559" y="90">GPU 0</text>
<rect class="acc" height="40" rx="3" width="70" x="606" y="66"/>
<text class="ti" text-anchor="middle" x="641" y="90">GPU 1</text>
<rect class="bx" height="90" rx="6" width="180" x="760" y="34"/>
<text class="tb" x="770" y="52">Node 1</text>
<rect class="acc" height="40" rx="3" width="70" x="774" y="66"/>
<text class="ti" text-anchor="middle" x="809" y="90">GPU 2</text>
<rect class="acc" height="40" rx="3" width="70" x="856" y="66"/>
<text class="ti" text-anchor="middle" x="891" y="90">GPU 3</text>
<path class="e a" d="M559,106 C580,200 780,200 808,108" marker-end="url(#ara)"/>
<line class="e d" marker-end="url(#ard)" x1="844" x2="854" y1="86" y2="86"/>
<text class="ts ta" x="600" y="206">1 · RDMA, same local index</text>
<text class="ts td" x="812" y="150">2 · NVLink</text>
<text class="ts" x="510" y="236">Tokens for GPU 3 go to GPU 2 first.</text>
<text class="ts" x="510" y="254">Fewer peers, larger messages, one rail.</text>
<text class="ts" x="20" y="288">Each GPU also has a head and a tail counter for each channel, or a token count. These are the RDMA fetch-adds.</text>
</svg></div>
<figcaption>The two DeepEP modes. In the second mode, the RDMA sender writes to the GPU with the same local index, and that GPU sends the token on by NVLink. This mode needs fewer QPs and makes larger messages, but it adds one hop. <a class="cite" href="#src-DE">DE</a></figcaption>
</figure>
</div>

The receiver does not know how many tokens will come. Thus the sender must tell it. In the low-latency mode, each sender writes its tokens and then adds to a counter. The receiver waits until all senders have reported. This is the write-then-atomic pattern, and it needs the order of RC or a replacement for it.

### Disaggregated serving: KV cache transfer {#patterns-disaggregated-serving-kv-cache-transfer}

A prefill GPU makes the KV cache, and a decode GPU uses it. Libraries such as NIXL and Mooncake move it with one-sided RDMA. The scheduler runs on the CPU and knows the destinations. Thus CPU control is correct here.

The size is easy to calculate. DeepSeek-V3 has 70 KB of KV cache for each token. [DS](#src-DS){: .cite} A prompt of 4,000 tokens gives 280 MB. One 400 Gb/s NIC moves it in 5.6 ms. Eight NICs move it in 0.7 ms. If the cache is in many small pages, use a list of WQEs with one doorbell and one CQE.

> **Note.** The **read** or **write** decision is a design decision. With a write, the prefill node must know the decode buffer early, but one way is sufficient. With a read, the decode node selects when to get the data. But a read adds a round trip and uses the limit for reads in flight.
{: .prompt-info }

### Weight updates for RL {#patterns-weight-updates-for-rl}

In reinforcement learning, the training GPUs send new weights to the inference GPUs. The messages are very large and the plan is static. One-sided writes to registered weights avoid a restart of the inference process. The RDMA part is easy. The difficult part is the mapping between the shards.

## Which engine do you need? {#choose}

| Your situation | Use | Reason |
| --- | --- | --- |
| Training with large messages, standard buffers | NCCL with its CPU proxy | The message rate is low. The slots hide the latency. |
| The same, but the network between racks is busy | NCCL with UCCL-Tran, or more QPs in NCCL | The problem is the path. IBGDA does not help. |
| Large AllGather or ReduceScatter in registered windows | NCCL rail kernels | One kernel does the two tiers, with no CPU work between them. |
| Communication must not take compute units | NCCL with the zero-CTA policy | Copy engines and the RMA proxy do the work. |
| Small AllReduce on 2 or 4 nodes, for inference | MSCCL++ plan | One network step, and packets with flags |
| Your own algorithm for an unusual topology | MSCCL++ language | You change only a plan. The kernel stays the same. |
| Your own kernel that mixes compute and network | NCCL device API, or MSCCL++ channels | The two let a GPU thread send in the middle of a kernel. |
| Many small messages to peers that change | IBGDA (GIN direct, MSCCL++ device), or UCCL-EP | Only these have a sufficient message rate. |
| The same, on EFA or on AMD GPUs | UCCL-EP | The CPU repairs order and atomics. |

### How to see which engine is active {#see}

Set `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,NET,TUNING`. Then look for these lines:

| Text in the log | Meaning |
| --- | --- |
| `[send] via NET/…` | This connection uses the CPU proxy. The name of the plugin follows. |
| `/GDRDMA` in that line | The NIC reads GPU memory directly. |
| `Initialized NET plugin …` | The network plugin that NCCL uses |
| `GIN: backend … using … connections` | GIN is ready, and the line gives the backend. It does not show that a collective uses it. |
| `Multi-node collective not yet supported, fallback to nccl/rccl` | MSCCL++ had no plan, and it gave the call to NCCL. |

## Puzzles {#puzzles}

Some puzzles need a calculation. Use paper. Each answer has an explanation, and your browser keeps your score.

<div class="gn" id="puzzles-viz"></div>

## Sources {#sources}

The UCCL DistML chapters are the starting point of the RDMA text. The facts about structures and algorithms come from the source code, at the commits in the list. Text without a source mark is general knowledge of the InfiniBand, RoCE, and PCIe standards.


The facts come from source code: NCCL 2.32.7 (tag `v2.32.7-1`), MSCCL++ 0.9.0 (commit `89910fa`, 2026-12-18), and UCCL (commit `0ac872f`, 2026-12-19). Other versions are different, because the three projects change quickly.


The text about the network engines has no new measurements. The times in its figures and in the calculator are examples or calculations. Where the text gives a measured value, it names the source.

- {:#src-D2} **\[D2\]** [UCCL DistML: IBGDA](https://uccl-project.github.io/distml/gpu-communication/ibgda/). Starting point. Direct and proxy designs, QP sharing measurements, EFA-GDA.
- {:#src-ENV} **\[ENV\]** [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html). GDR level, timeout, retry, buffer size, QPs for each connection.
- {:#src-DA} **\[DA\]** [NCCL device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html). put, signal, waitSignal, flush.
- {:#src-GIN} **\[GIN\]** [GPU-Initiated Networking for NCCL, 2025](https://arxiv.org/abs/2511.15076). GDAKI and proxy backends, latency measurements on H100.
- {:#src-DE} **\[DE\]** [DeepEP source](https://github.com/deepseek-ai/DeepEP). Low-latency and high-throughput kernels for expert parallelism.
- {:#src-DS} **\[DS\]** [Insights into DeepSeek-V3, ISCA 2025](https://arxiv.org/abs/2505.09343). Token size, KV cache size, multi-plane network, IBGDA.
- {:#src-UC} **\[UC\]** [UCCL-EP: Portable expert-parallel communication](https://arxiv.org/abs/2512.19849). Proxy with ordering, atomics, and flow control for different NICs.
- {:#src-EFA} **\[EFA\]** [UCCL: EFA programming](https://uccl-project.github.io/posts/efa-programming/). SRD through libibverbs: address handles, no order, no atomics.
- {:#src-MR} **\[MR\]** [Resilient AI supercomputer networking with MRC and SRv6, 2026](https://cdn.openai.com/pdf/resilient-ai-supercomputer-networking-using-mrc-and-srv6.pdf). Packet spraying, selective ACK, trimming, multi-plane network.
- {:#src-ME} **\[ME\]** [RDMA over Ethernet for Distributed AI Training at Meta Scale, SIGCOMM 2024](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf). ECMP entropy, DCQCN experience, receiver-driven admission.
- {:#src-MP-e} **\[MP\]** MSCCL++: [README](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/README.md), [port channel](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/include/mscclpp/port_channel_device.hpp), [proxy service](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/src/core/port_channel.cc), [selection](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/src/ext/nccl/algorithm_selector.cc), [paper, arXiv 2504.09014](https://arxiv.org/abs/2504.09014)
- {:#src-MG-e} **\[MG\]** MSCCL++ device backend: [docs/guide/gpunetio.md](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/docs/guide/gpunetio.md), [gpunetio_device.hpp](https://github.com/microsoft/mscclpp/blob/89910fa4052ae43d3a5b6cc1adc887d107ee1b76/include/mscclpp/gpunetio_device.hpp)
- {:#src-UR-e} **\[UR\]** UCCL: [README](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/README.md)
- {:#src-UT-e} **\[UT\]** UCCL-Tran: [transport.cc](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/collective/rdma/transport.cc), [transport_config.h](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/collective/rdma/transport_config.h), [nccl_plugin.cc](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/collective/rdma/nccl_plugin.cc), [paper, arXiv 2504.17307](https://arxiv.org/abs/2504.17307)
- {:#src-UE-e} **\[UE\]** UCCL-EP: [README](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/ep/README.md), [proxy.cpp](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/ep/src/proxy.cpp), [rdma.cpp](https://github.com/uccl-project/uccl/blob/0ac872faa159278920bdf5900698bf8c7f386f1b/ep/src/rdma.cpp), [paper, arXiv 2512.19849](https://arxiv.org/abs/2512.19849)

<script src="{{ '/assets/js/nccl-internals-7-beyond-nccl-mscclpp-uccl.js' | relative_url }}"></script>
