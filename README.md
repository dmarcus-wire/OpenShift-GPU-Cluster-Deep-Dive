# OpenShift GPU Cluster — Deep Dive
### Multi-Node Multi-GPU with High-Speed Networking
### Substantiated by: Meta Llama 3.1 405B

---

## Table of Contents

  1. Why Multi-Node Multi-GPU? — The GenAI Forcing Function
  2. Full Cluster Architecture
  3. Control Plane
  4. NVIDIA Worker Stack — H200 + InfiniBand
  5. AMD Worker Stack — MI350X + RoCE v2
  6. High-Speed Networking Fabric
  7. Operator Architecture & Dependency Graph
  8. Key CRD Configurations (YAML)
  9. Memory & Bandwidth Math
 10. Reference Sources

---

## 1. Why Multi-Node Multi-GPU? — The GenAI Forcing Function

The hardware investment described in this cluster is not incidental — it is
directly imposed by the scale of state-of-the-art foundation models. To make
this concrete, we use Meta's Llama 3.1 405B as the canonical reference model.

### 1.1  Llama 3.1 405B — Specification Summary

  Parameters ............. 405 Billion
  Architecture ........... Dense Transformer (not MoE)
  Context Window ......... 128,000 tokens
  Precision (native) ..... BF16 / FP16
  Bytes per parameter
    BF16 / FP16 ......... 2 bytes
    FP8 ................. 1 byte
    INT4 ................ 0.5 bytes

### 1.2  Minimum VRAM — Inference (weights only)

  BF16  :  405B × 2 bytes  =  ~810 GB
  FP8   :  405B × 1 byte   =  ~405 GB
  INT4  :  405B × 0.5 byte =  ~203 GB

  + KV cache at 128K context (BF16, 96 layers, 8 KV heads, 128 dim, batch=1):
      ≈  2 × 96 layers × 8 heads × 128 dim × 2 bytes × 128,000 tokens
      ≈  ~50–80 GB additional

  TOTAL for production BF16 inference (weights + KV cache) ≈  870–900 GB

### 1.3  GPU Memory Inventory — This Cluster

  ┌──────────────────────────────────────────────────────────────┐
  │  GPU            VRAM/card   GPUs/node   VRAM/node   Nodes   │
  ├──────────────────────────────────────────────────────────────┤
  │  NVIDIA H200    141 GB HBM3e    8        1,128 GB     2     │
  │  AMD MI350X     288 GB HBM3E    8        2,304 GB     2     │
  └──────────────────────────────────────────────────────────────┘

  NVIDIA pool (2 nodes):   2,256 GB total VRAM
  AMD pool    (2 nodes):   4,608 GB total VRAM
  Grand total  (4 workers): 6,864 GB GPU memory

  ► BF16 Llama 3.1 405B inference requires ~900 GB → fits on a SINGLE
    NVIDIA H200 node (1,128 GB).  H100 nodes (640 GB) would require 2 nodes.

  ► BF16 full fine-tuning of 405B requires ~3–5× model size in optimizer
    state + activations → roughly 3–5 TB → spans multiple nodes minimum.

  ► Full Tensor Parallel training across 4+ nodes requires all-reduce
    collectives at sub-ms latency → impossible without RDMA / InfiniBand
    or RoCE v2.  TCP/IP adds 30–100× latency overhead per collective.

### 1.4  Why High-Speed Interconnect Is Non-Negotiable

  During distributed training (e.g., FSDP, Megatron-LM, DeepSpeed ZeRO-3):

  ┌───────────────────────────────────────────────────────────────┐
  │  Operation          Frequency      Data Volume per Step       │
  ├───────────────────────────────────────────────────────────────┤
  │  All-Reduce grads   Every step     ~810 GB (BF16 model)       │
  │  KV-cache transfer  Every token    ~50–80 GB per request      │
  │  Tensor Parallel    Every layer    Activations × model dim    │
  │  Pipeline bubbles   Per microbatch Stage-boundary activations │
  └───────────────────────────────────────────────────────────────┘

  At 25 GbE (standard Ethernet):   3.1 GB/s → all-reduce takes ~260 s/step
  At 400 Gb/s InfiniBand HDR2:    50 GB/s  → all-reduce takes   ~16 s/step
  At 800 Gb/s InfiniBand NDR:    100 GB/s  → all-reduce takes    ~8 s/step
  With NVLink (intra-node):      900 GB/s  → bypasses PCIe bottleneck

  GPUDirect RDMA eliminates CPU copies entirely:
    Without: GPU → System RAM → RNIC → wire  (3 memory copies + CPU overhead)
    With:    GPU memory ←→ RNIC directly      (0 CPU copies, PCIe peer access)

---

## 2. Full Cluster Architecture

```
╔══════════════════════════════════════════════════════════════════════╗
║           OPENSHIFT CONTAINER PLATFORM 4.21 — GPU CLUSTER           ║
╚══════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │                      CONTROL PLANE (3 nodes)                    │
  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
  │  │   master-0   │  │   master-1   │  │   master-2   │          │
  │  │   etcd       │  │   etcd       │  │   etcd       │  (HA     │
  │  │   API server │  │   API server │  │   API server │   quorum)│
  │  │   scheduler  │  │   scheduler  │  │   scheduler  │          │
  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
  └─────────┼─────────────────┼─────────────────┼─────────────────-┘
            │                 │                 │
            └─────────────────┴────────┬────────┘
                                       │  OpenShift SDN / OVN-Kubernetes
         ┌─────────────────────────────┼──────────────────────────────┐
         │                             │                              │
  ┌──────┴──────────────────┐   ┌──────┴─────────────────────────────┴───┐
  │  NVIDIA WORKER POOL     │   │  AMD WORKER POOL                       │
  │  (2 × bare-metal nodes) │   │  (2 × bare-metal nodes)                │
  │                         │   │                                        │
  │  worker-nvidia-0        │   │  worker-amd-0                          │
  │  worker-nvidia-1        │   │  worker-amd-1                          │
  │                         │   │                                        │
  │  8× H200 141GB HBM3e    │   │  8× MI350X 288GB HBM3E                 │
  │  NVLink 4th gen         │   │  Infinity Fabric 4th gen               │
  │  ConnectX-7 RDMA NIC    │   │  PeerDirect RNIC (RoCE v2)             │
  └──────────┬──────────────┘   └─────────────────┬──────────────────────┘
             │                                     │
             │ InfiniBand HDR/NDR                  │ RoCE v2 (25/100/400 GbE)
             │                                     │
  ┌──────────┴─────────────────────────────────────┴──────────────────────┐
  │                     HIGH-SPEED FABRIC LAYER                           │
  │                                                                        │
  │   ┌──────────────────────┐         ┌──────────────────────┐           │
  │   │  Mellanox Quantum-2  │◄───────►│  Mellanox Quantum-2  │           │
  │   │  InfiniBand Switch   │  ISL    │  InfiniBand Switch   │           │
  │   │  (leaf/spine)        │  links  │  (leaf/spine)        │           │
  │   └──────────────────────┘         └──────────────────────┘           │
  │                                                                        │
  │   ┌──────────────────────┐                                             │
  │   │  Spectrum-X / SN     │  ← RoCE v2 leaf switch for AMD pool        │
  │   │  Ethernet Switch     │    (optional separate fabric or converged)  │
  │   └──────────────────────┘                                             │
  └────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Control Plane

```
  ┌─────────────────────────────────────────────────────────────────┐
  │  CONTROL PLANE NODE (×3, HA)                                    │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                  │
  │  OpenShift Control Components                                    │
  │  ├── kube-apiserver          (cluster state + admission)        │
  │  ├── etcd                    (distributed KV store, HA quorum)  │
  │  ├── kube-controller-manager (reconciliation loops)             │
  │  ├── kube-scheduler          (GPU resource-aware pod placement) │
  │  └── openshift-*             (OAuth, DNS, ingress, monitoring)  │
  │                                                                  │
  │  Operator Lifecycle Manager (OLM)                               │
  │  ├── CatalogSource: redhat-operator-index                       │
  │  ├── CatalogSource: certified-operators                         │
  │  └── Manages subscriptions for all GPU/NFD operators            │
  │                                                                  │
  │  Extended Resources Registered by Device Plugins:               │
  │  ├── nvidia.com/gpu         (NVIDIA GPU Operator)               │
  │  ├── nvidia.com/mig-*g.*gb  (MIG partitions, if enabled)        │
  │  ├── amd.com/gpu            (AMD GPU Operator / KMM)            │
  │  ├── rdma/rdma_shared_dev   (Network Operator SR-IOV)           │
  │  └── openshift.io/...       (NFD-labeled node selectors)        │
  │                                                                  │
  └─────────────────────────────────────────────────────────────────┘
```

The control plane does NOT run GPU workloads. Its scheduler uses GPU
extended resources, `nodeSelector`, `nodeAffinity`, and tolerations
generated by NFD labels to place pods on the correct worker pool.

---

## 4. NVIDIA Worker Stack — H200 + InfiniBand

### 4.1  Physical Node Layout

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  NVIDIA WORKER NODE (×2)                                             │
  │  (e.g., NVIDIA HGX H200 SXM5 8-GPU server)                          │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                       │
  │  CPU: 2× Intel Xeon Scalable / AMD EPYC (dual-socket)                │
  │  RAM: 1–2 TB DDR5 system memory                                      │
  │  PCIe: 5.0 x16 (GPU↔CPU, NIC↔CPU)                                   │
  │                                                                       │
  │  GPU Topology (NVLink Switch Fabric):                                 │
  │                                                                       │
  │    GPU0 ─── GPU1 ─── GPU2 ─── GPU3                                   │
  │     │    ╲╱          ╲╱    ╲╱   │                                    │
  │    NVLink  ×          ×    ×   NVLink                                │
  │     │    ╱╲          ╱╲    ╱╲   │                                    │
  │    GPU4 ─── GPU5 ─── GPU6 ─── GPU7                                   │
  │                                                                       │
  │    Each H200: 141 GB HBM3e, 4.8 TB/s HBM b/w, 700 W TDP             │
  │    NVLink 4: 900 GB/s total bidirectional per GPU                    │
  │    Total intra-node GPU b/w: 7.2 TB/s (all-to-all NVLink)           │
  │                                                                       │
  │  Network (ConnectX-7):                                                │
  │    2× Mellanox ConnectX-7 HDR/NDR RDMA NICs                          │
  │    Per NIC: 200 Gb/s NDR InfiniBand or 400 GbE                       │
  │    GPUDirect RDMA: GPU memory ↔ NIC via PCIe P2P (no CPU copy)       │
  │                                                                       │
  └──────────────────────────────────────────────────────────────────────┘
```

### 4.2  Operator Stack (NVIDIA)

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  NVIDIA WORKER NODE — SOFTWARE STACK                                 │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                       │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 1: Node Feature Discovery (NFD) Operator             │     │
  │  │  Namespace: openshift-nfd                                    │     │
  │  │                                                               │     │
  │  │  NodeFeatureDiscovery CR → NFD worker DaemonSet              │     │
  │  │  Discovers and labels:                                        │     │
  │  │    feature.node.kubernetes.io/pci-10de.present=true          │     │
  │  │      (PCI vendor 10de = NVIDIA)                              │     │
  │  │    feature.node.kubernetes.io/cpu-cpuid.AVX512F=true         │     │
  │  │    feature.node.kubernetes.io/kernel-version.full=5.14.x     │     │
  │  │    feature.node.kubernetes.io/memory-numa=true               │     │
  │  │    nvidia.com/gpu.present=true  (via GFD side-car)           │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                          │ node labels feed into                      │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 2: NVIDIA GPU Operator                                │     │
  │  │  Namespace: nvidia-gpu-operator                              │     │
  │  │  CRD: ClusterPolicy                                          │     │
  │  │                                                               │     │
  │  │  Manages DaemonSets:                                          │     │
  │  │    nvidia-driver-daemonset     ← GPU kernel driver (570.x)   │     │
  │  │    nvidia-container-toolkit    ← runtime hook (libnvidia-*)  │     │
  │  │    nvidia-device-plugin        ← k8s device plugin           │     │
  │  │    nvidia-dcgm-exporter        ← GPU telemetry / Prometheus  │     │
  │  │    gpu-feature-discovery       ← labels: gpu.count, memory   │     │
  │  │    nvidia-mig-manager          ← MIG slice management        │     │
  │  │    nvidia-cuda-validator       ← post-install CUDA smoke test│     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                          │ GPU driver installs nvidia-peermem         │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 3: NVIDIA Network Operator                            │     │
  │  │  Namespace: nvidia-network-operator                          │     │
  │  │  CRD: NicClusterPolicy                                       │     │
  │  │                                                               │     │
  │  │  Manages:                                                     │     │
  │  │    mofed-daemonset   ← Mellanox OFED driver (mlx5_ib, etc.)  │     │
  │  │    rdma-shared-dp    ← RDMA device plugin (rdma/hca_shared)  │     │
  │  │    sriov-device-plugin ← SR-IOV VF device plugin             │     │
  │  │    ib-kubernetes     ← InfiniBand k8s integration            │     │
  │  │    whereabouts-ipam  ← IP address management for secondary   │     │
  │  │                          networks                             │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                          │ MOFED + nvidia-peermem loaded              │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 4: GPUDirect-RDMA Configuration                      │     │
  │  │                                                               │     │
  │  │  Kernel modules loaded on each H200 node:                    │     │
  │  │    ib_core, mlx5_ib, mlx5_core   ← InfiniBand / ConnectX    │     │
  │  │    nvidia                         ← NVIDIA GPU driver        │     │
  │  │    nvidia-peermem                 ← P2P memory bridge        │     │
  │  │                                                               │     │
  │  │  nvidia-peermem registers itself with ib_core so the RDMA    │     │
  │  │  subsystem can perform PCIe peer-to-peer DMA directly         │     │
  │  │  between GPU BAR memory and ConnectX NIC, bypassing           │     │
  │  │  system RAM and CPU involvement entirely.                     │     │
  │  │                                                               │     │
  │  │  ClusterPolicy snippet enabling GPUDirect RDMA:              │     │
  │  │    driver:                                                    │     │
  │  │      rdma: true                                              │     │
  │  │    gds:                                                       │     │
  │  │      enabled: true                                           │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                                                                       │
  └──────────────────────────────────────────────────────────────────────┘
```

### 4.3  Data Path: GPU-to-GPU (inter-node, GPUDirect RDMA)

```
  Node A: worker-nvidia-0                Node B: worker-nvidia-1
  ┌─────────────────────────┐            ┌─────────────────────────┐
  │  GPU0 HBM3e             │            │  GPU0 HBM3e             │
  │  [model shard A]        │            │  [model shard B]        │
  │         │               │            │         ▲               │
  │   PCIe 5.0 P2P          │            │   PCIe 5.0 P2P          │
  │         │               │            │         │               │
  │  ConnectX-7 NIC         │            │  ConnectX-7 NIC         │
  │  (RDMA write/send)      │            │  (RDMA recv)            │
  └──────────┬──────────────┘            └────────────────────────-┘
             │                                       ▲
             │   InfiniBand NDR 400Gb/s (~50 GB/s)   │
             └──────────── Mellanox Switch ──────────┘
                          (Quantum-2 / NDR)

  No CPU copy. No system RAM traversal.
  Effective GPU-to-GPU b/w: ~45–50 GB/s per link pair
  Round-trip latency: ~1–2 µs (vs. 30–100 µs for TCP/IP)
```

---

## 5. AMD Worker Stack — MI350X + RoCE v2

### 5.1  Physical Node Layout

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  AMD WORKER NODE (×2)                                                │
  │  (e.g., AMD Instinct MI350X OAM Platform)                            │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                       │
  │  CPU: AMD EPYC Genoa / Turin (host CPUs, PCIe 5.0)                  │
  │  RAM: 1–2 TB DDR5 system memory                                      │
  │  Platform memory: 2.3 TB coherent, shared (platform-level)          │
  │                                                                       │
  │  GPU Topology (Infinity Fabric, fully connected mesh):               │
  │                                                                       │
  │    GPU0 ──IF── GPU1 ──IF── GPU2 ──IF── GPU3                         │
  │     │  ╲      ╱  │  ╲      ╱  │  ╲      ╱  │                        │
  │     IF   ╲╱╱╲╱   IF  ╲╱╱╲╱   IF  ╲╱╱╲╱   IF  ← 7 IF links/GPU    │
  │     │   ╱╲  ╱╲   │  ╱╲  ╱╲   │  ╱╲  ╱╲   │      @153.6 GB/s bidir │
  │    GPU4 ──IF── GPU5 ──IF── GPU6 ──IF── GPU7                         │
  │                                                                       │
  │    Each MI350X: 288 GB HBM3E, 8 TB/s HBM b/w (est.), CDNA4 arch     │
  │    Infinity Fabric 4th gen: 7×153.6 GB/s = 1.075 TB/s per GPU       │
  │    8 XCDs per GPU, 32 CUs per XCD = 256 CUs total                   │
  │                                                                       │
  │  Network (PeerDirect NICs):                                           │
  │    2× RoCE v2 capable NICs (100/400 GbE)                             │
  │    AMD PeerDirect: GPU memory ↔ RNIC via PCIe P2P                   │
  │    Protocol: RoCEv2 (UDP/IP encapsulated RDMA verbs)                 │
  │    ECN + DCQCN for lossless congestion control                        │
  │                                                                       │
  └──────────────────────────────────────────────────────────────────────┘
```

### 5.2  Operator Stack (AMD)

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  AMD WORKER NODE — SOFTWARE STACK                                    │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                       │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 1: Node Feature Discovery (NFD) Operator             │     │
  │  │  Namespace: openshift-nfd  (same NFD instance as NVIDIA)    │     │
  │  │                                                               │     │
  │  │  Auto-discovers AMD GPU hardware, labels nodes with:         │     │
  │  │    feature.node.kubernetes.io/pci-1002.present=true          │     │
  │  │      (PCI vendor 1002 = AMD)                                 │     │
  │  │    feature.node.kubernetes.io/pci-1002_687f.present=true     │     │
  │  │      (device ID for MI350X family)                           │     │
  │  │    feature.node.kubernetes.io/cpu-cpuid.XSAVE=true           │     │
  │  │    feature.node.kubernetes.io/kernel-selinux.enabled=true    │     │
  │  │                                                               │     │
  │  │  NodeFeature CR (per-node, reported by NFD worker):          │     │
  │  │    labels discovered via:                                     │     │
  │  │      - PCI device scanner                                    │     │
  │  │      - CPUID intrinsics                                       │     │
  │  │      - Kernel source / feature flags                         │     │
  │  │      - Custom NodeFeatureRule CRs (operator-injected)        │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                          │ node labels used as selector               │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 2: Kernel Module Management (KMM) Operator           │     │
  │  │  Namespace: openshift-kmm                                    │     │
  │  │  CRD: Module                                                  │     │
  │  │                                                               │     │
  │  │  Responsibilities:                                            │     │
  │  │    Build: Compiles out-of-tree kernel modules inside         │     │
  │  │           cluster (Module.spec.moduleLoader.build)           │     │
  │  │    Sign:  Signs kernel modules for Secure Boot compliance    │     │
  │  │           (Module.spec.moduleLoader.sign)                    │     │
  │  │    Load:  DaemonSet loads amdgpu.ko onto matching nodes      │     │
  │  │    Unload: Graceful teardown on node drain                   │     │
  │  │    Upgrade: Handles kernel version transitions w/ DTK        │     │
  │  │             (Driver Toolkit container image)                  │     │
  │  │                                                               │     │
  │  │  Module CR → kmod-agent DaemonSet on AMD nodes               │     │
  │  │  Module CR → worker Job (builds amdgpu.ko in cluster)        │     │
  │  │  Hub/Spoke: Supports multi-cluster module management         │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                          │ amdgpu.ko loaded by KMM                    │
  │  ┌─────────────────────────────────────────────────────────────┐     │
  │  │  Layer 3: AMD GPU Operator                                   │     │
  │  │  Namespace: amd-gpu-operator                                 │     │
  │  │  CRD: DeviceConfig  (via Device Config Manager / DCM)        │     │
  │  │                                                               │     │
  │  │  DeviceConfig CR fields:                                      │     │
  │  │    spec.driver                                                │     │
  │  │      image: docker.io/rocm/driver:6.x                        │     │
  │  │      version: "6.x.x"                                        │     │
  │  │    spec.devicePlugin                                          │     │
  │  │      devicePluginImage: rocm/k8s-device-plugin               │     │
  │  │    spec.nodeSelector                                          │     │
  │  │      feature.node.kubernetes.io/pci-1002.present: "true"     │     │
  │  │                                                               │     │
  │  │  Reconciler deploys:                                          │     │
  │  │    amd-gpu-device-plugin DaemonSet → registers amd.com/gpu   │     │
  │  │    amd-smi exporter DaemonSet      → GPU telemetry           │     │
  │  │    ROCm runtime container toolkit  → hook into CRI-O         │     │
  │  │    node-labeller DaemonSet         → GPU model labels        │     │
  │  └─────────────────────────────────────────────────────────────┘     │
  │                                                                       │
  └──────────────────────────────────────────────────────────────────────┘
```

### 5.3  RoCE v2 Data Path (inter-node)

```
  Node A: worker-amd-0                   Node B: worker-amd-1
  ┌─────────────────────────┐            ┌─────────────────────────┐
  │  MI350X GPU             │            │  MI350X GPU             │
  │  [model shard A]        │            │  [model shard B]        │
  │         │               │            │         ▲               │
  │   PCIe 5.0 P2P          │            │   PCIe 5.0 P2P          │
  │  (AMD PeerDirect)       │            │  (AMD PeerDirect)       │
  │         │               │            │         │               │
  │  RoCE v2 NIC            │            │  RoCE v2 NIC            │
  │  (UDP/RDMA send)        │            │  (RDMA recv)            │
  └──────────┬──────────────┘            └─────────────────────────┘
             │                                       ▲
             │   100/400 GbE RoCE v2 (DCQCN/ECN)    │
             └──────── Mellanox Spectrum-X ──────────┘
                       or SN5000 Ethernet Switch

  RoCE v2 = RDMA verbs over UDP/IPv4 or IPv6
  No InfiniBand hardware required; leverages existing Ethernet infrastructure
  Lossless fabric required: PFC (Priority Flow Control) + DCQCN
  Effective GPU-to-GPU b/w: ~45 GB/s per link at 400 GbE
```

---

## 6. High-Speed Networking Fabric

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  NETWORKING FABRIC — FULL TOPOLOGY                                   │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                       │
  │  NVIDIA / InfiniBand Fabric                                           │
  │  ─────────────────────────────────────────────────────────────────   │
  │                                                                       │
  │    worker-nvidia-0 ──[NDR 400Gb IB]── Quantum-2 Leaf 1              │
  │      ├── ConnectX-7 NIC port 0 ──────► switch port 1                │
  │      └── ConnectX-7 NIC port 1 ──────► switch port 2  (bonded/ECMP) │
  │                                                                       │
  │    worker-nvidia-1 ──[NDR 400Gb IB]── Quantum-2 Leaf 1              │
  │      ├── ConnectX-7 NIC port 0 ──────► switch port 3                │
  │      └── ConnectX-7 NIC port 1 ──────► switch port 4                │
  │                                                                       │
  │    Quantum-2 Leaf 1 ──[ISL 800Gb]──► Quantum-2 Spine (optional)     │
  │    (scale-out: add leaves, spine tier for 1000+ GPU clusters)        │
  │                                                                       │
  │  AMD / RoCE v2 Fabric                                                 │
  │  ─────────────────────────────────────────────────────────────────   │
  │                                                                       │
  │    worker-amd-0 ──[400GbE RoCE v2]── Spectrum-X SN5600              │
  │      ├── PeerDirect NIC port 0 ──────► switch port 1                │
  │      └── PeerDirect NIC port 1 ──────► switch port 2                │
  │                                                                       │
  │    worker-amd-1 ──[400GbE RoCE v2]── Spectrum-X SN5600              │
  │      ├── PeerDirect NIC port 0 ──────► switch port 3                │
  │      └── PeerDirect NIC port 1 ──────► switch port 4                │
  │                                                                       │
  │    Required fabric config for RoCE v2:                               │
  │      PFC (Priority Flow Control, class 3)  ← lossless               │
  │      DCQCN (Data Center QCN)               ← congestion control      │
  │      ECN (Explicit Congestion Notification)← early signal            │
  │      MTU 4200+ for RoCE efficiency                                   │
  │      Jumbo frames enabled (9000 bytes)                               │
  │                                                                       │
  │  Management / Storage Fabric (separate, standard Ethernet)           │
  │  ─────────────────────────────────────────────────────────────────   │
  │    25 GbE to standard ToR switch → OVN-K overlay / OpenShift SDN    │
  │    iSCSI / NFS / NVMe-oF for persistent storage (ODF, Ceph)          │
  │                                                                       │
  └──────────────────────────────────────────────────────────────────────┘
```

---

## 7. Operator Architecture & Dependency Graph

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  OPERATOR DEPENDENCY GRAPH                                           │
  └──────────────────────────────────────────────────────────────────────┘

  [OLM: Operator Lifecycle Manager]
          │
          ├── Subscription: node-feature-discovery-operator
          │         │
          │         └─► NFD Operator (openshift-nfd)
          │               │
          │               ├── NodeFeatureDiscovery CR
          │               ├── NFD Worker DaemonSet     → label nodes
          │               └── NodeFeatureRule CRs      → custom rules
          │
          │              Labels flow to → all GPU operators below
          │
          ├── Subscription: gpu-operator-certified          [NVIDIA path]
          │         │
          │         └─► NVIDIA GPU Operator (nvidia-gpu-operator)
          │               │
          │               ├── ClusterPolicy CR
          │               │     ├── driver.enabled: true
          │               │     ├── driver.rdma: true          ← GPUDirect
          │               │     ├── devicePlugin.enabled: true
          │               │     ├── dcgmExporter.enabled: true
          │               │     └── gfd.enabled: true
          │               └─► DaemonSets (per H200 node)
          │
          ├── Subscription: network-operator               [NVIDIA path]
          │         │
          │         └─► NVIDIA Network Operator (nvidia-network-operator)
          │               │
          │               ├── NicClusterPolicy CR
          │               │     ├── ofedDriver.image: mofed:x.y
          │               │     ├── rdmaSharedDevicePlugin.enabled
          │               │     └── sriovDevicePlugin.enabled
          │               └─► DaemonSets (MOFED, RDMA DP, SR-IOV DP)
          │
          │              nvidia-peermem loaded → GPUDirect RDMA active
          │
          ├── Subscription: kernel-module-management        [AMD path]
          │         │
          │         └─► KMM Operator (openshift-kmm)
          │               │
          │               ├── Module CR (amdgpu)
          │               │     ├── moduleLoader.build.buildArgs
          │               │     ├── moduleLoader.sign.keySecret
          │               │     └── selector: pci-1002.present=true
          │               └─► kmod-agent DaemonSet + build Jobs
          │
          └── Subscription: amd-gpu-operator               [AMD path]
                    │
                    └─► AMD GPU Operator / DCM (amd-gpu-operator)
                          │
                          ├── DeviceConfig CR
                          │     ├── driver.image: rocm/driver:6.x
                          │     ├── devicePlugin.image: rocm/k8s-device-plugin
                          │     └── nodeSelector: pci-1002.present=true
                          └─► DaemonSets (device-plugin, node-labeller, amd-smi)
```

---

## 8. Key CRD Configurations (YAML)

### 8.1  NodeFeatureDiscovery — NFD Instance

```yaml
apiVersion: nfd.openshift.io/v1
kind: NodeFeatureDiscovery
metadata:
  name: nfd-instance
  namespace: openshift-nfd
spec:
  operand:
    image: registry.redhat.io/openshift4/ose-node-feature-discovery:v4.21
    imagePullPolicy: Always
  workerConfig:
    configData: |
      core:
        sleepInterval: "60s"
      sources:
        pci:
          deviceClassWhitelist:
            - "0302"   # 3D Controller (GPU class)
            - "0300"   # VGA compatible (GPU class)
          deviceLabelFields:
            - vendor    # 10de = NVIDIA, 1002 = AMD
            - device
        kernel:
          kConfigOpts:
            - "CONFIG_INFINIBAND"
            - "CONFIG_RDMA_RXE"
        usb:
          deviceClassWhitelist:
            - "ff"
```

### 8.2  ClusterPolicy — NVIDIA GPU Operator (GPUDirect RDMA enabled)

```yaml
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: gpu-cluster-policy
spec:
  operator:
    defaultRuntime: crio
    runtimeClass: nvidia
  driver:
    enabled: true
    image: nvcr.io/nvidia/driver
    version: "570.00.00"
    rdma:
      enabled: true          # ← loads nvidia-peermem
      useHostMofed: false    # ← MOFED from Network Operator
  gds:
    enabled: true            # ← GPUDirect Storage
  devicePlugin:
    enabled: true
    config:
      name: time-slicing-config
  dcgmExporter:
    enabled: true
    serviceMonitor:
      enabled: true
  gfd:
    enabled: true
  mig:
    strategy: none           # change to "single" or "mixed" to enable MIG
  nodeStatusExporter:
    enabled: true
  toolkit:
    enabled: true
    installDir: /usr/local/nvidia
```

### 8.3  NicClusterPolicy — NVIDIA Network Operator

```yaml
apiVersion: mellanox.com/v1alpha1
kind: NicClusterPolicy
metadata:
  name: nic-cluster-policy
spec:
  ofedDriver:
    image: nvcr.io/nvstaging/mellanox/mofed
    repository: ""
    version: "23.10-1.1.9.0"
    upgradePolicy:
      autoUpgrade: true
      drain:
        enable: true
        force: false
        podSelector: ""
        timeoutSeconds: 300
  rdmaSharedDevicePlugin:
    image: nvcr.io/nvidia/cloud-native/k8s-rdma-shared-dev-plugin
    version: v1.4.0
    config: |
      {
        "configList": [{
          "resourceName": "hca_shared_devices_a",
          "rdmaHcaMax": 63,
          "selectors": {
            "vendors": ["15b3"],
            "deviceIDs": ["101b"],
            "ifNames": ["ib0", "ib1"]
          }
        }]
      }
  sriovDevicePlugin:
    image: ghcr.io/k8snetworkplumbingwg/sriov-network-device-plugin
    version: v3.6.2
    config: |
      {
        "resourceList": [{
          "resourceName": "mlnx_sriov_rdma",
          "resourcePrefix": "nvidia.com",
          "selectors": {
            "vendors": ["15b3"],
            "devices": ["101a"],
            "drivers": ["mlx5_core"],
            "pciAddresses": []
          }
        }]
      }
  secondaryNetwork:
    cniPlugins:
      image: ghcr.io/k8snetworkplumbingwg/plugins
      version: v1.4.0
    multus:
      image: ghcr.io/k8snetworkplumbingwg/multus-cni
      version: v4.0.2
    ipamPlugin:
      image: nvcr.io/nvidia/cloud-native/whereabouts
      version: v0.7.0
```

### 8.4  Module CR — KMM (AMD amdgpu kernel module)

```yaml
apiVersion: kmm.sigs.x-k8s.io/v1beta1
kind: Module
metadata:
  name: amdgpu
  namespace: openshift-kmm
spec:
  moduleLoader:
    container:
      modprobe:
        moduleName: amdgpu
        dirName: /opt
        parameters:
          - ip_tunnels=1
          - gpu_recovery=1
      kernelMappings:
        - regexp: '^.*\.x86_64$'
          containerImage: quay.io/amdgpu-driver/amdgpu:latest-${KERNEL_FULL_VERSION}
          build:
            buildArgs:
              - name: KERNEL_VERSION
                value: ${KERNEL_FULL_VERSION}
              - name: DTK_AUTO
                value: ${DTK_AUTO}
            dockerfileConfigMap:
              name: amdgpu-dockerfile
          sign:
            certSecret:
              name: signing-key-secret
            keySecret:
              name: signing-key-secret
            filesToSign:
              - /opt/lib/modules/${KERNEL_FULL_VERSION}/amdgpu.ko
  devicePlugin:
    container:
      image: docker.io/rocm/k8s-device-plugin:latest
      env:
        - name: NUMBER_OF_DEVICES
          value: "8"
  imageRepoSecret:
    name: registry-pull-secret
  selector:
    feature.node.kubernetes.io/pci-1002.present: "true"
```

### 8.5  DeviceConfig CR — AMD GPU Operator (DCM)

```yaml
apiVersion: amd.com/v1alpha1
kind: DeviceConfig
metadata:
  name: amd-gpu-config
  namespace: amd-gpu-operator
spec:
  driver:
    enable: true
    image: "docker.io/rocm/driver"
    version: "6.3.0"
    imageRegistrySecret:
      name: amdgpu-registry-secret
  devicePlugin:
    enable: true
    devicePluginImage: "docker.io/rocm/k8s-device-plugin:latest"
    enableNodeLabeller: true
  metricsExporter:
    enable: true
    serviceMonitor:
      enable: true
      namespace: openshift-monitoring
  selector:
    feature.node.kubernetes.io/pci-1002.present: "true"
  commonConfig:
    initContainerImage: "busybox:latest"
```

### 8.6  Sample AI Workload Pod — Llama 3.1 405B Inference (NVIDIA)

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: llama-405b-inference
  namespace: ai-workloads
spec:
  runtimeClassName: nvidia
  nodeSelector:
    nvidia.com/gpu.product: NVIDIA-H200
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
  containers:
    - name: vllm-server
      image: vllm/vllm-openai:latest
      command:
        - python3
        - -m
        - vllm.entrypoints.openai.api_server
        - --model=meta-llama/Llama-3.1-405B-Instruct
        - --tensor-parallel-size=8
        - --dtype=bfloat16
        - --max-model-len=65536
      resources:
        limits:
          nvidia.com/gpu: "8"                  # all 8 H200s on this node
          rdma/hca_shared_devices_a: "1"        # RDMA device for GPUDirect
          memory: "512Gi"
          cpu: "64"
      volumeMounts:
        - name: model-weights
          mountPath: /models
        - name: shm
          mountPath: /dev/shm
  volumes:
    - name: shm
      emptyDir:
        medium: Memory
        sizeLimit: 200Gi                         # shared mem for NVLink comms
    - name: model-weights
      persistentVolumeClaim:
        claimName: llama-405b-pvc
```

---

## 9. Memory & Bandwidth Math

### 9.1  Why NVLink Matters (Intra-Node)

```
  Tensor Parallelism on 8× H200 (single node, Llama 3.1 405B):

  Attention head split across 8 GPUs:
    Each GPU holds 1/8 of attention heads
    After attention compute: all-reduce required across 8 GPUs

  Activation volume per all-reduce (seq_len=4096, hidden=16384, BF16):
    = 4096 tokens × 16384 dim × 2 bytes = 134 MB

  Over PCIe 5.0 x16 (64 GB/s):     134 MB / 64 GB/s = ~2.1 ms
  Over NVLink 4.0  (900 GB/s):      134 MB / 900 GB/s = ~0.15 ms

  NVLink is ~14× faster intra-node → 14× less stall per transformer layer
  For 126 layers in 405B: 126 × 1.95ms saved = ~246ms per forward pass saved
```

### 9.2  Why InfiniBand Matters (Inter-Node)

```
  Pipeline Parallel training, 2-node (16× H200):

  Micro-batch activation tensor (layer boundary transfer):
    seq_len=2048, hidden=16384, BF16 = 67 MB per micro-batch

  At 25 GbE (3.1 GB/s):   67 MB / 3.1 GB/s   = ~21 ms per bubble
  At 400Gb IB (50 GB/s):  67 MB / 50 GB/s    = ~1.3 ms per bubble
  Speedup: ~16×

  With GPUDirect RDMA (vs. CPU-copy):
    CPU copy path: GPU DMA → pinned CPU buf → kernel → NIC = 3 memcpys
    GPUDirect RDMA:  GPU BAR → NIC directly                = 0 memcpys
    CPU utilization drops from ~30% to ~2% on network path
```

### 9.3  AMD MI350X Aggregate Cluster Bandwidth

```
  Per MI350X node (8 GPUs):
    Intra-node Infinity Fabric: 7 links × 153.6 GB/s = 1.075 TB/s per GPU
    Total platform intra-node b/w: ~8.6 TB/s (full mesh)
    HBM3E per GPU: 8 TB/s (est.)
    Total platform HBM b/w: 64 TB/s

  Per MI350X node to fabric:
    2× 400 GbE RoCE v2 NICs → 100 GB/s inter-node
    AMD PeerDirect bypasses CPU → full 100 GB/s available to GPU

  2-node AMD pool:
    Total GPU VRAM: 4,608 GB (2 × 8 × 288 GB)
    → Can serve BF16 Llama 3.1 405B with ~3.7TB headroom for KV cache
    → Can support 10+ concurrent 405B inference sessions (tensor parallel)
```

---

## 10. Summary — Why This Infrastructure Is Justified

```
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  REQUIREMENT TRACEABILITY: Llama 3.1 405B → Hardware Decisions      ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Model requirement           → Hardware / Software response          ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  ~810 GB BF16 weights        → 8× H200 (1,128 GB) or                ║
  ║                                8× MI350X (2,304 GB)                  ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Tensor/pipeline parallelism → NVLink 4 (900 GB/s) intra-node        ║
  ║  across GPUs                   Infinity Fabric (1.07 TB/s) intra-node║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Multi-node all-reduce       → InfiniBand NDR 400Gb/s (NVIDIA)       ║
  ║  (ZeRO-3, FSDP, Megatron)     RoCE v2 400GbE (AMD)                  ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Zero-copy GPU↔NIC transfers → GPUDirect RDMA (nvidia-peermem)       ║
  ║  (avoid CPU bottleneck)        AMD PeerDirect                         ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Automated driver lifecycle  → NVIDIA GPU Operator (ClusterPolicy)   ║
  ║  on Kubernetes/OpenShift       KMM Operator (Module CR)               ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Hardware discovery &        → Node Feature Discovery (NFD)          ║
  ║  node labeling                 NodeFeatureDiscovery CR                ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  Fabric driver management    → NVIDIA Network Operator               ║
  ║  (MOFED, RDMA device plugin)   NicClusterPolicy CR                   ║
  ╠══════════════════════════════════════════════════════════════════════╣
  ║  AMD ROCm kernel module      → KMM Operator + AMD GPU Operator        ║
  ║  build/sign/load on OCP        Module CR + DeviceConfig CR            ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

---

## Reference Sources

Red Hat OpenShift 4.21 Documentation:
  - Node Feature Discovery Operator:
    https://docs.redhat.com/en/documentation/openshift_container_platform/4.21/html-single/specialized_hardware_and_driver_enablement/#installing-the-node-feature-discovery-operator_node-feature-discovery-operator
  - NVIDIA GPU Architecture:
    https://docs.redhat.com/en/documentation/openshift_container_platform/4.21/html/hardware_accelerators/nvidia-gpu-architecture
  - AMD GPU Operator:
    https://docs.redhat.com/en/documentation/openshift_container_platform/4.21/html/hardware_accelerators/amd-gpu-operator
  - Kernel Module Management Operator:
    https://docs.redhat.com/en/documentation/openshift_container_platform/4.21/html-single/specialized_hardware_and_driver_enablement/#kmm-install_kernel-module-management-operator
  - RDMA / GPUDirect RDMA:
    https://docs.redhat.com/en/documentation/openshift_container_platform/4.21/html-single/specialized_hardware_and_driver_enablement/#rdma-remote-direct-memory-access

NVIDIA:
  - GPUDirect RDMA & GPU Operator:
    https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-rdma.html
  - NVIDIA Network Operator (GitHub):
    https://github.com/Mellanox/network-operator
  - Llama 3.1 405B on H200:
    https://developer.nvidia.com/blog/boosting-llama-3-1-405b-performance-by-up-to-44-with-nvidia-tensorrt-model-optimizer-on-nvidia-h200-gpus/
  - GPUDirect RDMA on OpenShift AI:
    https://developers.redhat.com/articles/2025/04/29/accelerate-model-training-openshift-ai-nvidia-gpudirect-rdma

AMD:
  - MI350X GPU Product Page:
    https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html
  - MI350X GPU Datasheet:
    https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi350x-gpu-brochure.pdf
  - AMD GPU Operator (Instinct Docs):
    https://instinct.docs.amd.com/projects/gpu-operator/en/latest/overview.html
  - AMD GPU Operator on OpenShift (OLM):
    https://instinct.docs.amd.com/projects/gpu-operator/en/main/installation/openshift-olm.html

Meta / Hugging Face:
  - Llama 3.1 Model Card:
    https://huggingface.co/blog/llama31

---
*Generated: April 2026 | OpenShift 4.21 | Llama 3.1 405B reference*
