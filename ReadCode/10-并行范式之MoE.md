# 10-并行范式之 MoE

## 一、本篇概览

Mixture-of-Experts(混合专家,MoE)是 DeepSpeed 三种并行范式中负责"沿专家维稀疏激活"的那一档:它把一层 FFN 复制成 N 份独立参数的 expert,再由一个轻量 `TopKGate` 为每个 token 选出 top-k 个 expert 路由,从而让模型参数量随 expert 数线性增长、而单 token 的算力开销基本不变。Switch Transformer 用这套机制把参数做到 1.6T,而计算量却只相当于一个 10B 的稠密模型。MoE 的训练难点不在"算",而在"路由":如何在分布式的 expert parallel(EP)组里做 token 的 all-to-all 派发与回收、如何用 capacity 防止单 expert 被打爆、如何用 Random Token Selection 消除 token 选择偏置以稳定收敛、如何让 expert 参数走与稠密参数不同的 data-parallel 通信组——这些正是 `deepspeed/moe/` 这套模块要解决的。

本篇聚焦 `deepspeed/moe/` 目录,承接 [01-总览](./01-总览-架构与设计理念.md) 中"三大并行轴"的全局视角,与 [09-Pipeline](./09-并行范式之Pipeline.md)(深度轴)、[11-Sequence Parallel](./)(序列轴)、[04-ZeRO](./04-ZeRO内存优化.md)(显存轴)互为补充。MoE 与 ZeRO 的协同点很微妙:expert 参数走 expert-data-parallel 组(只在复制 expert 的 rank 间 reduce),而稠密参数走普通 data-parallel 组,DeepSpeed 用 `configure_moe_param_groups` 把两类参数拆进不同的 optimizer param group,再让 ZeRO stage-1/2 为每个 group 维护一条独立的 `real_dp_process_group`。

图 10-1:本篇在 DeepSpeed 三种并行范式中的位置。

```mermaid
flowchart LR
    P1["PP 沿深度切层"] --> P2["MoE 沿专家切路由"]
    P2 --> P3["SP 沿序列切 token"]
    P2 -. "稀疏激活 + EP 通信" .-> MOE["本篇 MoE"]
    style MOE fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px
```

### 关键概念速览

| 概念 | 一句话定位 | 源码位置 |
|---|---|---|
| `MoE` | 顶层 `nn.Module`,组合 `TopKGate` + `Experts`,支持 residual/tutel/expert-TP | `deepspeed/moe/layer.py` |
| `MOELayer` | 实现 GShard Algorithm 2 的执行器:gate → dispatch → all-to-all → experts → all-to-all → combine | `deepspeed/moe/sharded_moe.py` |
| `TopKGate` | 路由门控,封装 top1/top2/topK gating、noisy gate、Random Token Selection、capacity | `deepspeed/moe/sharded_moe.py` |
| `Experts` | 把同一 expert `deepcopy` N 份的容器,标记 `allreduce=False` 让 ZeRO 走 EP 组 | `deepspeed/moe/experts.py` |
| `_AllToAll` | EP 派发/回收的自定义 autograd,前后向对称 | `deepspeed/moe/sharded_moe.py` |
| `drop_tokens` / `gather_tokens` | expert-TP 与非 expert-TP 协同时去重/补全 token 的通信原语 | `deepspeed/moe/mappings.py` |
| `GroupedExperts` | 新一代 fused expert,用 `torch._grouped_mm` 做分组 GEMM(SwiGLU) | `deepspeed/moe/ep_experts.py` |
| `TokenChoiceTopKRouter` | DeepSeek-V3 风格 router,支持 sigmoid/softmax、node-limited 路由、auxiliary-loss-free bias | `deepspeed/moe/ep_router.py` |
| `PR-MoE` | Pyramid-Residual MoE,每层 expert 数不同 + 残差分支,参数效率提升 3x | `deepspeed/moe/layer.py` |
| `configure_moe_param_groups` | 把 expert / 非 expert 参数拆进不同 optimizer group,供 ZeRO 区分 dp 组 | `deepspeed/moe/utils.py` |

---

## 二、架构与设计原理

### 2.1 MoE 模块拓扑

图 10-2:`MoE` 层的内部组合关系——门控决定路由,`MOELayer` 负责派发/回收,`Experts` 负责本地计算。

```mermaid
flowchart TB
    In["输入 hidden_states"] --> Top["TopKGate"]
    Top -- "logits → topk + capacity + l_aux" --> Gate["门控决策 mask/weights"]
    Gate -- "dispatch_mask" --> Dispatch["einsum sec,sm->ecm 重排"]
    Dispatch -- "drop_tokens 可选" --> A2A1["第一次 AllToAll 派发"]
    A2A1 -- "gecm" --> Exp["Experts 本地前向"]
    Exp -- "ecm" --> A2A2["第二次 AllToAll 回收"]
    A2A2 -- "gather_tokens 可选" --> Comb["einsum sec,ecm->sm 合并"]
    Comb --> Out["输出"]
    style Top fill:#fff9c4,stroke:#f9a825
    style Exp fill:#e8f5e9,stroke:#388e3c
    style A2A1 fill:#e3f2fd,stroke:#1976d2
    style A2A2 fill:#e3f2fd,stroke:#1976d2
```

整条链路对应 GShard 论文的 Algorithm 2:输入先被 `TopKGate` 算成 `(S, E)` 的 routing 决策,再被 `einsum("sec,sm->ecm")` 重排成"按 expert 分桶"的 `(E, C, M)` 张量(`E`=专家数、`C`=capacity、`M`=hidden);两次 `_AllToAll` 把"按 token 看 expert"翻成"按 expert 看 token";`Experts` 在每个 expert 的桶内做前向;最后 `einsum("sec,ecm->sm")` 把结果按 routing 权重合并回 `(S, M)`。

### 2.2 类继承与组装关系

图 10-3:MoE 核心类的继承与组合关系。

```mermaid
classDiagram
    class nn_Module {
        +forward()
    }
    class MoE {
        +hidden_size
        +num_experts
        +ep_size
        +num_local_experts
        +use_residual
        +deepspeed_moe: MOELayer
        +mlp: nn.Module
        +coefficient: nn.Linear
        +set_deepspeed_parallelness()
        +_create_process_groups()
        +forward()
    }
    class MOELayer {
        +gate: TopKGate
        +experts: Experts
        +ep_group
        +ep_size
        +num_local_experts
        +use_tutel
        +l_aux
        +exp_counts
        +_set_ep_group()
        +forward()
    }
    class TopKGate {
        +wg: nn.Linear
        +k
        +capacity_factor
        +noisy_gate_policy
        +drop_tokens
        +use_rts
        +ep_group
        +forward()
    }
    class Experts {
        +deepspeed_experts: nn.ModuleList
        +num_local_experts
        +forward()
    }
    class GroupedExperts {
        +w1, w2, w3: nn.Parameter
        +use_grouped_mm
        +forward()
    }
    class TokenChoiceTopKRouter {
        +gate: nn.Linear
        +top_k
        +num_expert_groups
        +num_limited_groups
        +e_score_correction_bias
        +forward()
    }
    nn_Module <|-- MoE
    nn_Module <|-- MOELayer
    nn_Module <|-- TopKGate
    nn_Module <|-- Experts
    nn_Module <|-- GroupedExperts
    nn_Module <|-- TokenChoiceTopKRouter
    MoE *-- MOELayer : deepspeed_moe
    MOELayer *-- TopKGate : gate
    MOELayer *-- Experts : experts
    MoE o-- nn_Module : mlp 残差分支
```

`MoE` 是面向用户的薄壳:它在构造时算出 `num_local_experts = num_experts // ep_size`,把 `Expert` deepcopy 出 `num_local_experts` 份塞进 `Experts`,再用 `TopKGate + Experts` 拼一个 `MOELayer`。`use_residual=True` 时会额外保留一份原 `expert` 作为 dense 残差分支,并加一个 2 维线性 `coefficient` 做 softmax 加权混合(PR-MoE 的 R)。`GroupedExperts` 与 `TokenChoiceTopKRouter` 属于新一代 AutoEP 路径,与经典 `Experts`/`TopKGate` 并存,后者走 `MOELayer` 的 all-to-all,前者走 `torch._grouped_mm` + `_permute`。

### 2.3 EP 通信原语

图 10-4:expert-parallel 下 token 在 rank 间的派发与回收流程。

```mermaid
flowchart LR
    subgraph Local["本地 rank (ep_size=N)"]
        L0["本地所有 token 的 dispatch_mask\n(S, E, C)"] --> L1["einsum sec,sm -> ecm\n本地按 expert 分桶"]
    end
    L1 -- "可能 drop_tokens 去 TP 重复" --> A2A1["_AllToAll.forward\nall_to_all_single"]
    A2A1 --> R0["收到 (E_local, C, M)\n每个 rank 只剩自己的 expert 对应的桶"]
    R0 --> EXP["Experts.forward\n按 num_local_experts chunk 后逐个跑"]
    EXP --> R1["expert_output (E_local, C, M)"]
    R1 --> A2A2["_AllToAll.forward\nall_to_all_single 把结果送回原 rank"]
    A2A2 --> L2["回到 (E, C, M)\neinsum sec,ecm -> sm 合并"]
    L2 --> Out["输出 (S, M)"]
    style A2A1 fill:#e3f2fd,stroke:#1976d2
    style A2A2 fill:#e3f2fd,stroke:#1976d2
    style EXP fill:#e8f5e9,stroke:#388e3c
```

EP 的核心是两次对称的 `_AllToAll`:`all_to_all_single` 把第 i 段(对应第 i 个 rank 的 expert)发给第 i 个 rank。前向把"按 token 看 expert"翻成"按 expert 看 token",反向因为 `_AllToAll.backward` 又调一次 `_AllToAll.apply`,天然把梯度沿原路送回。`drop_tokens`/`gather_tokens`(`mappings.py`)只在 expert 与非 expert 都开了 tensor-parallel 时才介入:派发前先丢掉 TP 各 rank 上的重复 token 把通信量减半,回收后再 `all_gather` 补回来。

### 2.4 五种并行组合

DeepSpeed MoE 支持五种并行组合(E=Expert、D=Data、Z=ZeRO、M=Model/TP、Off=Offload),来源 [mixture-of-experts.md](file:///workspace/docs/_tutorials/mixture-of-experts.md):

| 简称 | 组合 | 收益 |
|---|---|---|
| E | Expert | 靠加 expert 数扩模型规模 |
| E + D | Expert + Data | 多 DP 组扩吞吐 |
| E + Z | Expert + ZeRO data | 切非 expert 参数,支撑更大 base 模型 |
| E + D + M | Expert + Data + Model(TP) | 大 hidden、比 E+Z 更大 |
| E + Z-Off + M | Expert + ZeRO-Offload + Model | 同时用 GPU+CPU 显存,小卡数跑大 MoE |

实现上,`MoE._create_process_groups` 在 `groups._create_expert_and_data_parallel` 里把 EP 组与 ED(expert-data-parallel)组一起建出来:EP 组里 rank 持有不同 expert,ED 组里 rank 持有相同 expert 副本、负责梯度 all-reduce。`enable_expert_tensor_parallelism=True` 时改走 `_create_expert_data_and_model_parallel`,把每个 expert 再沿 model 维切开。

### 2.5 设计权衡

**为何要 capacity。** MoE 的负载天然不均:热门 expert 会被大量 token 命中。若无上限,一个 expert 可能要处理整个 batch 的 token,显存与算力都会爆。capacity = `ceil(num_tokens / num_experts * capacity_factor)`,给每个 expert 设一个固定大小的桶,超过的 token 直接丢(`drop_tokens=True`)。`capacity_factor` 越大丢得越少、收敛越好,但训练越慢——这是 MoE 的核心 trade-off。

**为何 Random Token Selection 提升收敛。** 标准 top-1 gating 按 routing 概率从高到低填桶,会系统性地偏向高概率 token,低概率 token 永远进不了 expert,造成选择偏置。RTS 在 mask 上乘一个 `Uniform(0,1)` 噪声再做 `topk` 选位置,让低概率 token 也有机会被选中,等价于给 gating 加了一次无偏采样。该特性默认开启(`use_rts=True`),无需任何 config。

**为何 fused experts。** 经典 `Experts.forward` 用 Python for 循环逐个 expert 跑 `nn.Linear`,kernel launch 开销大、无法利用 grouped GEMM 的算力。`GroupedExperts` 把所有 expert 的 `w1/w2/w3` 堆成 `(E, hidden, dim)` 一块大张量,用 `torch._grouped_mm` 一次性算完所有 expert 的 SwiGLU,配合 `_permute` 把 token 按 expert 顺序重排成连续段,Triton kernel 生成 permutation index,大幅降低 launch 开销并提升 GPU 利用率。

---

## 三、关键流程逐步解读

### 3.1 MoE forward 时序

图 10-5:一次 `MoE.forward` 的完整时序,从输入到输出。

```mermaid
sequenceDiagram
    participant U as 用户
    participant MoE as MoE.forward
    participant MOEL as MOELayer.forward
    participant G as TopKGate.forward
    participant E as Experts.forward
    participant A2A as _AllToAll
    U->>MoE: hidden_states (B, S, M)
    MoE->>MOEL: deepspeed_moe(input, used_token)
    MOEL->>G: gate(reshaped_input)
    G-->>MOEL: l_aux, combine_weights, dispatch_mask, exp_counts
    MOEL->>MOEL: einsum sec,sm -> ecm 重排
    MOEL->>A2A: _AllToAll.apply(ep_group, dispatched)
    A2A-->>MOEL: 派发后 (E_local*C, M)
    MOEL->>E: experts(gecm 重排后)
    E-->>MOEL: expert_output
    MOEL->>A2A: _AllToAll.apply(ep_group, expert_output)
    A2A-->>MOEL: 回收后 (E*C, M)
    MOEL->>MOEL: einsum sec,ecm -> sm 合并
    MOEL-->>MoE: combined_output
    alt use_residual
        MoE->>MoE: output_mlp = mlp(hidden_states)
        MoE->>MoE: coef = softmax(coefficient(hidden_states))
        MoE->>MoE: output = expert*coef[0] + mlp*coef[1]
    end
    MoE-->>U: output, l_aux, exp_counts
```

`MOELayer.forward` 是 GShard Algorithm 2 的直接落地:gate 出 routing 决策后,`dispatch_mask` 经 `einsum("sec,sm->ecm")` 把 token 重排进 expert 桶;两次 `_AllToAll` 完成跨 rank 派发与回收;`combine_weights` 经 `einsum("sec,ecm->sm")` 把各 expert 输出按 routing 权重合并回原 token 顺序。`l_aux`(load-balance loss)与 `exp_counts`(各 expert 命中统计)挂在 `MOELayer` 上供外层取用。

### 3.2 TopKGate 详解

`TopKGate`(`sharded_moe.py`)是一个 `nn.Module`,内部只有一个 `wg = nn.Linear(model_dim, num_experts, bias=False)`。前向时先把输入转 fp32、可选 `multiplicative_jitter`(noisy_gate_policy='Jitter'),算出 logits 后按 `k` 分派到三个 gating 函数:

- `top1gating`:k=1,支持 `noisy_gate_policy='RSample'`(Gumbel 噪声采样)、Random Token Selection、capacity 限流。
- `top2gating`:k=2,用 Gumbel-max trick 选第二个 expert,容量按 `capacity_factor * 2` 算。
- `topkgating`:通用 top-k,支持 `drop_policy='probs'`(按概率选 top-capacity)或 `'position'`(按位置截断)。

capacity 计算的核心(`sharded_moe.py` 第 162-171 行):

```python
@jit_script_compat
def _capacity(gates: Tensor, capacity_factor: Tensor, min_capacity: Tensor) -> Tensor:
    # gates has shape of SE
    num_tokens = gates.shape[0]
    num_experts = gates.shape[1]
    capacity = torch.ceil((num_tokens / num_experts) * capacity_factor).to(torch.int64)
    if capacity < min_capacity:
        capacity = min_capacity.to(torch.int64)
    return capacity
```

即 `capacity = max(min_capacity, ceil(num_tokens / num_experts * capacity_factor))`,top-2 时 capacity_factor 翻倍。

Random Token Selection 在 `top1gating` 中(`sharded_moe.py` 第 234-251 行):

```python
# Random Token Selection
if use_rts:
    uniform = exp_selection_uniform_map.get(logits.device)
    if uniform is None:
        uniform = torch.distributions.uniform.Uniform(
            low=torch.tensor(0.0, device=logits.device),
            high=torch.tensor(1.0, device=logits.device)).rsample
        exp_selection_uniform_map[logits.device] = uniform
    mask1_rand = mask1 * uniform(mask1.shape)
else:
    mask1_rand = mask1
top_idx = _top_idx(mask1_rand, capacity)
new_mask1 = mask1 * torch.zeros_like(mask1).scatter_(0, top_idx, 1)
```

把 `(S, E)` 的 one-hot mask 乘上 `Uniform(0,1)` 噪声,再按列(dim=0)取 top-`capacity` 个位置——这等价于在每个 expert 的候选 token 集合里做一次无偏采样,打破"高概率 token 永远优先"的偏置。

辅助 loss `l_aux` 用 `me * ce`(平均 gate 概率 × 平均被选比例)鼓励负载均衡:`l_aux = sum(mean(gates) * mean(mask)) * num_experts`。

### 3.3 Experts 容器与 EP 分片

`Experts`(`experts.py`)是个极简容器:

```python
class Experts(nn.Module):
    def __init__(self, expert, num_local_experts=1, expert_group_name=None):
        super().__init__()
        self.deepspeed_experts = nn.ModuleList([copy.deepcopy(expert) for _ in range(num_local_experts)])
        self.num_local_experts = num_local_experts
        for expert in self.deepspeed_experts:
            for param in expert.parameters():
                param.allreduce = False
                param.group_name = expert_group_name

    def forward(self, inputs):
        chunks = inputs.chunk(self.num_local_experts, dim=1)
        expert_outputs = [expert(chunk) for chunk, expert in zip(chunks, self.deepspeed_experts)]
        return torch.cat(expert_outputs, dim=1)
```

关键在两行:① `copy.deepcopy` 把同一 expert 复制 `num_local_experts` 份,每份独立参数;② 给每个 param 打上 `allreduce=False` 与 `group_name`(形如 `ep_size_2`),这是后续 `is_moe_param` 判定与 ZeRO 选择 expert-dp 组的依据。`forward` 把输入在 dim=1(即 capacity 维)上切成 `num_local_experts` 段,每段喂给一个 expert,再 cat 回去——所以"本地多个 expert"是串行跑的,真正并行的是跨 rank 的 all-to-all。

### 3.4 PR-MoE(Pyramid-Residual MoE)

PR-MoE 由两部分组成,都在 `MoE` 里:

1. **Pyramid**:`num_experts` 传 list(如 `[4, 8]`),不同层 expert 数不同,浅层少、深层多。文档明确"provide a list, whose length is the same as the number of MoE layers... use more experts in the latter stage"。
2. **Residual**:`use_residual=True` 时,`MoE` 额外保留一份 dense `mlp = expert`,并加一个 `coefficient = nn.Linear(hidden_size, 2)`:

```python
if self.use_residual:
    self.mlp = expert
    self.coefficient = nn.Linear(hidden_size, 2)
# forward 中
output_mlp = self.mlp(hidden_states)
coef = F.softmax(self.coefficient(hidden_states), dim=-1)
output = output * coef[..., 0:1] + output_mlp * coef[..., 1:]
```

即 expert 输出与 dense mlp 输出按 token 级 softmax 权重相加。Residual 分支让浅层即使 expert 少也能保证信息流,论文([arXiv:2201.05596](https://arxiv.org/abs/2201.05596))显示 PR-MoE 把参数效率提升 3x。

### 3.5 新一代 fused experts kernel

`deepspeed/moe/` 下 `ep_*.py`、`fused_expert_layout.py` 是新一代 AutoEP 实现,源自 TorchTitan,与经典 `MOELayer` 路径并存:

- **`ep_router.py`** 的 `TokenChoiceTopKRouter` 支持 `score_func='softmax'|'sigmoid'`、`route_norm`、`route_scale`,以及 **node-limited(group-limited)路由**:把 expert 按 `num_expert_groups` 分组,用 `group_score_func='top2_sum'`(DeepSeek-V3 风格,取组内 top-2 之和)或 `'max'` 算组分,只保留 `num_limited_groups` 个组,把跨节点通信量压到最小。它还预留了 `e_score_correction_bias`(DeepSeek-V3 noaux_tc 的可学习 expert bias)与运行时 `expert_bias`(auxiliary-loss-free 负载均衡)。

- **`ep_experts.py`** 的 `GroupedExperts` 把三个权重堆成 `(E, hidden_dim, dim)`,提供两条路径:`_run_experts_grouped_mm`(用 `torch._grouped_mm` 一次性算 SwiGLU)与 `_run_experts_for_loop`(逐 expert 的 fallback)。grouped mm 路径用 `offs=offsets` 告诉 PyTorch 各 expert 段的边界:

```python
offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)
h = F.silu(torch._grouped_mm(x, w1.transpose(-2, -1), offs=offsets))
h = h * torch._grouped_mm(x, w3.transpose(-2, -1), offs=offsets)
out = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offsets).type_as(x)
```

- **`ep_kernels.py`** 提供 token 重排:Triton kernel `_fill_indices_kernel` 生成 `permuted_indices`(把 token 按 expert 顺序连续排列),`_permute`/`_unpermute` 配对使用,`indices_padding_wrapper` 装饰器自动把每个 expert 的 token 数对齐到 `TOKEN_GROUP_ALIGN_SIZE_M`(bf16=8、fp8=16、mxfp8=32)以满足 grouped GEMM 的对齐要求。`TokenReorderer` 用 `torch.argsort` 把 token 按 expert 排序并产出 `num_tokens_per_expert` 直方图。

- **`ep_count.py`** 的 `count_tokens_per_expert` 用 `torch.bincount` 统计每个 expert 收到的 token 数,在确定性算法开启时回退到 CPU bincount。

- **`ep_repack.py`** 的 `repack_expert_weights` 把 HuggingFace 的 expert 权重(`fused_3d` 或 `module_list` 两种存储)按 `ep_rank` 切片、归一化成 `(E_local, ffn_hidden, hidden)` 的 grouped 张量,供 `GroupedExperts` 使用;`fused_expert_layout.py` 的 `classify_fused_gate_up_layout` 根据 w1/w2 形状自动判别是 `gate_up_first` 还是 `hidden_first` 布局。

### 3.6 configure_moe_param_groups 与 ZeRO 协同

这是 MoE 与 ZeRO 衔接最关键的一环。`Experts` 给每个 param 打了 `allreduce=False` + `group_name='ep_size_N'` 两个标记,`is_moe_param`(`utils.py`)就靠 `allreduce` 标记判定:

```python
def is_moe_param(param):
    if hasattr(param, "allreduce") and not param.allreduce:
        return True
    return False
```

`configure_moe_param_groups`(`utils.py`)在 engine 里被调用——`engine.py` 第 1841-1842 行:

```python
if self.has_moe_layers:
    model_parameters = configure_moe_param_groups(model_parameters)
```

它把所有 expert 参数按 `param.group_name` 拆进独立 group,并打上 `'moe': True` 标记:

```python
group_moe[param_group['name']][key] = {**param_group, 'name': key, 'moe': True, 'params': []}
```

随后 ZeRO stage-1/2(`stage_1_and_2.py`)为每个 param group 维护一条 `real_dp_process_group[i]`,初始化时统一指向普通 dp 组,然后在 MoE setup 阶段(第 753-760 行)把 MoE group 的 `real_dp_process_group` 改写成对应的 expert-dp 组:

```python
self.real_dp_process_group = [dp_process_group for i in range(len(self.optimizer.param_groups))]
...
self.is_moe_param_group = []
for i, group in enumerate(self.optimizer.param_groups):
    if self.is_moe_group(group):
        assert all([is_moe_param(param) for param in group['params']]), \
            "All params in MoE group must be MoE params"
        self.real_dp_process_group[i] = self.expert_dp_process_group[group['name']]
        self.partition_count[i] = dist.get_world_size(group=self.expert_dp_process_group[group['name']])
        self.is_moe_param_group.append(True)
    else:
        self.is_moe_param_group.append(False)
```

效果是:稠密参数在普通 dp 组(所有 rank 参与)做梯度切分与 all-reduce,而 expert 参数只在 expert-dp 组(持有相同 expert 副本的 rank)做——因为 EP 组里不同 rank 持有不同 expert,它们的梯度根本不该混在一起 reduce。这条 `real_dp_process_group[i]` 在后续 flatten/partition/`get_partition_info`/round-robin 全程被使用,保证两类参数走各自的通信域。

---

## 四、使用指南

### 4.1 调用示例

最简调用([mixture-of-experts.md](file:///workspace/docs/_tutorials/mixture-of-experts.md) CIFAR-10 示例):

```python
import torch
import deepspeed
from deepspeed.moe.layer import MoE

fc3 = torch.nn.Linear(84, 84)
fc3 = MoE(hidden_size=84, expert=fc3, num_experts=8, ep_size=2, k=1)
fc4 = torch.nn.Linear(84, 10)
```

PR-MoE(传 list + residual):

```python
self.experts = MoE(
    hidden_size=input_dim,
    expert=ExpertModule(),
    num_experts=[4, 8],      # Pyramid: 浅层4 / 深层8
    ep_size=ep_size,
    use_residual=True,        # Residual MoE
)
```

### 4.2 关键参数表

| 参数 | 默认 | 含义 |
|---|---|---|
| `hidden_size` | — | 输入/输出维度,必须等于 expert 的 in/out |
| `expert` | — | 单个 expert 模板(如 `nn.Linear` 或 MLP),会被 `deepcopy` |
| `num_experts` | 1 | expert 总数;传 list 启用 Pyramid(int 或 list 均要求 `num_experts % ep_size == 0`) |
| `ep_size` | 1 | expert-parallel 组大小,需整除 `num_experts` |
| `k` | 1 | top-k,仅支持 1 或 2(经典路径);AutoEP router 支持任意 top_k |
| `capacity_factor` | 1.0 | 训练时容量因子,越大丢 token 越少 |
| `eval_capacity_factor` | 1.0 | 推理时容量因子 |
| `min_capacity` | 4 | 每个 expert 最小桶深 |
| `use_residual` | False | 启用 Residual MoE |
| `noisy_gate_policy` | None | `'Jitter'`(输入抖动)/ `'RSample'`(Gumbel 采样)/ `None` |
| `drop_tokens` | True | 是否丢超额 token;False 等价无限容量(建议仅推理) |
| `use_rts` | True | Random Token Selection,默认开 |
| `use_tutel` | False | 启用 Tutel 优化(需 pip 安装,且仅 k=1) |
| `enable_expert_tensor_parallelism` | False | 把 expert 也沿 model 维切 |

### 4.3 ds_config.json 片段

ZeRO stage-2 + MoE 配置(配合 `create_moe_param_groups`):

```json
{
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "reduce_scatter": true,
    "allgather_bucket_size": 50000000,
    "reduce_bucket_size": 50000000,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "cpu_offload": true
  },
  "fp16": {
    "enabled": true,
    "fp16_master_weights_and_grads": true
  }
}
```

参数组拆分函数:

```python
def create_moe_param_groups(model):
    from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer
    parameters = {'params': [p for p in model.parameters()], 'name': 'parameters'}
    return split_params_into_different_moe_groups_for_optimizer(parameters)

model_engine, optimizer, trainloader, _ = deepspeed.initialize(
    args=args, model=net, model_parameters=create_moe_param_groups(net), training_data=trainset)
```

AutoEP(Mixtral 等开箱即用,见 [autoep.rst](file:///workspace/docs/code-docs/source/autoep.rst)):

```json
{
  "expert_parallel": {
    "enabled": true,
    "autoep_size": 4,
    "preset_model": "mixtral"
  }
}
```

AutoEP 内置 preset:`mixtral`、`qwen3_moe`、`qwen3_5_moe`、`deepseek_v2`、`deepseek_v3`,自动识别 HF 模型的 MoE 层并替换成 `GroupedExperts` + AllToAll 路径,零模型代码改动。

### 4.4 启动命令(NLG)

NLG+MoE 训练(Megatron-DeepSpeed,关键超参,见 [mixture-of-experts-nlg.md](file:///workspace/docs/_tutorials/mixture-of-experts-nlg.md)):

```bash
deepspeed --num_gpus=8 pretrain_gpt.py \
  --num-experts 128 \
  --moe-expert-parallel-size 8 \
  --moe-loss-coeff 0.01 \
  --moe-train-capacity-factor 1.0 \
  --moe-eval-capacity-factor 1.0 \
  --moe-min-capacity 4 \
  --ds-config ds_config.json
```

- `--num-experts`:每层 expert 数,128 是经验值,再大边际收益递减。
- `--moe-expert-parallel-size`:EP 度,需 ≤ GPU 数且 ≤ num_experts,每个 GPU 持有 `num_experts / ep_size` 个 expert。
- `--disable-moe-token-dropping`:`drop_tokens=False`,仅推理用。

### 4.5 常见错误排查

| 现象 | 原因 | 解决 |
|---|---|---|
| `Number of experts (X) should be divisible by expert parallel size (Y)` | `num_experts % ep_size != 0` | 调整两者使整除 |
| `All params in MoE group must be MoE params` | optimizer param group 里混了 expert 与非 expert 参数 | 用 `configure_moe_param_groups` / `create_moe_param_groups` 拆分 |
| `The model has moe layers, but None of the param groups are marked as MoE` | 没建 MoE param group 就直接喂 optimizer | 同上,务必走 `split_params_into_different_moe_groups_for_optimizer` |
| `No. of tokens (batch-size) should be greater than min_capacity` | batch 太小,小于 `min_capacity` | 调大 batch 或 `min_capacity=0` |
| Tutel 不生效 | `use_tutel=True` 但 k=2 或未安装 | Tutel 仅支持 k=1,需 `pip install git+https://github.com/deepspeedai/tutel@v0.1.x` |
| `GroupedExperts ... torch._grouped_mm is not available` | PyTorch 版本太老 | 升级 PyTorch,或 `use_grouped_mm=False` 走 for-loop |
| 训练发散 | gating 负载严重不均 | 调大 `capacity_factor`、确认 `use_rts=True`、加大 `moe-loss-coeff` |

---

## 五、案例

### 5.1 CIFAR-10 上的 MoE 入门

取自 [mixture-of-experts.md](file:///workspace/docs/_tutorials/mixture-of-experts.md)。原始稠密模型第 3 个全连接层:

```python
self.fc3 = nn.Linear(84, 10)
```

改造为 MoE:把 `fc3` 改成 in=out=84 的 `nn.Linear`,外面包 `MoE`,再补一个 `fc4` 把维度接回 10:

```python
self.fc3 = nn.Linear(84, 84)
self.fc3 = deepspeed.moe.layer.MoE(
    hidden_size=84, expert=self.fc3, num_experts=args.num_experts, ep_size=2, k=1)
self.fc4 = nn.Linear(84, 10)
```

`WORLD_SIZE=4`、`EP_WORLD_SIZE=2`、`EXPERTS=8` 时,DeepSpeed 把 8 个 expert 分布在 2 个 EP rank 上(每 rank 4 个 expert),另两个 DP rank 各持一份相同 expert 副本——这就是 E+D 模式。

### 5.2 EP 拓扑与 token 路由

图 10-6:8 个 expert、ep_size=4、num_local_experts=2 的 EP 拓扑下,token 在 expert 间的路由与回收。

```mermaid
flowchart TB
    subgraph Rank0["Rank 0 (E_local=0,1)"]
        T0["收到所有 rank 发给 expert 0/1 的 token"]
        E0["expert 0 前向"]
        E1["expert 1 前向"]
        T0 --> E0
        T0 --> E1
    end
    subgraph Rank1["Rank 1 (E_local=2,3)"]
        T1["收到 expert 2/3 的 token"]
        E2["expert 2"]
        E3["expert 3"]
        T1 --> E2
        T1 --> E3
    end
    subgraph Rank2["Rank 2 (E_local=4,5)"]
        E4["expert 4"]
        E5["expert 5"]
    end
    subgraph Rank3["Rank 3 (E_local=6,7)"]
        E6["expert 6"]
        E7["expert 7"]
    end
    Tok["本地 token 经 gate 路由"] -- "AllToAll 派发" --> Rank0
    Tok -- "AllToAll 派发" --> Rank1
    Tok -- "AllToAll 派发" --> Rank2
    Tok -- "AllToAll 派发" --> Rank3
    Rank0 -- "AllToAll 回收" --> Out
    Rank1 -- "AllToAll 回收" --> Out
    Rank2 -- "AllToAll 回收" --> Out
    Rank3 -- "AllToAll 回收" --> Out
    Out["按 combine_weights 合并回原 token 顺序"]
    style Tok fill:#fff9c4,stroke:#f9a825
    style Out fill:#e8f5e9,stroke:#388e3c
```

每个 rank 先用本地的 `dispatch_mask` 把所有 token 按"目标 expert 属于哪个 rank"分桶,第一次 `_AllToAll` 把桶发给对应 rank;收到后按 `num_local_experts` chunk 成 2 份,分别喂给本 rank 的两个 expert;第二次 `_AllToAll` 把结果送回原 rank,再用 `combine_weights` 按 routing 概率加权合并。

### 5.3 NLG+MoE 实战

[mixture-of-experts-nlg.md](file:///workspace/docs/_tutorials/mixture-of-experts-nlg.md) 的 GPT-3 风格模型实验:`350M+MoE-128` 在 LAMBADA 上从稠密 0.52 提到 0.627(相对 +20%),TriviaQA 从 0.032 提到 0.166(5x);而 `PR-MoE` 以更少参数达到接近标准 MoE 的精度(LAMBADA 0.6365、TriviaQA 0.1630)。`--moe-expert-parallel-size` 设为 GPU 数时每个 GPU 一个 expert,AllToAll 通信量最大但负载最均;调小则每个 GPU 多个 expert、通信量小但单卡显存压力大。

---

## 六、本篇小结

DeepSpeed MoE 的本质是把一层 FFN 复制成 N 份 expert,用 `TopKGate` 做 sparse routing,再用两次对称的 `_AllToAll` 在 expert-parallel 组里把 token 派发出去、算完再回收——计算量与单 expert 持平,参数量随 N 线性增长。`capacity` 限流、`Random Token Selection` 去偏置、`l_aux` 负载均衡损失三者共同稳定训练;PR-MoE 用"金字塔 expert 数 + 残差 dense 分支"把参数效率再提 3x;新一代 `GroupedExperts` + `TokenChoiceTopKRouter` 借助 `torch._grouped_mm` 与 Triton permutation kernel 把 expert 计算融合成单次 grouped GEMM,并支持 DeepSeek-V3 风格的 node-limited 路由与 auxiliary-loss-free 负载均衡。

与相邻模块的关系:① 与 [04-ZeRO](./04-ZeRO内存优化.md) 通过 `configure_moe_param_groups` + `real_dp_process_group[i]` 协同——expert 参数走 expert-dp 组、稠密参数走普通 dp 组,两条通信域在 stage-1/2 里互不打扰;② 与 [09-Pipeline](./09-并行范式之Pipeline.md) 正交,PP 切深度、MoE 切专家,可叠加(每层 stage 内含 MoE);③ 与 [11-Sequence Parallel](./) 互补,SP 切序列、MoE 切 expert,AutoEP 当前不与 mpu 的 TP/SP 共用(计划中)。AutoEP(`autoep.rst`)是上层一键入口:声明 `expert_parallel.autoep_size` + `preset_model`,自动识别 HF 模型 MoE 层并替换成 `GroupedExperts` + AllToAll,零代码改动,但 ZeRO stage-3 仅支持受约束的子集。

延伸阅读:
- [Mixture of Experts 教程](file:///workspace/docs/_tutorials/mixture-of-experts.md)
- [MoE for NLG 教程](file:///workspace/docs/_tutorials/mixture-of-experts-nlg.md)
- [MoE Inference 教程](file:///workspace/docs/_tutorials/mixture-of-experts-inference.md)
- [MoE API 文档](file:///workspace/docs/code-docs/source/moe.rst)
- [AutoEP API 文档](file:///workspace/docs/code-docs/source/autoep.rst)
- [PR-MoE 论文 arXiv:2201.05596](https://arxiv.org/abs/2201.05596)
- [GShard 论文 arXiv:2006.16668](https://arxiv.org/pdf/2006.16668.pdf)
- [Tutel 优化库](https://github.com/deepspeedai/tutel)
