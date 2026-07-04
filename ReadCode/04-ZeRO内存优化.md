# 04-ZeRO 内存优化

## 一、本篇概览

ZeRO (Zero Redundancy Optimizer) 是 DeepSpeed 的灵魂:它把数据并行(DP)在每张 GPU 上重复存储的 optimizer state、gradient、parameter 全部或部分地"切片"到整个 DP 组上,从而在不改用户模型代码的前提下,把单卡显存占用从 `O(Ψ)` 量级降到 `O(Ψ / N_d)`(Ψ 为参数量、N_d 为数据并行度)。当 N_d 足够大时,1.5B / 10B / 万亿级模型都能在普通 GPU 集群上训练起来。

本篇承接 [01-总览](./01-总览-架构与设计理念.md) 的全局视角,聚焦 `deepspeed/runtime/zero/` 目录,在 04-优化器轴上独立成篇;与 [05-优化器与混合精度](./05-优化器与混合精度.md)(状态/动量、loss scale)、[06-通信层与加速器抽象](./06-通信层与加速器抽象.md)(reduce-scatter/allgather、comm backend)互为补充。

图 4-1:本篇在全集中的位置。

```mermaid
flowchart LR
    A["01 总览"] --> B["04 ZeRO 内存优化"]
    B --> C["05 优化器/混合精度"]
    B --> D["06 通信层"]
    style B fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
```

### ZeRO 三阶段每卡显存对比

设模型有 Ψ 个参数,使用 Adam + fp16 混合精度,数据并行度为 N_d。Adam 单参数的 optimizer state 共 12 字节(fp32 master weight 4B + fp32 momentum `exp_avg` 4B + fp32 variance `exp_avg_sq` 4B),fp16 梯度 2 字节,fp16 参数 2 字节,合计 16 字节/参数。

| 阶段 | 参数 (fp16,2Ψ) | 梯度 (fp16,2Ψ) | 优化器状态 (12Ψ) | 每卡总显存 |
|---|---|---|---|---|
| Baseline DP | 全量 2Ψ | 全量 2Ψ | 全量 12Ψ | 16Ψ |
| ZeRO-1 (state partition) | 全量 2Ψ | 全量 2Ψ | 切片 12Ψ/N_d | 4Ψ + 12Ψ/N_d |
| ZeRO-2 (state+grad partition) | 全量 2Ψ | 切片 2Ψ/N_d | 切片 12Ψ/N_d | 2Ψ + 14Ψ/N_d |
| ZeRO-3 (param+grad+state partition) | 切片 2Ψ/N_d | 切片 2Ψ/N_d | 切片 12Ψ/N_d | 16Ψ/N_d |

> 注:ZeRO-3 的每卡显存理论上随 N_d 线性下降,加上 offload 后还可以进一步下沉到 CPU/NVMe。表中省略了激活与通信临时 buffer,实际峰值还会有 `reduce_bucket_size` + `allgather_bucket_size` + `prefetch_bucket_size` 等常数项。

---

## 二、架构与设计原理

### 2.1 ZeRO 三阶段切分原理

图 4-2:ZeRO 三阶段切分对象与通信原语。

```mermaid
flowchart TB
    subgraph S1["Stage 1: 仅切 optimizer state"]
        S1A["fp16 参数 复制"] 
        S1B["fp16 梯度 复制"]
        S1C["fp32 optim state 切 N_d 片"]
    end
    subgraph S2["Stage 2: 再切 gradient"]
        S2A["fp16 参数 复制"]
        S2B["fp16 梯度 切 N_d 片 reduce-scatter"]
        S2C["fp32 optim state 切 N_d 片"]
    end
    subgraph S3["Stage 3: 再切 parameter"]
        S3A["fp16 参数 切 N_d 片 allgather"]
        S3B["fp16 梯度 切 N_d 片 reduce-scatter"]
        S3C["fp32 optim state 切 N_d 片"]
    end
    S1 -- "增加切分对象" --> S2
    S2 -- "增加切分对象" --> S3
    style S1 fill:#fff9c4
    style S2 fill:#ffe0b2
    style S3 fill:#ffccbc
```

`ZeroStageEnum`(`file:///workspace/deepspeed/runtime/zero/config.py`)把这三档直接编码为整数枚举:

```python
class ZeroStageEnum(int, Enum):
    disabled = 0
    optimizer_states = 1
    gradients = 2
    weights = 3
    max_stage = 3
```

stage=1/2 在 `DeepSpeedZeroOptimizer`(`file:///workspace/deepspeed/runtime/zero/stage_1_and_2.py` L127)中实现:参数与梯度都还在每张卡上,只是 optimizer state(以及 stage=2 时还有梯度)被切到 DP 维。stage=3 在 `DeepSpeedZeroOptimizer_Stage3`(`file:///workspace/deepspeed/runtime/zero/stage3.py` L148)中实现:连 fp16 参数本身都按 `ds_tensor` 切片,前向/反向时按需 all-gather 拼回、用完立即释放。

### 2.2 类继承与组装关系

图 4-3:ZeRO 核心类继承与组装关系。

```mermaid
classDiagram
    class DeepSpeedOptimizer {
        +optimizer
        +step()
    }
    class ZeROOptimizer {
        +create_reduce_and_remove_grad_hooks()
        +partition_grads()
    }
    class DeepSpeedZeroOptimizer {
        +ipg_buckets
        +step()
    }
    class DeepSpeedZeroOptimizer_Stage3 {
        +parameter_offload
        +ipg_buckets
        +step()
    }
    class BF16_Optimizer {
        +step()
    }
    class DeepSpeedZeRoOffload {
        +module
        +param_coordinator
        +forward_hooks
        +backward_hooks
    }
    class PartitionedParameterCoordinator {
        +fetch_sub_module()
        +release_sub_module()
        +reset_step()
    }
    class Init {
        +_post_init_method()
        +_convert_to_deepspeed_param()
    }
    class GatheredParameters {
        +__enter__()
        +__exit__()
    }
    DeepSpeedOptimizer <|-- ZeROOptimizer
    ZeROOptimizer <|-- DeepSpeedZeroOptimizer
    ZeROOptimizer <|-- DeepSpeedZeroOptimizer_Stage3
    ZeROOptimizer <|-- BF16_Optimizer
    DeepSpeedZeroOptimizer_Stage3 o-- DeepSpeedZeRoOffload : parameter_offload
    DeepSpeedZeRoOffload o-- PartitionedParameterCoordinator : param_coordinator
    Init <|-- MiCS_Init
```

要点:
- `ZeROOptimizer`(`file:///workspace/deepspeed/runtime/base_optimizer.py` L250)是抽象基类,`DeepSpeedZeroOptimizer`、`DeepSpeedZeroOptimizer_Stage3`、`BF16_Optimizer`(`file:///workspace/deepspeed/runtime/bf16_optimizer.py` L36)是三条并列子线。
- stage3 不直接管参数,而是把"按需 all-gather / 用完释放"的责任下放给 `DeepSpeedZeRoOffload`(`file:///workspace/deepspeed/runtime/zero/parameter_offload.py` L117),后者又把调度细节交给 `PartitionedParameterCoordinator`(`file:///workspace/deepspeed/runtime/zero/partitioned_param_coordinator.py` L64)。
- `Init` 上下文(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L884)是 stage3 的入口:`with deepspeed.zero.Init():` 改写 `nn.Module.__init__`,让每个新构造的参数立刻被 partition。`MiCS_Init`(`file:///workspace/deepspeed/runtime/zero/mics.py` L63)继承 `Init`,把 partition 群组从"全局 DP"换成"指定 shard_size 的子组"。

### 2.3 关键设计权衡

**为何需要 IPG(Independent Parameter Gradient)bucket?**
反向传播每个参数算出的梯度是"独立"产生的,如果每个梯度都立刻发起一次 reduce-scatter/all-reduce,通信消息量极小、NCCL 利用率极差。把多个梯度先攒到 `reduce_bucket_size` 阈值再一起 reduce,可显著放大单次通信量、摊薄延迟。`IPGBucket`(`file:///workspace/deepspeed/runtime/zero/stage_1_and_2.py` L112)与 `IPGBucketZ3`(`file:///workspace/deepspeed/runtime/zero/stage3.py` L124)就是这两个聚合容器,按 `torch.dtype` 分别维护以兼容混合精度 autocast。

**为何 ZeRO-3 需要 Init 上下文?**
stage1/2 假设整模型可以一次性放进显存(只是 optimizer state 切片),所以初始化无需特殊处理。stage3 把 fp16 参数本身切片,如果先按常规方式把整个模型在每张卡上构造一遍再 partition,峰值显存仍是 `O(Ψ)`——这与不开 ZeRO 一样大。`Init` 上下文在 `nn.Module.__init__` 末尾立刻调用 `_post_init_method → _zero_init_param → param.partition()`(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L1152、L1120),把每个子模块刚初始化完的参数立刻 broadcast+scatter 出去,避免父模块累积成完整副本。这是支撑"显存随 N_d 线性下降"的关键工程技巧。

**为何需要 `GatheredParameters` 上下文?**
一旦走 stage3,参数平时是分片的,但加载 checkpoint、推理、修改权重等场景需要"完整参数"。`GatheredParameters`(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L2235)在 `__enter__` 调用 `all_gather` 拼回、`__exit__` 再 `partition` 拆开,并支持 `modifier_rank` 在退出时广播改动以维持一致性。

---

## 三、关键流程逐步解读

### 3.1 ZeRO-3 Init 上下文流程

图 4-4:`with zero.Init():` 构造模型并自动分片的时序。

```mermaid
sequenceDiagram
    participant U as "User code"
    participant Ctx as "Init context"
    participant Mod as "nn.Module subclass"
    participant Par as "Parameter"
    participant Dist as "deepspeed.comm"
    U->>Ctx: "with zero.Init():"
    Ctx->>Ctx: "patch_init_and_builtins() 替换 __init__/apply/linear"
    U->>Mod: "model = MyLargeModel()"
    Mod->>Mod: "原始 __init__ 执行"
    Mod->>Ctx: "partition_after wrapper 触发 _post_init_method"
    Ctx->>Par: "_convert_to_deepspeed_param 添加 ds_tensor/ds_status/ds_id"
    Ctx->>Dist: "broadcast(param.data, 0, group=dp_group)"
    Ctx->>Par: "param.partition() 切片并 ds_status=NOT_AVAILABLE"
    Par-->>Mod: "返回,数据已是 1/N_d 分片"
    U->>Ctx: "退出 with"
    Ctx->>Ctx: "unpatch_init_and_builtins() 还原"
```

`Init` 继承自 `InsertPostInitMethodToModuleSubClasses`(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L326),`patch_init_and_builtins()`(L398)做了三件事:
1. 给所有 `nn.Module` 子类把 `__init__` 包成 `partition_after` 包装器,保证父类构造期间不会过早 partition、只在最里层子模块构造完毕后才触发 `_post_init_method`。
2. 把 `nn.Module.apply` 包成 `apply_with_gather`:让用户用 `model.apply(init_fn)` 调权重初始化时,自动 gather → 调原 init_fn → broadcast(rank 0) → re-partition,从而避免初始化逻辑被 partition 跳过。
3. 当 `mem_efficient_linear=True` 时,把 `torch.nn.functional.linear` 替换为 `zero3_linear_wrap`,使线性层在前向时能从 `ds_tensor` 在线 gather 权重。

`_convert_to_deepspeed_param`(L1176)给每个 `Parameter` 动态挂上一组 `ds_*` 属性,其中最重要的是 `ds_tensor`(保存本 rank 持有的分片)、`ds_status`(`ZeroParamStatus` 三态机:AVAILABLE / NOT_AVAILABLE / INFLIGHT)、`ds_id`(全局唯一序号)、`ds_process_group`(分片通信组)。

### 3.2 Stage3 forward / backward / step 调度

图 4-5:Stage3 单步训练的参数 fetch / grad reduce / optim step 调度。

```mermaid
sequenceDiagram
    participant F as "forward"
    participant Hk as "Module hooks"
    participant PC as "ParamCoordinator"
    participant IPG as "IPGBucketZ3"
    participant RS as "reduce-scatter stream"
    participant Step as "optimizer step"
    F->>Hk: "module.forward 触发 _pre_forward_module_hook"
    Hk->>PC: "fetch_sub_module(forward=True)"
    PC->>PC: "all-gather 当前 module 参数 + 预取后续"
    PC-->>F: "参数 AVAILABLE,执行 forward"
    F->>Hk: "_post_forward_module_hook"
    Hk->>PC: "release_sub_module(forward=True)"
    Note over F: "反向开始"
    Hk->>PC: "pre_sub_module_backward_function"
    PC->>PC: "再次 all-gather(反向也需要权重)"
    Hk->>IPG: "reduce_ready_partitions_and_remove_grads(param)"
    IPG->>IPG: "攒到 reduce_bucket_size"
    IPG->>RS: "__reduce_and_partition_ipg_grads"
    RS->>RS: "reduce-scatter 切梯度到本 rank"
    RS->>PC: "partition_grads 落到本 rank 梯度分区"
    Hk->>PC: "post_sub_module_backward_function release"
    Note over F: "梯度累积边界"
    Step->>Step: "step() 在 fp32 master 上跑 Adam"
    Step->>PC: "_partition_all_parameters 重新切分新权重"
```

关键代码位置:
- 前向/反向 hook 注册:`_register_deepspeed_module`(`file:///workspace/deepspeed/runtime/zero/parameter_offload.py` L312)。
- `pre_sub_module_forward_function → param_coordinator.fetch_sub_module(forward=True)`(L503、L513)。
- 梯度入口 `reduce_ready_partitions_and_remove_grads`(`file:///workspace/deepspeed/runtime/zero/stage3.py` L1928)→ `reduce_independent_p_g_buckets_and_remove_grads`(L1437)→ `__add_grad_to_ipg_bucket`(L1461)→ `__reduce_and_partition_ipg_grads`(L1488)→ `partition_grads`(L1812)。
- `step`:`file:///workspace/deepspeed/runtime/zero/stage3.py` L2544,先 `_partition_all_parameters` 保证所有 fp16 参数处于分片态,再按 sub_group 逐组 `_prepare_sub_group → unscale_and_clip_grads → _optimizer_step → _reassign_or_swap_out_partitioned_parameters → _release_sub_group`。

### 3.3 reduce-scatter 与 all-gather 通信模式

图 4-6:ZeRO-3 的两套主通信模式。

```mermaid
flowchart LR
    subgraph AG["参数 all-gather(forward/backward fetch)"]
        AG1["每 rank 持有 1 片 ds_tensor"]
        AG2["dist.all_gather 拼回完整 param"]
        AG3["param.ds_status = AVAILABLE"]
        AG1 --> AG2 --> AG3
    end
    subgraph RS["梯度 reduce-scatter(backward)"]
        RS1["每 rank 产生完整 fp16 grad"]
        RS2["reduce-scatter: 平均并切 N_d 片"]
        RS3["本 rank 仅保留自己负责的梯度片"]
        RS1 --> RS2 --> RS3
    end
    AG -- "consumed by compute" --> RS
    style AG fill:#e8f5e9
    style RS fill:#fce4ec
```

- **参数侧**:stage3 在 `param.all_gather_coalesced`(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py`)内部走 `dist.all_gather` 把每 rank 的 `ds_tensor` 拼成完整 `param.data`;`PartitionedParameterCoordinator.__all_gather_params_`(`file:///workspace/deepspeed/runtime/zero/partitioned_param_coordinator.py` L525)按 quantized/nonquantized 分桶批量发起,以减少 NCCL 调用次数。
- **梯度侧**:stage1/2 用 `reduce_scatter_coalesced` 把 fp16 梯度聚合成 contiguous buffer 后做 reduce-scatter;stage3 的 `__avg_scatter_contiguous_grads` / `__avg_scatter_grads`(`file:///workspace/deepspeed/runtime/zero/stage3.py` L1513-1518)实现等价逻辑。当 `use_all_reduce_for_fetch_params=True`(stage3 高级选项)时,参数 fetch 可换成 all-reduce 路径,绕开 host 上的 concat/slice 开销。
- **overlap_comm**:stage3 默认开启 `overlap_comm=True`(`DeepSpeedZeroConfig.overlap_comm_valid`,`file:///workspace/deepspeed/runtime/zero/config.py` L383),让 all-gather 跑在专用 `__allgather_stream` 上、reduce-scatter 跑在 `reduce_and_partition_stream` 上,与计算流重叠。

### 3.4 IPG bucket 工作机制

`IPGBucketZ3`(`file:///workspace/deepspeed/runtime/zero/stage3.py` L124)是 stage3 反向梯度的"蓄水池":

```python
@dataclass
class IPGBucketZ3:
    buffer: Optional[torch.Tensor] = None      # contiguous 梯度落点
    buffer_meta: Optional[torch.Tensor] = None
    params: List[torch.Tensor] = field(default_factory=list)
    elements: int = 0                          # 已累计 element 数
    process_group: Optional[object] = None     # 当前桶所属 partition group
```

工作流程(代码 `file:///workspace/deepspeed/runtime/zero/stage3.py` L1437-1530):
1. 反向到某个参数 → `reduce_ready_partitions_and_remove_grads(param)`。
2. `reduce_independent_p_g_buckets_and_remove_grads`:若当前桶换 partition group,先 flush;若 `bucket.elements + param.ds_numel > reduce_bucket_size` 且桶非空,先 flush。
3. `__add_grad_to_ipg_bucket`:在 `reduce_and_partition_stream` 上把 `param.grad` copy 到 `bucket.buffer` 的尾部连续区,`param.grad.data` 重定向到该 view(后续计算仍可读)。
4. `__reduce_and_partition_ipg_grads`:按 `ds_id` 排序保证全 rank 顺序一致,然后 reduce-scatter 平均出每 rank 一片 `grad_partitions`,再 `partition_grads` 写入 `__param_id_to_grad_partition` 持久缓冲区或 offload 到 CPU。
5. `partition_grads` 还顺带把 `param.grad = None` 释放临时梯度。

stage1/2 的 `IPGBucket`(`file:///workspace/deepspeed/runtime/zero/stage_1_and_2.py` L112)逻辑类似,只是不需要做参数侧的 partition 协同。

### 3.5 partitioned_param_coordinator 的 prefetch / release 调度

`PartitionedParameterCoordinator`(`file:///workspace/deepspeed/runtime/zero/partitioned_param_coordinator.py` L64)是 stage3 调度的心脏。它的两个核心方法 `fetch_sub_module` / `release_sub_module` 由 module hook 调起,核心思路是"两遍运行 + 轨迹缓存":

- **第一遍**:`ZeRoTraceMode.RECORD`,记录每个 submodule 的执行顺序与参数使用 step_id,把 `__submodule_order` 与 `__param_order` 冻结。
- **第二遍起**:`ZeRoTraceMode.COMPLETE`,基于已记录轨迹做三件事:(a) 立刻 fetch 当前 module 参数;(b) 把即将用到的后续参数提前 prefetch 到 `__prefetch_bucket_sz` 上限;(c) 释放"短期不再使用"的参数(参考 `__max_reuse_dist_in_numel` 与 `__max_n_available_params`)。

`fetch_sub_module`(`file:///workspace/deepspeed/runtime/zero/partitioned_param_coordinator.py` L298)的实际逻辑:

```python
def fetch_sub_module(self, current_submodule, forward):
    # 1. 立即发起当前 module 参数的 all-gather
    params_to_fetch = set(iter_params(current_submodule, recurse=is_leaf))
    self.__all_gather_params(params_to_fetch, forward)
    # 2. 等待当前 module 参数变 AVAILABLE(在 allgather_stream 上 wait)
    for param in params_to_fetch:
        param.ds_active_sub_modules.add(current_submodule.ds_id)
        if param in self.__inflight_param_registry:
            self.__inflight_param_registry.pop(param).wait(...)
    # 3. 若已有完整 trace,从 __param_queue 弹出后续若干参数做 prefetch
    if self.is_complete_trace() and self.__prefetch_bucket_sz > 0:
        ...  # 见 L399-464
```

`release_sub_module`(L473)的"是否真的释放"判断也用 trace:`__params_to_release`(L577)会跳过"近期还会被使用"的参数,避免 prefetch 与 release 反复打架。

NVMe offload 路径下,`__prefetch_nvme_param_partitions`(L610)还会异步把后续要用的 `ds_tensor` 分片从 NVMe 拷到 GPU,与 all-gather 流水化。

### 3.6 TiledLinear:切大 linear 的内存优化

当某个 `nn.Linear` 太大、即使 ZeRO-3 分片后单卡 all-gather 时仍 OOM,可以用 `TiledLinear`(`file:///workspace/deepspeed/runtime/zero/tiling.py` L32)把输入/输出维度切成 `in_splits × out_splits` 块依次计算:

```python
class TiledLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True,
                 in_splits=1, out_splits=1, ...):
        self.in_parts = partition(in_features, in_splits)   # CSR 风格切分点
        self.out_parts = partition(out_features, out_splits)
        self.linears = torch.nn.ModuleList()                # out_splits × in_splits 个小 Linear
        for out_id in range(out_splits):
            for in_id in range(in_splits):
                local = linear_cls(local_in_dim, local_out_dim, ...)
                self.linears[out_id].append(local)

    def forward(self, input_):
        # 把 input 沿最后一维切 in_splits 块
        # 逐 out_id × in_id 计算并累加 → 输出 out_splits 块
        ...
```

原理:`forward` 中只把当前 tile 对应的小 Linear 权重 all-gather 到显存,用完即可释放。同一时刻内存峰值从 `out_features × in_features` 降到 `(out_features/out_splits) × (in_features/in_splits)`,代价是更多次 all-gather 与同步。`TiledLinearReturnBias` 是其变体,用于返回 bias 的场景。

### 3.7 MiCS 分片方案

MiCS(Minimal Communication Sharding,`file:///workspace/deepspeed/runtime/zero/mics.py` + `mics_utils.py`)解决一个 stage3 没解决的问题:**当 N_d 远大于"想要分片的设备数"时,all-gather 通信量会随 N_d 线性增长**。MiCS 引入 `mics_shard_size` 参数,只把参数切到 shard_size 个 rank 上,其余 rank 复制:

图 4-7:MiCS 的 shard / replicate 双层通信组。

```mermaid
flowchart TB
    subgraph World["DP world N_d=8, mics_shard_size=4"]
        SG1["shard group 0: rank 0-3 (各持 1/4 参数)"]
        SG2["shard group 1: rank 4-7 (各持 1/4 参数)"]
        RG0["replicate group: rank 0,4 (复制)"]
        RG1["replicate group: rank 1,5 (复制)"]
        RG2["replicate group: rank 2,6 (复制)"]
        RG3["replicate group: rank 3,7 (复制)"]
    end
    SG1 -- "all-gather 4 片" --> SG1
    SG2 -- "all-gather 4 片" --> SG2
    SG1 -- "all-reduce 复制组" --> RG0
    style SG1 fill:#e1f5ff
    style SG2 fill:#e1f5ff
```

`MiCS_Init._convert_to_deepspeed_param`(`file:///workspace/deepspeed/runtime/zero/mics.py` L176)给每个参数挂上 `param.comm = self.mics_comm_groups`,并把 `param.all_gather_coalesced` 替换成 MiCS 专用版本:
- `_flat_all_gather_with_coalescing_manager`(L217):只在本 shard group 内做 all-gather,通信量从 `O(N_d)` 降到 `O(shard_size)`。
- `_hierarchical_all_gather_params`(L253):当 shard 跨节点时,先在 inter-node 组做 all-gather、再在 intra-node 组做 all-gather,进一步把跨节点带宽压力摊薄。
- `MiCS_Optimizer.partition_grads`(L400)在梯度 reduce-scatter 后额外对 replicate group 做一次 all-reduce(`allreduce_mics_shard_grads`,L407)以同步副本。

### 3.8 与 offload (CPU/NVMe) 的协同

ZeRO 与 offload 的协同通过 `offload_param` / `offload_optimizer` 两个嵌套配置驱动(`file:///workspace/deepspeed/runtime/zero/offload_config.py`):

| 配置项 | 作用 | 适用 stage |
|---|---|---|
| `offload_optimizer.device = cpu` | 把 fp32 optimizer state + step 计算搬到 CPU,需配 `DeepSpeedCPUAdam` | 1/2/3 |
| `offload_optimizer.device = nvme` | 进一步把 optim state 卸到 NVMe,经 `OptimizerSwapper` 流水换入换出 | 3 |
| `offload_param.device = cpu` | 把 fp16 参数分片常驻 CPU,pin_memory 可选 | 仅 3 |
| `offload_param.device = nvme` | 把 fp16 参数分片放 NVMe,经 `AsyncPartitionedParameterSwapper` 异步换入 | 仅 3 |

关键协同点:
- `DeepSpeedZeroConfig.offload_ratio_check`(`file:///workspace/deepspeed/runtime/zero/config.py` L389):`ratio < 1.0` 的部分 offload 仅允许 stage3,因为只有 stage3 的参数粒度才支持"一部分在 GPU、一部分在 CPU"的混合驻留。
- `offload_states.py`(`file:///workspace/deepspeed/runtime/zero/offload_states.py`)的 `offload_optimizer_states` / `reload_optimizer_states`(L17、L29)在 step 前后把 Adam 的 `exp_avg`、`exp_avg_sq` 在 CPU/GPU 间搬运;`offload_adam_states`(L36)为每个 state key 创建 `_offload_buffer` 避免反复分配。
- `OffloadStateTypeEnum`(`file:///workspace/deepspeed/runtime/zero/offload_config.py` L109)枚举五类可观测的 offload 状态:`hp_params / lp_params / lp_grads / optim_states / contiguous_grad_buffer`,`get_state_devices`(offload_states.py L68)用于诊断某类状态当前位于哪些 device。

### 3.9 关键代码片段

**Init 自动分片**(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L1120-1127):

```python
def _zero_init_param(self, param):
    self._convert_to_deepspeed_param(param)
    partition_group = self.get_partition_dp_group(param)
    if dist.get_world_group() == partition_group:
        dist.broadcast(param.data, 0, partition_group)
    else:
        dist.broadcast(param.data, dist.get_global_rank(partition_group, 0), partition_group)
    param.partition()
```

rank 0 先把构造好的权重广播给同组 rank,再各自 `param.partition()` 切出本 rank 的 `ds_tensor`,随后 `param.data` 被替换成空 tensor,显存占用从 `O(Ψ)` 立即降到 `O(Ψ/N_d)`。

**GatheredParameters 退出时广播**(`file:///workspace/deepspeed/runtime/zero/partition_parameters.py` L2407-2415):

```python
handles = [dist.broadcast(p.data,
                         self.src_rank_by_group[id(p.ds_process_group)],
                         group=p.ds_process_group,
                         async_op=True) for p in self.params]
for h in handles:
    h.wait()
self.params[0].partition(param_list=self.params, has_been_updated=True)
```

若 `modifier_rank` 指定,退出上下文时把改动方所在的 rank 广播到全组,再重新 partition,从而保证"在 context 内修改权重"在所有 rank 上一致。

---

## 四、使用指南

### 4.1 ZeRO-1 最小配置

`ds_zero_stage_1.config`:

```json
{
  "zero_optimization": {
    "stage": 1,
    "reduce_bucket_size": 500000000
  },
  "fp16": { "enabled": true }
}
```

ZeRO-1 不需要改任何模型代码,直接 `deepspeed --num_gpus N train.py --deepspeed_config ds_zero_stage_1.config` 即可。optimizer state(Adam 12Ψ)被切 N 份,每卡显存约 `4Ψ + 12Ψ/N`。

### 4.2 ZeRO-2 最小配置

`ds_zero_stage_2.config`:

```json
{
  "zero_optimization": {
    "stage": 2,
    "contiguous_gradients": true,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 500000000,
    "allgather_bucket_size": 500000000
  },
  "fp16": { "enabled": true }
}
```

ZeRO-2 在 stage1 基础上把 fp16 梯度也切了,反向走 reduce-scatter 而非 all-reduce,每卡显存约 `2Ψ + 14Ψ/N`。`overlap_comm=true` 让 reduce-scatter 与反向计算重叠。

### 4.3 ZeRO-3 最小配置 + Python 代码

`ds_zero_stage_3.config`:

```json
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 500000000,
    "allgather_bucket_size": 500000000,
    "stage3_prefetch_bucket_size": 50000000,
    "stage3_max_live_parameters": 1000000000,
    "stage3_max_reuse_distance": 1000000000,
    "stage3_param_persistence_threshold": 100000
  },
  "fp16": { "enabled": true }
}
```

Python 代码:

```python
import deepspeed
import torch

# 1. 在 Init 上下文里构造模型,自动分片
with deepspeed.zero.Init(config_dict_or_path="ds_zero_stage_3.config"):
    model = MyLargeModel()

# 2. 加载预训练权重时,需要在 GatheredParameters 中临时拼回参数
state_dict = torch.load("pretrained.pt", map_location="cpu")
with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
    if deepspeed.comm.get_rank() == 0:
        model.load_state_dict(state_dict)

# 3. 正常初始化 DeepSpeed 引擎
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    config="ds_zero_stage_3.config",
)

# 4. 训练循环与普通 DDP 一致
for batch in dataloader:
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()
```

### 4.4 关键参数表

| 参数 | 默认值 | 作用 | 适用 stage |
|---|---|---|---|
| `stage` | 0(关闭) | 选择 1/2/3 切分档位 | 1/2/3 |
| `allgather_bucket_size` | 5e8 | 一次 all-gather 的元素数,限制单次通信显存峰值 | 2/3 |
| `reduce_bucket_size` | 5e8 | 一次 reduce-scatter 的元素数,即 IPG bucket 阈值 | 1/2/3 |
| `overlap_comm` | stage3 默认 true | 让 reduce/all-gather 跑在独立 stream 与计算重叠 | 2/3 |
| `contiguous_gradients` | true | 把梯度 copy 到连续 buffer,避免碎片 | 1/2/3 |
| `reduce_scatter` | true | 用 reduce-scatter 代替 all-reduce | 1/2/3 |
| `stage3_prefetch_bucket_size` | 5e7 | 预取参数总量的上限,越大越占内存但越省等待 | 3 |
| `stage3_max_live_parameters` | 1e9 | 同时驻留 GPU 的参数上限,超过就强制释放 | 3 |
| `stage3_max_reuse_distance` | 1e9 | 在此距离内会复用的参数不释放 | 3 |
| `stage3_param_persistence_threshold` | 1e5 | 小于此阈值的参数不切分,避免通信放大 | 3 |
| `offload_optimizer.device` | none | `cpu`/`nvme`,把 optim state 卸载 | 1/2/3 |
| `offload_param.device` | none | `cpu`/`nvme`,把 fp16 参数分片卸载 | 仅 3 |
| `zero_hpz_partition_size` | 1 | hpZ 二级分片组大小(每节点 GPU 数为佳) | 3 |
| `zero_quantized_weights` | false | qwZ:把 all-gather 权重量化为 INT8 | 3 |
| `zero_quantized_gradients` | false | qgZ:梯度走 all-to-all 量化 reduce | 3 |
| `memory_efficient_linear` | true | 替换 `F.linear` 为可在线 gather 的版本 | 3 |

### 4.5 启动命令

```bash
# ZeRO-3 多机训练
deepspeed --num_nodes 2 --num_gpus 8 train.py \
    --deepspeed_config ds_zero_stage_3.config \
    --deepspeed --zero-stage 3

# ZeRO-Offload 单卡 10B(把 optimizer offload 到 CPU)
deepspeed --num_gpus 1 train.py \
    --deepspeed_config ds_zero_offload.config

# 绑定 CPU 核以加速 CPUAdam(配合 offload_optimizer.device=cpu)
deepspeed --num_gpus 1 --bind_cores_to_rank train.py ...
```

### 4.6 常见错误排查

| 错误现象 | 根因 | 处理 |
|---|---|---|
| `RuntimeError: Cannot free a ZeRO-3 parameter while it is still active in submodules` | `GatheredParameters(modifier_rank=None)` 时 in-place 改了参数,导致退出时无法 broadcast | 改用 `modifier_rank=0`(或对应 rank),让上下文退出时广播改动 |
| ZeRO-3 模型 OOM 在初始化阶段 | 没在 `with zero.Init():` 内构造模型,导致整模型在每卡上先构造再分区 | 把模型构造包进 `with deepspeed.zero.Init():` |
| ZeRO-3 加载预训练 checkpoint OOM | `torch.load` + `load_state_dict` 把完整权重读进每卡 | 用 `GatheredParameters(list(module.parameters(recurse=False)), modifier_rank=0)` 逐层 gather/load/partition(见 `partition_parameters.py` L2296-2317 示例) |
| `tracing error at step ... expected the next N parameters` | 模型结构在不同 step 间动态变化(条件分支、变长输入) | 用静态图重训一次以重记录 trace,或关闭 `stage3_prefetch_bucket_size=0`;若仍出错,开 `enable_sanity_checks=true` 排查 |
| CPU offload 时 CPUAdam 很慢 | 没绑核、或 OMP_NUM_THREADS 未设 | 启动器加 `--bind_cores_to_rank`,DeepSpeedCPUAdam 自动用足分配的核 |
| `params is on cpu but broadcast requires it to be on accelerator` | `GatheredParameters(modifier_rank=...)` 内把参数移到了 CPU | 上下文内不要 `.cpu()`/`.to('cpu')`,或改 `modifier_rank=None` |

---

## 五、案例

### 5.1 案例 A:GPT-2 1.5B ZeRO-1/2 训练(8×V100-32GB)

取自 `file:///workspace/docs/_tutorials/zero.md`。模型配置 48 层、hidden_size 1600、16 头,batch_size 1,fp16。不开 ZeRO 时 Adam optim state 占 18GB,8 卡 DP 直接 OOM。

图 4-8:1.5B GPT-2 ZeRO-1 数据/参数分布拓扑。

```mermaid
flowchart TB
    subgraph Node["8x V100-32GB DP=8"]
        G0["GPU0"]
        G1["GPU1"]
        G7["GPU7"]
    end
    subgraph States["每卡持有"]
        P["fp16 参数 全量 3GB"]
        G["fp16 梯度 全量 3GB (stage1) 或 0.375GB (stage2)"]
        O["fp32 optim state 1/8 = 2.25GB"]
    end
    G0 --> States
    G1 --> States
    G7 --> States
    style States fill:#fff9c4
```

- ZeRO-1:optim state 18GB → 2.25GB/卡,模型可训练。
- ZeRO-2:再切梯度,3GB → 0.375GB/卡,显存进一步下降,可放更大模型或更大 batch。

`ds_zero_stage_2.config` 与本篇 4.2 节一致。

### 5.2 案例 B:GPT-2 10B 单卡 ZeRO-Offload(V100-32GB)

取自 `file:///workspace/docs/_tutorials/zero-offload.md`。模型 50 层、hidden_size 4096、32 头、batch_size 10、激活检查点开启,单卡训练。

图 4-9:10B ZeRO-Offload 单卡拓扑。

```mermaid
flowchart LR
    subgraph GPU["单卡 V100-32GB"]
        Param["fp16 参数 (stage2: 全量 20GB)"]
        Grad["fp16 梯度 reduce 后切片"]
        Buffer["IPG buffer + 临时计算"]
    end
    subgraph CPU["host CPU + DRAM"]
        OptState["fp32 optim state 切片 120GB/N (N=1: 全量)"]
        Step["CPUAdam step 计算"]
    end
    Param -- "grad reduce-scatter" --> Grad
    Grad -- "swap out" --> OptState
    OptState --> Step
    Step -- "fp32 → fp16 拷回" --> Param
    style CPU fill:#e8f5e9
```

`ds_zero_offload.config`:

```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": { "device": "cpu" },
    "contiguous_gradients": true,
    "overlap_comm": true
  },
  "fp16": { "enabled": true }
}
```

要点:ZeRO-Offload 在 stage1/2 之上把 optimizer state(120GB)与 step 计算下放到 CPU,使用 `DeepSpeedCPUAdam` 比原生 PyTorch CPU Adam 快 5-7×。stage=2 + offload_optimizer 是单卡跑 10B 量级模型的"最低门槛"组合。

### 5.3 案例 C:18B GPT-2 ZeRO++ 全开(4 节点 16×V100)

取自 `file:///workspace/docs/_tutorials/zeropp.md`。在 ZeRO-3 基础上同时开 `zero_quantized_weights`、`zero_hpz_partition_size=16`、`zero_quantized_gradients`,把通信量相对 baseline ZeRO 压缩 4×。配置见 4.4 节参数表对应项。

---

## 六、本篇小结

ZeRO 的本质是"用通信换显存":stage1/2/3 把 optimizer state、gradient、parameter 三类冗余逐步切到 DP 维,每卡显存从 `16Ψ` 降到 `16Ψ/N_d`,代价是反向多走 reduce-scatter、前向多走 all-gather。stage3 的工程实现核心是 `Init` 上下文在构造期即时分片避免峰值、`PartitionedParameterCoordinator` 用 trace 缓存做 prefetch/release 调度、IPG bucket 摊薄通信启动开销。MiCS、TiledLinear、ZeRO++ 是在 baseline 之上的通信/内存进一步压榨;offload 则把"切完还装不下"的部分下沉到 CPU/NVMe。

与相邻模块的关系:
- **[05-优化器与混合精度](./05-优化器与混合精度.md)**:`DeepSpeedCPUAdam`、loss scale、fp32 master weight 是 ZeRO step 的执行体,本篇只讨论"状态怎么放、怎么搬",具体优化器数学留待 05。
- **[06-通信层与加速器抽象](./06-通信层与加速器抽象.md)**:`dist.all_gather` / `reduce_scatter_coalesced` / `all_to_all_quant_reduce` 都跑在 `deepspeed.comm` 抽象上,后端切换(NCCL/Gloo/HALC)对 ZeRO 透明。
- **[08-启动器与分布式部署](./08-启动器与分布式部署.md)**:`deepspeed --bind_cores_to_rank` 等启动器选项直接影响 ZeRO-Offload 的 CPUAdam 性能。

延伸阅读:
- ZeRO 原论文:<https://arxiv.org/abs/1910.02054>
- ZeRO-Infinity 论文:<https://arxiv.org/abs/2104.07857>
- ZeRO++ 论文:<https://arxiv.org/pdf/2306.10209.pdf>
- MiCS 论文:<https://arxiv.org/abs/2205.00119>
- 官方 ZeRO 教程:`file:///workspace/docs/_tutorials/zero.md`
- 官方 ZeRO-Offload 教程:`file:///workspace/docs/_tutorials/zero-offload.md`
- 官方 ZeRO++ 教程:`file:///workspace/docs/_tutorials/zeropp.md`
- 配置参考:`file:///workspace/docs/config-json/`(zero_optimization 段)
