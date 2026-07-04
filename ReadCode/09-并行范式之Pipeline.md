# 09-并行范式之 Pipeline

## 一、本篇概览

Pipeline Parallelism(流水线并行,PP)是 DeepSpeed 三种并行范式中负责"沿深度维切模型"的那一档:它把整个网络的层序列按 `LayerSpec` 列表声明,然后切成 `num_stages` 段,每段落到一个 rank 上,stage 之间用 p2p 通信传递激活(前向)与梯度(反向)。一份 batch 被进一步拆成 `num_microbatches` 个微批,以 1F1B(one-forward-one-backward)节奏在 stage 之间流水,从而把"气泡"(bubble)占整个 batch 时间的比例从 naive 的 `(p-1)/m` 压到 `(p-1)/(m+p-1)`(p 为 stage 数,m 为 micro-batch 数)。当 m 远大于 p 时,气泡接近 0,PP 的吞吐逼近单 stage 的极限。

本篇聚焦 `deepspeed/runtime/pipe/` 目录,承接 [01-总览](./01-总览-架构与设计理念.md) 中"三大并行轴"的全局视角,与 [04-ZeRO 内存优化](./04-ZeRO内存优化.md)(显存轴)、[10-MoE](./)(专家轴)、[11-Sequence/Context Parallel](./)(序列轴)互为补充。需要特别强调的是,PP 与 ZeRO-2/3 在 stage 间前向需要完整参数和梯度同步语义上是直接冲突的,DeepSpeed 用一条 `assert` 把这个约束硬钉在 `PipelineEngine` 构造函数里。

图 9-1:本篇在 DeepSpeed 三种并行范式中的位置。

```mermaid
flowchart LR
    P1["PP 沿深度切层"] --> P2["MoE 沿专家切路由"]
    P2 --> P3["SP 沿序列切 token"]
    P1 -. "气泡最小化" .-> PP["本篇 Pipeline"]
    style PP fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
```

### 关键概念速览

| 概念 | 一句话定位 | 源码位置 |
|---|---|---|
| `PipelineModule` | 把 `LayerSpec` 序列切成 stage 落到 rank 上的 `nn.Module` | `runtime/pipe/module.py` |
| `LayerSpec` | 声明式层规格,延迟到 stage 切分后才实例化 | `runtime/pipe/module.py` |
| `TiedLayerSpec` | 共享权重的层规格,跨 stage 复制并 all-reduce 梯度 | `runtime/pipe/module.py` |
| `ProcessTopology` | n 维笛卡尔坐标 ↔ rank 的映射,支撑 DP×PP×MP 多维并行 | `runtime/pipe/topology.py` |
| `PipelineParallelGrid` | 在 `ProcessTopology` 之上建出 dp/pp/mp/p2p 各类通信组 | `runtime/pipe/topology.py` |
| `PipeSchedule` | 生成 `PipeInstruction` 序列的调度器(1F1B 由 `TrainSchedule` 实现) | `runtime/pipe/schedule.py` |
| `PipelineEngine` | 接管 allreduce 时机的训练引擎,实现 `train_batch()` | `runtime/pipe/engine.py` |
| `PartitionedTensor` | 在 MP 维把激活/梯度切片传递,减少 p2p 通信量 | `runtime/utils.py` |

---

## 二、架构与设计原理

### 2.1 Pipeline 模块拓扑

图 9-2:从用户 `LayerSpec` 列表到 p2p 通信的完整数据通路。

```mermaid
flowchart TB
    User["用户 LayerSpec 列表"] --> PM["PipelineModule"]
    PM -- "_partition_layers" --> Parts["按 method 切 num_stages 段"]
    Parts -- "每段仅本地实例化" --> Local["_build 仅 build specs[start:stop]"]
    Local -- "stage_id 来自 topology" --> Grid["PipelineParallelGrid"]
    Grid -- "p2p_groups/ dp_groups/ pp_groups" --> Comm["dist.new_group 通信组"]
    Comm -- "exec_schedule" --> Engine["PipelineEngine"]
    Engine -- "SendActivation/ RecvGrad" --> P2P["p2p.send/recv"]
    P2P -- "可选 PartitionedTensor" --> MP["沿 model 维切片"]
    style PM fill:#fff9c4,stroke:#f9a825
    style Engine fill:#ffe0b2,stroke:#ef6c00
```

整张图的核心是"声明 → 切分 → 本地实例化 → 通信组构建 → 调度执行"五个阶段。`PipelineModule` 在构造时就完成了前四步,把每一份 `LayerSpec` 只在自己 rank 应得的层范围内调 `build()` 真正 `nn.Module` 实例化;`PipelineEngine` 接手 `train_batch()` 后才走第五步,按 `TrainSchedule` yield 出的指令序列驱动 p2p 与计算。

### 2.2 类继承与组装关系

图 9-3:Pipeline 核心类的继承与组装关系。

```mermaid
classDiagram
    class nn_Module {
        +forward()
    }
    class DeepSpeedEngine {
        +module
        +optimizer
        +backward()
        +step()
    }
    class PipelineEngine {
        +train_batch()
        +_exec_schedule()
        +_exec_forward_pass()
        +_exec_backward_pass()
        +enable_backward_allreduce = False
    }
    class LayerSpec {
        +typename
        +module_args
        +build()
    }
    class TiedLayerSpec {
        +key
        +forward_fn
        +tied_weight_attr
    }
    class PipelineModule {
        +_layer_specs
        +_grid
        +_partition_layers()
        +_build()
        +_index_tied_modules()
    }
    class ProcessTopology {
        +axes
        +dims
        +mapping
        +get_rank()
        +get_coord()
        +get_axis_comm_lists()
    }
    class PipeSchedule {
        <<abstractmethod>>
        +steps()
        +num_pipe_buffers()
    }
    class TrainSchedule {
        +steps()
        +_step_to_micro_batch()
    }
    nn_Module <|-- PipelineModule
    DeepSpeedEngine <|-- PipelineEngine
    LayerSpec <|-- TiedLayerSpec
    PipeSchedule <|-- TrainSchedule
    PipelineEngine o-- PipelineModule : self.module
    PipelineModule o-- ProcessTopology : self._topo
    PipelineModule o-- LayerSpec : self._layer_specs
    PipelineEngine o-- PipeSchedule : train_batch 临时构造
```

继承链上最关键的两条:`DeepSpeedEngine → PipelineEngine` 让 PP 引擎复用普通引擎的 optimizer/loss scale/混合精度路径,只覆盖 `forward()`/`backward()`/`step()` 把它们禁掉(直接抛 `PipelineError`),改走 `train_batch()` 一次性入口;`LayerSpec → TiedLayerSpec` 让共享权重层(典型场景:Transformer 的 embedding 与 lm_head 共享)只用一个 `key` 就把同一份权重跨 stage 复制,反向时再 all-reduce 同步。

### 2.3 3D 并行拓扑示意图

DeepSpeed 把 DP×PP×MP 三轴排进一个 n 维笛卡尔坐标,`PipeModelDataParallelTopology(num_pp, num_mp, num_dp)` 默认按 `axes=['pipe', 'data', 'model']` 顺序排布——`pipe` 排第一维,使同一 pipeline 的 rank 在线性 rank 上相邻,从而走节点内高带宽 NVLink;p2p 在 stage 间走相邻 rank,正好压在物理上最短的链路上。这是 `PipeDataParallelTopology` 类注释里明确写出的设计意图。

图 9-4:8 卡 GPU 上 DP=2 × PP=2 × MP=2 的 rank 分配示意。

```mermaid
flowchart TB
    subgraph Grid["3D 拓扑 axes= pipe,data,model  dims= 2,2,2"]
        subgraph DP0["data=0"]
            PP0D0M0["rank0  pipe=0 model=0"]
            PP0D0M1["rank1  pipe=0 model=1"]
            PP1D0M0["rank4  pipe=1 model=0"]
            PP1D0M1["rank5  pipe=1 model=1"]
        end
        subgraph DP1["data=1"]
            PP0D1M0["rank2  pipe=0 model=0"]
            PP0D1M1["rank3  pipe=0 model=1"]
            PP1D1M0["rank6  pipe=1 model=0"]
            PP1D1M1["rank7  pipe=1 model=1"]
        end
    end
    PP0D0M0 -- "p2p 激活/梯度" --> PP1D0M0
    PP0D0M1 -- "p2p 激活/梯度" --> PP1D0M1
    PP0D1M0 -- "p2p 激活/梯度" --> PP1D1M0
    PP0D1M1 -- "p2p 激活/梯度" --> PP1D1M1
    PP0D0M0 -. "allreduce 梯度" .- PP0D1M0
    PP1D0M0 -. "allreduce 梯度" .- PP1D1M0
    PP0D0M0 == "MP allreduce" ==> PP0D0M1
    style DP0 fill:#e8f5e9
    style DP1 fill:#fff3e0
```

`cartesian_product(*ranges)` 在 `ProcessTopology.__init__` 里枚举出所有坐标组合,以 `ProcessCoord` namedtuple 作为 key、global rank 作为 value 存进 `self.mapping`(`file:///workspace/deepspeed/runtime/pipe/topology.py` L43-47),`get_rank(pipe=0, data=1, model=0)` 这种命名式查询就是查表。

### 2.4 设计权衡:为何 PP 与 ZeRO-2/3 不兼容

`PipelineEngine.__init__` 第一行 assert 就把这个约束钉死(`file:///workspace/deepspeed/runtime/pipe/engine.py` L76-77):

```python
assert self.zero_optimization_stage(
) < ZeroStageEnum.gradients, "ZeRO-2 and ZeRO-3 are incompatible with pipeline parallelism"
```

`ZeroStageEnum.gradients` 即 2,所以合法 stage 只能是 0(disabled)或 1(optimizer_states)。原因有两层:

1. **PP 的 stage 间前向需要 full param**。Stage k 把激活 forward 给 stage k+1 之后,马上要继续处理下一个 micro-batch 的前向,这要求本 stage 的参数必须全程驻留在 GPU 上、不能像 ZeRO-3 那样按需 all-gather 拼回来再立即释放——否则每个 micro-batch 都会触发一次全参数 all-gather,气泡直接吃掉所有吞吐。
2. **PP 的梯度 reduce 必须由 `PipelineEngine` 自己调度**。`engine.py` 把 `self.enable_backward_allreduce = False`(L80),所有 all-reduce 都推迟到 schedule 末尾的 `ReduceGrads`/`ReduceTiedGrads`/`OptimizerStep` 三条指令里集中执行;而 ZeRO-2 的 `partition_grads` 依赖每个反向 hook 即时 reduce-scatter 梯度切片,这两套时机无法对齐。

ZeRO-1 之所以兼容,是因为它只切 optimizer state,参数和梯度都还是全量,不破坏 PP 的前向/反向数据流。`_exec_reduce_tied_grads`(`engine.py` L274)开头还专门为 ZeRO-2+PP 的"勉强可跑"场景补了 `overlapping_partition_gradients_reduce_epilogue()` 调用,但官方文档明确不推荐。

### 2.5 为何用 LayerSpec 声明式而非直接构造

如果让每个 rank 都先 `nn.Sequential(...)` 整模型构造一遍再丢给 `PipelineModule`,16 卡机器上 CPU 内存就要存 16 份完整模型——大模型场景直接 OOM。`LayerSpec` 把"层是什么"和"层实例化"解耦:`LayerSpec.__init__(typename, *args, **kwargs)` 只存类型与参数(`module.py` L53),`build()` 才真正 `self.typename(*self.module_args, **self.module_kwargs)`(`module.py` L69)。`PipelineModule._build` 在 `_partition_layers` 切分完成后,只对本 rank 拿到的 `specs[self._local_start:self._local_stop]` 切片调 `build()`(`module.py` L235),其余层永不实例化,16 卡机器只需 1 倍模型大小的 CPU 内存。

---

## 三、关键流程逐步解读

### 3.1 PipelineModule 构造流程

`PipelineModule.__init__`(`file:///workspace/deepspeed/runtime/pipe/module.py` L125-220)分四步走,每一步都对 PP 的"切分→本地实例化"模型至关重要。

图 9-5:PipelineModule 构造流程。

```mermaid
flowchart TD
    A["接收 layers + num_stages 或 topology"] --> B{"topology 给了吗?"}
    B -- "否" --> B1["按 world_size/num_stages 自动构造 PipeDataParallelTopology"]
    B -- "是" --> B2["直接用 topology 取 num_stages"]
    B1 --> C
    B2 --> C
    C["PipelineParallelGrid 建出 dp/pp/mp/p2p 通信组"]
    C --> D["stage_id = topology.get_coord(rank).pipe"]
    D --> E["_partition_layers method=parameters/uniform/type:regex"]
    E --> F["仅 specs[start:stop] 调 build 实例化"]
    F --> G["_index_tied_modules 建 tied 通信组"]
    G --> H["_synchronize_tied_weights broadcast 同步"]
    H --> I["to local_rank 设备"]
    style F fill:#fff9c4,stroke:#f9a825
    style G fill:#ffe0b2,stroke:#ef6c00
```

`_partition_layers`(`module.py` L393-444)支持三种切分策略,默认是 `parameters`:

- `uniform`:每个 stage 分到相同层数,实现是 `partition_uniform(num_items, num_parts)`(`runtime/utils.py` L606);
- `parameters`(默认):先 `_count_layer_params()` 逐层 build 一次拿到参数量,再用 `partition_balanced`(`runtime/utils.py` L627)做动态规划解"线性划分问题",让各 stage 参数量尽量相等;
- `type:[regex]`:在层名匹配正则的边界上均衡(典型场景:transformer block 边界对齐)。

切完后 `_set_bounds(start=self.parts[stage_id], stop=self.parts[stage_id+1])`(`module.py` L444),把本 rank 该处理哪一段下界存到 `self._local_start`/`self._local_stop`。

### 3.2 ProcessTopology 多维坐标→rank 映射

`ProcessTopology` 把 n 维笛卡尔坐标和 linear rank 互转的整套机制都在 `__init__` 里用一张哈希表搭好(`file:///workspace/deepspeed/runtime/pipe/topology.py` L26-47):

```python
def __init__(self, axes, dims):
    self.axes = axes  # names of each topology axis
    self.dims = dims  # length of each topology axis
    self.ProcessCoord = namedtuple('ProcessCoord', axes)
    self.mapping = {}
    ranges = [range(d) for d in dims]
    for global_rank, coord in enumerate(cartesian_product(*ranges)):
        key = {axis: coord[self.axes.index(axis)] for axis in self.axes}
        key = self.ProcessCoord(**key)
        self.mapping[key] = global_rank
```

构造好后,正向 `get_rank(pipe=1, data=0, model=0)` 直接查表(L49);反向 `get_coord(rank)` 遍历 mapping 找到对应 `ProcessCoord`(L110-125)。整套查询都是 O(1) 或 O(N),性能不是瓶颈。

最常用的查询是 `get_axis_comm_lists(axis)`(L127-165),返回"沿某一 axis 的所有通信组":固定其它 axis、让目标 axis 取遍所有值。例如 `axes=['pipe','data','model']`、`dims=[2,2,2]`,`get_axis_comm_lists('pipe')` 返回 4 个长度为 2 的列表,分别对应 (data=0,model=0)、(data=0,model=1)、(data=1,model=0)、(data=1,model=1) 这 4 条 pipeline,每条 2 个 rank——这就是后续建 `pp_proc_group` 的依据。`PipelineParallelGrid.__init__`(`topology.py` L274-366)反复调它,把 `dp_groups`/`pipe_groups`/`model_groups` 全部建出来,每个组再 `dist.new_group(ranks=g)` 注册到 NCCL。

特别值得注意的是 `_build_p2p_groups`(L373-388):它给每个 rank 配对"下一个 stage 的 rank"(用模运算 `(idx+1) % pipe_parallel_size` 处理 wrap-around),得到形如 `[[0,4],[4,0],[1,5],[5,1],...]` 的对列表。`p2p.send/recv` 内部把 `dest_stage` 通过 `stage_to_global(stage_id=dest_stage)`(L398-401)翻译成 global rank,然后走 NCCL。

### 3.3 1F1B 调度时序

`TrainSchedule.steps()`(`file:///workspace/deepspeed/runtime/pipe/schedule.py` L197-245)是 1F1B 的核心。它把"一份 batch"展开成 `total_steps = 2 * (micro_batches + stages - 1)` 个 step(`schedule.py` L200),每个 step 是一组 `PipeInstruction`。前 `stages-1` 个 step 是填充阶段(纯前向把 pipeline 灌满),中间是稳态 1F1B,最后 `stages-1` 个 step 是排空阶段(纯反向把残留 micro-batch 的梯度收回)。

`_step_to_micro_batch(step_id)`(L258-278)用 step_id 和 stage_id 的奇偶性决定本 step 是 forward 还是 backward、对应第几个 micro-batch:偶数 step+偶数 stage = forward,奇数 step+奇数 stage = forward,其余为 backward。这套奇偶配对保证相邻 stage 在同一 step 上一个 forward 一个 backward,1F1B 节奏自然形成。

`num_pipe_buffers()`(L247-256)体现了 1F1B 的内存收益:每个 stage 只需 `min(stages - stage_id, micro_batches)` 个 buffer 存激活——越靠后的 stage 需要越少,因为它的前向还没排满就要开始反向了。最后一个 stage 只要 2 个 buffer 就能转起来。

图 9-6:1F1B 调度在 4 stage、4 micro-batch 上的时序(以 stage 0/1/2/3 视角展开)。

```mermaid
sequenceDiagram
    participant S0 as Stage 0 rank0
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3 last
    Note over S0,S3: 填充阶段 stage 0 先发 micro0
    S0->>S1: SendActivation mb0
    S1->>S2: SendActivation mb0
    S2->>S3: SendActivation mb0
    Note over S0,S3: 稳态 1F1B stage 3 反向 mb0 同时 stage0 forward mb1
    S3->>S2: SendGrad mb0
    S0->>S1: SendActivation mb1
    S2->>S3: SendActivation mb1
    S2->>S1: SendGrad mb0
    S1->>S2: SendActivation mb1
    S1->>S0: SendGrad mb0
    Note over S0,S3: 排空阶段 最后 micro 的反向逐级回收
    S3->>S2: SendGrad mb3
    S2->>S1: SendGrad mb3
    S1->>S0: SendGrad mb3
    Note over S0,S3: ReduceTiedGrads ReduceGrads OptimizerStep
```

气泡占比的直觉解释:第 1 个 micro-batch 要走完 p 个 stage 才能反向,这 `p-1` 个 step 就是必然的填充气泡;同理末尾 `p-1` 个 step 是排空气泡。总气泡 = `2(p-1)`,总 step = `2(m+p-1)`,气泡占比 = `(p-1)/(m+p-1)`。`m` 越大,占比越低,这正是 PP 在大 batch 训练上高效的根本原因。

### 3.4 气泡填充/排空 schedule 指令详解

`PipeSchedule` 是抽象基类(`schedule.py` L11),`steps()` 是抽象方法,每个具体 schedule 实现 yield 一组 `PipeInstruction`。所有指令类型定义在同文件 L327-486:

- IO 类:`LoadMicroBatch`(L387)
- 计算类:`ForwardPass`(L400)、`BackwardPass`(L412)
- 通信类:`SendActivation`(L428)、`RecvActivation`(L444)、`SendGrad`(L460)、`RecvGrad`(L475)
- 收尾类:`ReduceTiedGrads`(L363)、`ReduceGrads`(L357)、`OptimizerStep`(L347)

`TrainSchedule.steps()` 的每个 step 大致是 "Send→Recv→LoadMicroBatch(仅首/尾 stage)→ForwardPass/BackwardPass" 的组合。`stage_id==0` 才 LoadMicroBatch 输入,`stage_id==stages-1` 才 LoadMicroBatch 标签并算 loss——这就是教程里"只有首尾 stage 跑 DataLoader"的来源。

最后一步 `step_id == total_steps - 1` 时追加 `ReduceTiedGrads`/`ReduceGrads`/`OptimizerStep` 三条收尾指令(`schedule.py` L238-241)。`PipelineEngine` 通过 `_INSTRUCTION_MAP`(`engine.py` L1361-1372)把每类指令派发到对应方法:`ForwardPass → _exec_forward_pass`、`BackwardPass → _exec_backward_pass`、`SendActivation → _exec_send_activations` 等等,调度器与执行器彻底解耦。

### 3.5 p2p 通信机制

`p2p` 模块(`file:///workspace/deepspeed/runtime/pipe/p2p.py`)在 NCCL 之上做了 stage 抽象:`send(tensor, dest_stage)`/`recv(tensor, src_stage)` 接收的是 stage id 而非 global rank,内部用 `_grid.stage_to_global(stage_id=dest_stage)`(`p2p.py` L52)翻译。`_is_valid_send_recv`(L37-43)用 assert 限制只能相邻 stage 或 wrap-around 通信——PP 的 stage 间拓扑本来就是线性的。

`init_process_groups(grid)`(L27-34)在 `PipelineEngine.__init__` 末尾被调(`engine.py` L174),给每对相邻 stage 建 `dist.new_group`。`can_send_recv()` 检查 torch ≥ 1.8:支持就直接 `dist.send/recv`,否则退化为 `dist.broadcast`+group 的老式实现(L59-64)。此外还提供 `send_obj`/`recv_obj`(L96-158)用 msgpack 序列化任意 Python 对象,但走 CPU→GPU 拷贝,只用于零碎元信息。

`PartitionedTensor`(`file:///workspace/deepspeed/runtime/utils.py` L668-758)是 p2p 在 MP>1 时的减通信利器。当 stage 内有 model parallel 时,激活本来就在 MP 维上被切了,跨 stage 传整份就是浪费带宽。`PartitionedTensor` 把 tensor 按 `partition_uniform(numel, num_parts)` 切(`utils.py` L707-713),只发本地那一片 + 一个编码分区信息的 LongTensor meta(`to_meta` L734-749),对端用 `from_meta` + `local_part` 重建(`utils.py` L681-705),`full()` 时再 all-gather 拼回(L715-732)。`PipelineEngine._exec_send_activations`(`engine.py` L1025)在 `is_pipe_partitioned` 时走这条路径,把激活通信量降到 `1/MP`。

### 3.6 PipelineEngine.train_batch 调度

`train_batch(data_iter=None)`(`file:///workspace/deepspeed/runtime/pipe/engine.py` L337-425)是 PP 训练的统一入口,完全替代普通引擎的 `forward+backward+step` 三段式:

```python
# engine.py L384-388
self.timers(TRAIN_BATCH_TIMER).start()
sched = schedule.TrainSchedule(micro_batches=self.micro_batches,
                               stages=self.num_stages,
                               stage_id=self.stage_id)
self._exec_schedule(sched)
```

`_exec_schedule`(`engine.py` L1374-1388)遍历 schedule yield 出的每个 step、每个指令,通过 `_INSTRUCTION_MAP` 派发到 `_exec_forward_pass`/`_exec_backward_pass`/`_exec_send_activations`/`_exec_recv_grads` 等方法。`_exec_forward_pass`(L712-803)是核心:它在 `is_pipe_partitioned` 时先把上一 stage 传来的 `(meta, local_part)` 用 `PartitionedTensor.from_meta` 拼回完整激活,然后 `super().forward(inputs)`,最后若不是 last stage 再把输出 partition 后送走;在 last stage 时调用 `self.module.loss_fn(outputs, labels)` 算 loss 并累积到 `self.total_loss`。`_exec_backward_pass`(L805-886)对称地把 grad 拼回、`outputs.backward(gradient=grad_tensors)`、释放 output buffer。

收尾的 `_exec_optimizer_step`(L1222-1257)把 `_force_grad_boundary=True` 触发 `_take_model_step`,完成权重更新。整个 batch 的 loss 通过 `_aggregate_total_loss`(L586-650)在 last stage 算好后 broadcast 给其它 stage。

### 3.7 与 ZeRO 的约束代码体现

`PipelineEngine.__init__` 第一段(`engine.py` L72-81)的三行就把约束钉死:

```python
# engine.py L72-81
def __init__(self, has_bool_tensors=False, *super_args, **super_kwargs):
    super().__init__(*super_args, **super_kwargs)
    assert isinstance(self.module, PipelineModule), "model must base PipelineModule"
    assert self.zero_optimization_stage(
    ) < ZeroStageEnum.gradients, "ZeRO-2 and ZeRO-3 are incompatible with pipeline parallelism"
    self.enable_backward_allreduce = False
```

`ZeroStageEnum`(`file:///workspace/deepspeed/runtime/zero/config.py` L81-87)是 `disabled=0 / optimizer_states=1 / gradients=2 / weights=3` 的 int Enum,`< gradients` 即 `< 2`,只允许 0 或 1。`self.enable_backward_allreduce = False` 是另一面:PP 自己调度 all-reduce(`_exec_reduce_grads` L292-300),普通引擎的反向 hook 不许插手。`_exec_reduce_tied_grads`(L274-290)开头那段长注释还专门提到,即便 ZeRO-2 的 `partition_gradients` 勉强能跑(通过 `overlapping_partition_gradients_reduce_epilogue` 补丁),也只是 demo 级别,性能未优化。

---

## 四、使用指南

### 4.1 用 LayerSpec 列表构造 PipelineModule

最简洁的用法是把 `nn.Sequential` 直接喂给 `PipelineModule`(`file:///workspace/docs/_tutorials/pipeline.md`):

```python
from deepspeed.pipe import PipelineModule
net = nn.Sequential(
    nn.Linear(in_features, hidden_dim),
    nn.ReLU(inplace=True),
    nn.Linear(hidden_dim, out_features)
)
net = PipelineModule(layers=net, num_stages=2)
```

但大模型场景应该用 `LayerSpec` 延迟构造,把 `nn.ReLU(inplace=True)` 写成 `LayerSpec(nn.ReLU, inplace=True)`:

```python
from deepspeed.pipe import PipelineModule, LayerSpec

class AlexNetPipe(PipelineModule):
    def __init__(self, num_classes=10, **kwargs):
        self.num_classes = num_classes
        specs = [
            LayerSpec(nn.Conv2d, 3, 64, kernel_size=11, stride=4, padding=2),
            LayerSpec(nn.ReLU, inplace=True),
            # ...
            LayerSpec(nn.Linear, 4096, self.num_classes),
        ]
        super().__init__(layers=specs, loss_fn=nn.CrossEntropyLoss(), **kwargs)
```

Transformer 这种需要 embedding 与 lm_head 共享权重的模型,用 `TiedLayerSpec` 把同一个 `key` 的两处层绑在一起:

```python
from deepspeed.pipe import TiedLayerSpec
specs = [
    TiedLayerSpec('embed', nn.Embedding, vocab_size, hidden_dim),
    # ... transformer blocks ...
    TiedLayerSpec('embed', nn.Linear, hidden_dim, vocab_size, bias=False),
]
```

`key='embed'` 让 `PipelineModule._index_tied_modules`(`module.py` L478-530)把所有持有这个 key 的 stage 建成一个 `dist.new_group`,反向时 `_exec_reduce_tied_grads`(`engine.py` L274-290)在其中 all-reduce 梯度,`_synchronize_tied_weights`(`module.py` L469-476)在初始化与 checkpoint 加载时 broadcast 同步权重。

### 4.2 ds_config.json pipeline 配置

```json
{
  "train_micro_batch_size_per_gpu": 8,
  "gradient_accumulation_steps": 4,
  "train_batch_size": 32,
  "pipeline": {
    "stages": 2,
    "pipe_size": 2,
    "num_stages": 2,
    "partition_method": "parameters",
    "activation_checkpoint_interval": 4,
    "pipe_partitioned": true,
    "grad_partitioned": false,
    "use_reentrant": false
  },
  "zero_optimization_stage": 1,
  "fp16": { "enabled": true }
}
```

### 4.3 关键参数表

| 参数 | 含义 | 默认/约束 |
|---|---|---|
| `num_stages` / `pipeline.stages` | pipeline stage 数,等于 PP 维度 | world_size 必须能被它整除 |
| `topology` | 自定义 `ProcessTopology`,与 `num_stages` 二选一 | 默认按 prime factor 自动构造 |
| `partition_method` | 层切分策略 | `parameters` / `uniform` / `type:[regex]` |
| `gradient_accumulation_steps` | 一个 batch 的 micro-batch 数(=1F1B 的 m) | m 越大气泡占比越低 |
| `train_micro_batch_size_per_gpu` | 单个 micro-batch 在单卡上的样本数 | 受单卡显存限制 |
| `activation_checkpoint_interval` | 激活检查点的层间隔,0 关闭 | 显存换算力 |
| `pipe_partitioned` | 激活在 stage 间是否走 `PartitionedTensor` | 仅 MP>1 时生效 |
| `grad_partitioned` | 梯度在 stage 间是否走 `PartitionedTensor` | 仅 MP>1 时生效 |
| `use_reentrant` | 激活检查点用 reentrant 还是 non-reentrant | 默认 True,大模型建议 False |
| `zero_optimization_stage` | ZeRO 阶段 | **必须 < 2**,PP 与 ZeRO-2/3 不兼容 |

### 4.4 启动命令

```bash
deepspeed --num_gpus 8 \
    --num_nodes 1 \
    train_pipe.py \
    --deepspeed_config ds_config.json \
    --pipe_parallel_size 2 \
    --model_parallel_size 2
```

`--pipe_parallel_size` 与 `--model_parallel_size` 由用户脚本读入后构造 `PipeModelDataParallelTopology(num_pp, num_mp, num_dp)` 传给 `PipelineModule(topology=...)`。

### 4.5 常见错误排查

| 报错/现象 | 根因 | 处理 |
|---|---|---|
| `ZeRO-2 and ZeRO-3 are incompatible with pipeline parallelism` | `zero_optimization_stage >= 2` | 改为 0 或 1 |
| `num_stages must divide distributed world size` | `world_size % num_stages != 0` | 调 stage 数或 GPU 数 |
| `Only train_batch() is accessible in pipeline mode` | 在 PP 引擎上调了 `engine.forward/backward/step` | 改调 `engine.train_batch(data_iter=...)` |
| pipeline 中途 `StopIteration` | `data_iter` 在 batch 中途空了 | 包 `RepeatingLoader` 自动续 |
| `SendActivation/RecvActivation` 死锁 | 首尾 stage 数据 IO 与 p2p 顺序错配 | 检查 stage 0 与 last stage 的 `LoadMicroBatch` 时机 |
| 显存 OOM 在激活而非参数 | `num_pipe_buffers` 太大 | 减小 `gradient_accumulation_steps` 或换 `InferenceSchedule` 思路 |

---

## 五、案例:3D 并行训练 Megatron GPT

本案例取自 `file:///workspace/docs/_tutorials/pipeline.md` 与 `file:///workspace/docs/_tutorials/large-models-w-deepspeed.md`。教程原文用一张图描述 8 micro-batch、2-way DP、2-stage PP 的 schedule:GPU 0/2 同一条 pipeline 交替 F/B,然后与 GPU 1/3 all-reduce(AR)梯度,最后两个 stage 各自更新权重。

`large-models-w-deepspeed.md` 进一步指出,DeepSpeed 的 3D 并行(tensor-slicing + pipeline + data/ZeRO)是把 Megatron-LM 与 DeepSpeed 融合的产物,Megatron-Turing NLG 530B、BigScience 近 200B 都基于这套代码基线。当 batch size per GPU 太小(ZeRO 通信占比过高)时,PP 可以把"有效网络带宽"按 stage 数放大,让 3D 并行在数千卡场景下仍能跑赢纯 ZeRO。

图 9-7:8 卡 GPU 上 DP=2 × PP=2 × MP=2 的 3D 并行训练拓扑(以 Megatron GPT 为例)。

```mermaid
flowchart TB
    subgraph Node0["Node 0 8 GPU"]
        subgraph Pipe0["pipeline 0  pipe=0..1, data=0"]
            S0M0["GPU0  pipe=0 mp=0"]
            S0M1["GPU1  pipe=0 mp=1"]
            S1M0["GPU4  pipe=1 mp=0"]
            S1M1["GPU5  pipe=1 mp=1"]
        end
        subgraph Pipe1["pipeline 1  pipe=0..1, data=1"]
            S0M0b["GPU2  pipe=0 mp=0"]
            S0M1b["GPU3  pipe=0 mp=1"]
            S1M0b["GPU6  pipe=1 mp=0"]
            S1M1b["GPU7  pipe=1 mp=1"]
        end
    end
    S0M0 -- "p2p 激活" --> S1M0
    S0M1 -- "p2p 激活" --> S1M1
    S0M0b -- "p2p 激活" --> S1M0b
    S0M1b -- "p2p 激活" --> S1M1b
    S0M0 == "MP allreduce" ==> S0M1
    S1M0 == "MP allreduce" ==> S1M1
    S0M0b == "MP allreduce" ==> S0M1b
    S1M0b == "MP allreduce" ==> S1M1b
    S0M0 -. "DP allreduce 梯度" .- S0M0b
    S1M0 -. "DP allreduce 梯度" .- S1M0b
    style Pipe0 fill:#e8f5e9
    style Pipe1 fill:#fff3e0
```

对应代码层面,`PipeModelDataParallelTopology(num_pp=2, num_mp=2, num_dp=2)`(`file:///workspace/deepspeed/runtime/pipe/topology.py` L244-248)的 `axes=['pipe', 'data', 'model']`、`dims=[2, 2, 2]`。`cartesian_product(range(2), range(2), range(2))` 枚举出 8 个坐标,按 row-major 映射成 rank 0-7,正如图 9-7 标注的对应关系。`PipelineParallelGrid._build_p2p_groups`(`topology.py` L373-388)给每个 rank 配对下一 stage 的 rank:rank 0(0,0,0)→ rank 4(1,0,0)、rank 1(0,0,1)→ rank 5(1,0,1),依此类推,4 条 p2p 链路与图中实线箭头一一对应。

教程里描述的 schedule 节奏对应 `TrainSchedule` 在 `micro_batches=8, stages=2` 下的展开:`total_steps = 2*(8+2-1) = 18`,前 1 个 step 是 stage 0 单独 forward mb0(填充),中间 16 个 step 是稳态 1F1B(stage 0 forward mb_k 同时 stage 1 backward mb_{k-1}),最后 1 个 step 是 stage 1 单独 backward mb7(排空)。每个 stage 的 `num_pipe_buffers = min(2-0, 8) = 2` / `min(2-1, 8) = 2`,两个 buffer 轮转就够——这就是 1F1B 显存效率的直观体现。

---

## 六、本篇小结

**三句话回顾**:Pipeline 并行把模型沿深度切成 `num_stages` 段、每段落一个 rank,通过 `LayerSpec` 声明式构造避免每卡都建整模型,通过 `ProcessTopology` 的多维笛卡尔坐标↔rank 映射把 DP×PP×MP 三轴统一进一张表;1F1B 调度(`TrainSchedule`)用 `2*(m+p-1)` 个 step 把气泡占比压到 `(p-1)/(m+p-1)`,激活与梯度通过 `p2p` 模块在相邻 stage 间点对点传递、必要时借助 `PartitionedTensor` 在 MP 维切片减通信;`PipelineEngine` 接管 allreduce 时机(`enable_backward_allreduce=False`),并以 `assert zero_stage < 2` 把 PP 与 ZeRO-2/3 的不兼容硬钉死,只允许与 ZeRO-1 共存。

**与相邻模块的关系**:

- 与 [04-ZeRO 内存优化](./04-ZeRO内存优化.md):PP 与 ZeRO-2/3 互斥、与 ZeRO-1 可共存。ZeRO 是"沿 DP 维切显存",PP 是"沿深度维切计算",两者目标不同但可在 stage 1 处叠加。PP 解决的是"单卡装不下整个深度方向"的问题,ZeRO 解决的是"单卡装不下整份参数/优化器状态"的问题。
- 与 [10-MoE 专家并行](./):MoE 沿专家维切,与 PP 正交——可以把 MoE 层作为一个 `LayerSpec` 嵌进 `PipelineModule` 的层序列里,PP 在 stage 间切、MoE 在 stage 内的专家维切。MoE 层的 all-to-all 通信发生在 stage 内,不与 PP 的 p2p 冲突。
- 与 [11-Sequence/Context Parallel](./):SP 沿序列维切激活,与 PP 互补——PP 把层切到不同 rank,SP 把序列切到不同 rank,二者可在 stage 内叠加(典型如 Megatron 的 SP+PP+TP+DP 4D 并行)。

**延伸阅读**:

- 官方 Pipeline 教程:`file:///workspace/docs/_tutorials/pipeline.md`(AlexNet 移植、Tied Layer、Memory-efficient 构造)
- 大模型训练路径选择:`file:///workspace/docs/_tutorials/large-models-w-deepspeed.md`(ZeRO vs 3D Parallelism 取舍)
- Domino 通信消除:`file:///workspace/blogs/deepspeed-domino/README.md`(TP 在多节点场景的通信隐藏,与 PP 的"沿深度切"互补)
- DeepSpeed-Megatron GPT-3 代码基线:https://github.com/deepspeedai/megatron-deepspeed(530B / BigScience 同源代码)
- 源码入口:`file:///workspace/deepspeed/pipe/__init__.py`(re-export `PipelineModule`/`LayerSpec`/`TiedLayerSpec`)
- 拓扑与调度:`file:///workspace/deepspeed/runtime/pipe/topology.py`、`file:///workspace/deepspeed/runtime/pipe/schedule.py`
- 训练引擎:`file:///workspace/deepspeed/runtime/pipe/engine.py`
- 通信层:`file:///workspace/deepspeed/runtime/pipe/p2p.py`、`file:///workspace/deepspeed/runtime/utils.py`(`PartitionedTensor`)
