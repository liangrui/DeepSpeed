# 11-并行范式之 Sequence Parallelism

## 一、本篇概览

Sequence Parallelism(序列并行,SP)是 DeepSpeed 三种并行范式中负责"沿序列维切 token"的那一档:它把一个长度为 `N` 的序列均匀切成 `P` 段,每个 rank 只持有 `N/P` 个 token 的激活,然后通过两次 `all-to-all` 把"序列切分"在 attention 之前临时变换成"注意力头切分",让每个 rank 在本地拿到完整序列但只计算 `H/P` 个头。这样一来,激活显存随 SP size 几乎线性下降,而通信量恒为 `4Nh/P`(每 link),与 `P` 反比——这是 Ulysses SP 相对 Megatron SP `4Nh` 的关键优势,也是它能把单卡 8B 模型在 4 卡 A100 上跑出 2M 上下文的根本原因。

本篇聚焦 `deepspeed/sequence/`(高层 AutoSP 接口)与 `deepspeed/runtime/sequence_parallel/`(底层 Ulysses 核心)两个目录,承接 [01-总览](./01-总览-架构与设计理念.md) 的"三大并行轴"全局视角,与 [09-Pipeline](./09-并行范式之Pipeline.md)(深度切层)、[10-MoE](./)(专家切路由)、[06-通信层](./06-通信层与加速器抽象.md)(集合通信原语)互为补充。SP 与 ZeRO-3 是天然互补关系:ZeRO 切模型状态,SP 切激活,二者在 `mesh device ("data_parallel","sequence_parallel")` 上合并成更大的 reduce group。

图 11-1:本篇在 DeepSpeed 三种并行范式中的位置。

```mermaid
flowchart LR
    P1["PP 沿深度切层"] --> P2["MoE 沿专家切路由"]
    P2 --> P3["SP 沿序列切 token"]
    P3 -. "all-to-all 切头" .-> SP["本篇 Sequence Parallel"]
    style SP fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
```

### 关键概念速览

| 概念 | 一句话定位 | 源码位置 |
|---|---|---|
| Ulysses SP | 用两次 all-to-all 在"序列切分"和"头切分"间切换的 SP 算法 | `runtime/sequence_parallel/ulysses_sp.py` |
| `UlyssesSPAttentionHF` | 面向 HuggingFace Transformers 的 Ulysses 注意力封装 | `runtime/sequence_parallel/ulysses_sp.py` |
| `DistributedAttention` | Megatron-DeepSpeed 风格的通用 SP 注意力封装 | `sequence/layer.py` |
| `_SeqAllToAll` | 可微分的 all-to-all autograd Function,支持通信/计算 overlap | `sequence/layer.py` |
| AutoSP | "一行代码 wrap 多模态模型"的高层入口 | `sequence/auto_sp.py` |
| `auto_wrap_model_for_sp` | 自动扫描模型并替换注意力层为 SP 版本 | `sequence/auto_sp.py` |
| `detect_model_sp_info` / `SPModelInfo` | 探测模型结构、定位 ViT/LLM 注意力与视觉投影层 | `sequence/autosp_detector.py` |
| `UlyssesSPViTAttention` | ViT 专用的 gather-compute-scatter SP wrapper | `sequence/autosp_vit.py` |
| `ModalityFusionSPAdapter` | 跨模态融合 adapter 基类,在 ViT→LLM 边界 gather/scatter | `sequence/autosp_fusion.py` |
| `LlavaFusionAdapter` / `InternVLFusionAdapter` / `Qwen2VLFusionAdapter` | 三种多模态架构的融合 adapter | `sequence/autosp_fusion.py` |
| `vocab_sequence_parallel_cross_entropy` | SP-aware 交叉熵,前向 all-gather loss,反向本地切片 | `sequence/cross_entropy.py` |
| `parallel_state_sp` | 简版 Megatron mpu,初始化 SP/SDP 进程组 | `runtime/sequence_parallel/parallel_state_sp.py` |
| `sequence_parallel_size` | DS 配置项,控制 SP 维度的并行度 | `deepspeed/config.json` |
| FPDT | Fully Pipelined Distributed Transformer,序列 chunk 流水 + CPU offload | `sequence/fpdt_layer.py` |

---

## 二、架构与设计原理

### 2.1 SP 模块拓扑

DeepSpeed 的 SP 代码分成两层:`deepspeed/sequence/` 是面向用户的高层 API,负责"探测模型 → 替换层 → 跨模态融合";`deepspeed/runtime/sequence_parallel/` 是底层 Ulysses 核心,负责"all-to-all 通信 + 进程组初始化 + 数据加载切分"。前者依赖后者构造好的 `process_group`。

图 11-2:SP 模块拓扑与依赖关系。

```mermaid
flowchart TB
    subgraph HighLayer["高层 API deepspeed/sequence"]
        AutoSP["auto_sp.py auto_wrap_model_for_sp"]
        Detector["autosp_detector.py detect_model_sp_info"]
        Fusion["autosp_fusion.py ModalityFusionSPAdapter"]
        ViT["autosp_vit.py UlyssesSPViTAttention"]
        Layer["layer.py DistributedAttention _SeqAllToAll"]
        CELoss["cross_entropy.py SP-aware CE"]
        FPDT["fpdt_layer.py FPDT_Attention"]
    end
    subgraph LowLayer["底层核心 deepspeed/runtime/sequence_parallel"]
        Ulysses["ulysses_sp.py UlyssesSPAttentionHF"]
        DataLoader["ulysses_sp.py UlyssesSPDataLoaderAdapter"]
        TiledMLP["ulysses_sp.py TiledMLP TiledFusedLogitsLoss"]
        MPU["parallel_state_sp.py initialize_sequence_parallel"]
    end
    AutoSP --> Detector
    AutoSP --> ViT
    AutoSP --> Layer
    Fusion --> Layer
    ViT --> MPU
    Layer --> MPU
    Ulysses --> MPU
    Ulysses --> Layer
    FPDT --> Layer
    style AutoSP fill:#fff9c4,stroke:#f9a825
    style Ulysses fill:#ffe0b2,stroke:#ef6c00
    style MPU fill:#c8e6c9,stroke:#388e3c
```

`sequence/__init__.py`(`file:///workspace/deepspeed/sequence/__init__.py`)只导出 7 个公共符号:`detect_model_sp_info`、`SPModelInfo`、`UlyssesSPViTAttention`、三个 fusion adapter、`auto_wrap_model_for_sp`。这是 AutoSP 的"一行调用"入口面,其余内部模块都通过它们间接驱动。

### 2.2 Ulysses SP 原理

Ulysses SP 的核心思想用一句话概括:**在 attention 之前把 `[seq, hidden]` 重排成 `[seq/P, hidden*P]`,让每个 rank 跑完整序列但只算 `H/P` 个头**。这样 attention 计算语义等价于单卡,而 attention 之外的 FFN/LayerNorm 都直接吃本地 `seq/P` 切片,激活显存降为 `1/P`。

图 11-3:Ulysses SP 数据流(以 P=2、H=4 为例)。

```mermaid
flowchart LR
    In["input seq_len, hidden 每个 rank 都有完整"]
    In -- "head 切分 reshape" --> Local["local_seq, H, head_dim"]
    Local -- "all-to-all 沿 head 维" --> Heads["seq, H/P, head_dim 每个 rank 完整序列"]
    Heads -- "attention" --> Ctx["context seq, H/P, head_dim"]
    Ctx -- "all-to-all 沿 seq 维" --> Out["local_seq, H, head_dim 还原切分"]
    style In fill:#e1f5ff,stroke:#0288d1
    style Heads fill:#fff9c4,stroke:#f9a825
    style Out fill:#c8e6c9,stroke:#388e3c
```

两次 all-to-all 的方向相反:第一次把"序列切分"换成"头切分"(scatter_idx=head, gather_idx=seq),attention 计算完后再换回来(scatter_idx=seq, gather_idx=head)。`DistributedAttention.forward`(`file:///workspace/deepspeed/sequence/layer.py` L387-460)就是这两次 all-to-all 加中间一次 `local_attn`:

```python
query_layer = _SeqAllToAll.apply(self.spg, query, self.scatter_idx, self.gather_idx, batch_dim_idx, ...)
key_layer   = _SeqAllToAll.apply(self.spg, key, self.scatter_idx, self.gather_idx, batch_dim_idx, ...)
value_layer = _SeqAllToAll.apply(self.spg, value, self.scatter_idx, self.gather_idx, batch_dim_idx, ...)
context_layer = self.local_attn(query_layer, key_layer, value_layer, *args, **kwargs)
output = _SeqAllToAll.apply(self.spg, context_layer, self.gather_idx, self.scatter_idx, batch_dim_idx, ...)
```

通信量分析(参考 `blogs/deepspeed-ulysses/README.md`):QKV all-to-all 总量 `3Nh`,context all-to-all 总量 `Nh`,合计 `4Nh`;在 NVSwitch+fat-tree 拓扑下每 link 实际通信 `4Nh/P`,**与 P 反比**。而 Megatron SP 用的是 `all-gather + reduce-scatter`,每 link `4Nh`,**与 P 无关**——这是 Ulysses 在大 P 下吞吐更高的根本原因。

### 2.3 AutoSP 自动 wrap 流程

`auto_wrap_model_for_sp`(`file:///workspace/deepspeed/sequence/auto_sp.py` L42-126)把多模态模型的"找到 attention → 替换成 SP 版本"两步合并成一次调用。它对 ViT 注意力和 LLM 注意力采取截然不同的策略:ViT 直接 wrap,LLM 只警告不替换。

图 11-4:AutoSP 探测与替换流程。

```mermaid
flowchart TD
    A["用户模型 nn.Module"] --> B["detect_model_sp_info 递归 named_modules"]
    B --> C{"找到 ViT 注意力?"}
    C -- "是" --> D["查 _VIT_HAS_CLS_TOKEN 表"]
    D --> E["UlyssesSPViTAttention 包裹原层"]
    E --> F["_set_module_by_name 原地替换"]
    C -- "否" --> G{"找到 LLM 注意力?"}
    G -- "是" --> H["只 emit warning 不替换"]
    G -- "否" --> I["raise ValueError"]
    F --> J{"vision_projection 存在?"}
    H --> J
    J -- "是" --> K["warning 提示手动接 fusion adapter"]
    J -- "否" --> L["返回 wrapped model"]
    K --> L
    style B fill:#fff9c4,stroke:#f9a825
    style E fill:#ffe0b2,stroke:#ef6c00
    style H fill:#ffcdd2,stroke:#c62828
```

ViT 注意力走自动 wrap 是因为 ViT 的 `hidden_states → hidden_states` 接口与 `UlyssesSPViTAttention` 完全兼容;LLM 走 HuggingFace `hidden_states` 接口,而 `DistributedAttention` 期望 Megatron 风格的 `(query, key, value)` 三参接口,自动 wrap 会直接出错——所以只发警告,要求用户手动配置(`auto_sp.py` L99-113)。

### 2.4 与 DP/TP 的组合:mesh device

SP 在 DeepSpeed 里被建模成 `DeviceMesh("data_parallel", "sequence_parallel")` 的第二维:DP 维做梯度 all-reduce,SP 维做 all-to-all。这两个维度的乘积等于 `world_size`,`sequence_parallel_size` 必须整除 `world_size`。

图 11-5:8 卡 GPU 上 DP=2 × SP=4 的 mesh device 排布。

```mermaid
flowchart TB
    subgraph Mesh["DeviceMesh data_parallel=2 sequence_parallel=4"]
        subgraph DP0["data_parallel=0"]
            SP00["rank0 sp=0"]
            SP01["rank1 sp=1"]
            SP02["rank2 sp=2"]
            SP03["rank3 sp=3"]
        end
        subgraph DP1["data_parallel=1"]
            SP10["rank4 sp=0"]
            SP11["rank5 sp=1"]
            SP12["rank6 sp=2"]
            SP13["rank7 sp=3"]
        end
    end
    SP00 -. "all-to-all SP 通信" .-> SP01
    SP01 -. "all-to-all" .-> SP02
    SP02 -. "all-to-all" .-> SP03
    SP10 -. "all-to-all" .-> SP11
    SP00 == "ZeRO allreduce 梯度" ==> SP10
    SP01 == "ZeRO allreduce 梯度" ==> SP11
    style DP0 fill:#e8f5e9
    style DP1 fill:#fff3e0
```

`parallel_state_sp.initialize_sequence_parallel`(`file:///workspace/deepspeed/runtime/sequence_parallel/parallel_state_sp.py` L17-58)实际建出两个进程组:`_SEQUENCE_PARALLEL_GROUP`(同 DP replica 内的 SP ranks,例如 rank0-3)做 SP 通信;`_SEQUENCE_DATA_PARALLEL_GROUP`(同 SP rank 跨 DP replica,例如 rank0/4)做 ZeRO 梯度 reduce。后者 world size = `data_parallel_size = world_size / sp_size`,把 SP 切片拼成完整的"逻辑 DP"维度,让 ZeRO-3 把模型状态切在 `DP×SP` 之上。

源码关键两段(`parallel_state_sp.py` L40-58):

```python
# SP 组:每个 DP replica 内的连续 sp_size 个 rank
for i in range(num_sequence_parallel_groups):
    ranks = range(i * sequence_parallel_size, (i + 1) * sequence_parallel_size)
    group = dist.new_group(ranks)
    if rank in ranks:
        _SEQUENCE_PARALLEL_GROUP = group

# SDP 组:跨 DP replica 同 sp_rank 的 rank,用于 ZeRO reduce
for i in range(num_sequence_data_parallel_groups):
    ranks = range(i * sequence_data_parallel_size, (i + 1) * sequence_data_parallel_size)
    group = dist.new_group(ranks)
    if rank in ranks:
        _SEQUENCE_DATA_PARALLEL_GROUP = group
```

注意 `sequence_data_parallel_size = sequence_parallel_size * data_parallel_size`,这意味着 SDP 组其实是"该 SP rank 所在的整个 DP×SP 子树"。文件末尾还有 `get_model_parallel_rank = get_sequence_parallel_rank`(L94-96)——SP 维被直接 alias 成了 MP 维,这是为了兼容 Megatron 的 mpu 接口。

### 2.5 设计权衡

**为何 Ulysses 比 Megatron SP 通信更低?** Megatron SP 用 `all-gather + reduce-scatter` 在 attention 前后各做两次,本质是"先拼回完整序列再算,算完再切回去";每次集合通信的每-link 代价是 `M`(不是 `M/P`),因为 ring 算法下每个 rank 都要把数据绕一圈。Ulysses 改成 `all-to-all`,每-link 实际代价 `M/P`,**通信量随 P 线性下降**。这是 Ulysses 在 P≥8 时几乎把通信"压没"的根本原因,也是它能跑 1M+ 序列的物理基础。

**为何需要 fusion adapter?** 多模态模型在 ViT→LLM 边界处有个"异质结构"问题:ViT 输出 `[bs, num_patches, vit_hidden]` 切成 P 片,LLM 期望 `[bs, fused_seq, lm_hidden]` 切成 P 片,但中间的"image placeholder → visual token"替换是 token 级别的、按文本位置 splice 的——不能简单 all-gather 后再切。`ModalityFusionSPAdapter`(`file:///workspace/deepspeed/sequence/autosp_fusion.py` L78-169)统一做 "gather visual → splice into text → pad → scatter" 四步,但 splice 逻辑因模型而异(LLaVA 是多对多替换、InternVL 是 1-to-1 替换、Qwen2-VL 是 start/end token 包夹),所以用模板方法模式让子类 override `_splice_visual_into_text`。

**为何 ViT SP 用 gather-compute-scatter 而非标准 Ulysses?** ViT 自注意力是 non-causal 的,每个 patch token 要 attend 到所有其他 patch,本地 `seq/P` 切片算 attention 会丢失跨切片信息。`UlyssesSPViTAttention`(`file:///workspace/deepspeed/sequence/autosp_vit.py`)因此走"全序列 gather → 算 attention → 散回本地切片"的特殊路径——只在 attention 内部用完整序列,attention 外的 FFN/LN 仍享受 SP 切片的激活节省。

---

## 三、关键流程逐步解读

### 3.1 Ulysses SP forward 时序

`UlyssesSPAttentionHF.forward`(`file:///workspace/deepspeed/runtime/sequence_parallel/ulysses_sp.py` L229-391)是面向 HF Transformers 的 Ulysses 实现入口。它接收 HF 标准 `[bs, num_heads, sl, head_dim]` 的 QKV,内部完成形状校验、all-to-all、attention 调用、再 all-to-all 还原。

图 11-6:Ulysses SP forward 时序(P=2)。

```mermaid
sequenceDiagram
    participant HF as HF Attention forward
    participant USP as UlyssesSPAttentionHF
    participant Comb as _combine_local_sequences
    participant Part as _partition_global_sequence
    participant Core as self.attn sdpa/flash_attn
    Note over HF,Core: 输入 Q K V 形状 bs, num_heads, sl_local, head_dim
    HF->>USP: forward module, query, key, value, mask, kwargs
    USP->>USP: all_gather position_ids 拼成全局位置
    USP->>Comb: _combine_local_sequences query/key/value
    Comb->>Comb: reshape sl_l, bs, ws, hc_l, hs
    Comb->>Comb: _DimZeroAllToAll all-to-all 沿 ws 维
    Comb->>Core: 返回 sl, bs, hc_l, hs 完整序列本地头
    Core->>Core: 调用 sdpa/flash_attn 算 attention
    Core->>Part: 返回 context bs, sl, hc_l, hs
    Part->>Part: reshape ws, sl_l, bs, em_l
    Part->>Part: _DimZeroAllToAll all-to-all 还原
    Part->>HF: 返回 bs, sl_l, em 切回序列分片
```

forward 里两个关键设计:

1. **`position_ids` 强制 all-gather**(`ulysses_sp.py` L285-294)。HF Trainer 默认给每个 SP rank 生成 `[0..chunk_len-1]` 的本地 position_ids,all-to-all 后看起来像"打包序列",会破坏 sdpa/flex_attention 的 causal mask。`UlyssesSPDataLoaderAdapter` 在 batch 切片前就把全局 position_ids 放进去,这里再 all-gather 重组。源码里有一段 14 行的 assert 把这个约束钉死(L285-291)。

2. **`_combine_local_sequences` 与 `_partition_global_sequence` 互为逆运算**(`ulysses_sp.py` L166-227)。前者把 `[sl_l, bs, hc, hs]` 通过 reshape + all-to-all 变成 `[sl, bs, hc_l, hs]`(序列拼回、头切片);后者反向,把 `[sl, bs, em_l]` 变成 `[sl_l, bs, em]`(序列切片、头拼回)。中间夹一次 `self.attn(...)` 就是完整的 SP attention。

### 3.2 auto_wrap_model_for_sp 探测与替换

`auto_wrap_model_for_sp(model, process_group)`(`file:///workspace/deepspeed/sequence/auto_sp.py` L42-126)的工作流分四步:

**第一步:探测。** 调 `detect_model_sp_info(model)` 拿到 `SPModelInfo`,内含三个字段:`vit_attn_modules`、`llm_attn_modules`、`vision_projection_module`。如果两个 attention 列表都空,直接 `raise ValueError` 提示用户去 `autosp_detector._VIT_ATTN_CLASSNAMES` 注册新架构(L76-80)。

**第二步:wrap ViT。** 对每个 ViT 注意力层,查 `_VIT_HAS_CLS_TOKEN` 表得到 `has_cls` 标志(未知架构默认 True 作安全 fallback),然后 `UlyssesSPViTAttention(module, process_group, has_cls_token=has_cls)` 包一层,再用 `_set_module_by_name` 原地替换(L85-92)。

**第三步:跳过 LLM。** 对每个 LLM 注意力层只 `logger.warning`,不替换。原因写在 docstring 里:`DistributedAttention` 期望 Megatron 风格的 `(query, key, value)` 三参接口,而 HuggingFace 的 `LlamaAttention`/`MistralAttention`/`Qwen2Attention` 等都用 `hidden_states` 单参接口,wrap 后第一帧 forward 就会出错(L104-113)。

**第四步:提示 vision projection。** 如果探测到 `mm_projector`/`multi_modal_projector` 等投影层,emit warning 告诉用户 Phase 2 还没自动化,要手动接 `ModalityFusionSPAdapter`(L118-124)。

`_set_module_by_name`(`auto_sp.py` L134-140)是个递归 `getattr` 沿 dotted name 走到父节点,再 `setattr` 替换最后一级。这种"原地替换"模式让 wrap 后的模型仍是原来的 `nn.Module` 树,所有外部引用都不会失效。

### 3.3 SPModelInfo 数据结构与探测规则

`SPModelInfo`(`file:///workspace/deepspeed/sequence/autosp_detector.py` L72-81)是 dataclass,三个字段都是 `(dotted_name, module)` 元组的列表/Optional:

```python
@dataclass
class SPModelInfo:
    vit_attn_modules: List[Tuple[str, nn.Module]] = field(default_factory=list)
    llm_attn_modules: List[Tuple[str, nn.Module]] = field(default_factory=list)
    vision_projection_module: Optional[Tuple[str, nn.Module]] = None
```

`detect_model_sp_info(model)`(L89-115)的逻辑非常直白:遍历 `model.named_modules()`,拿 `type(module).__name__` 去匹配三个常量集合。注册表是文件顶部的三个常量:

- `_VIT_ATTN_CLASSNAMES`(L22-30):`ViTAttention`、`CLIPAttention`、`SiglipAttention`、`InternVisionAttention`、`Qwen2VLVisionAttention`、`Idefics2VisionAttention`、`PaliGemmaVisionAttention`。
- `_VIT_HAS_CLS_TOKEN`(L35-43):同样的类名 → bool,记录该架构是否在序列头有 `[CLS]` token。`ViTAttention`/`CLIPAttention` 是 True,其余 False。
- `_LLM_ATTN_CLASSNAMES`(L46-56):`LlamaAttention`、`MistralAttention`、`Qwen2Attention`、`InternLM2Attention`、`GemmaAttention`、`Phi3Attention`、`GPTNeoXAttention`、`FalconAttention`、`MptAttention`。
- `_VISION_PROJ_KEYWORDS`(L59-65):`visual_projection`、`mm_projector`、`vision_proj`、`multi_modal_projector`、`img_projection`,只记录最外层第一个匹配(L111-113),避免嵌套投影层被双重 wrap。

添加对新架构的支持只需把类名加进对应集合,这是 AutoSP 的可扩展性根基。

### 3.4 跨模态 fusion adapter

`ModalityFusionSPAdapter`(`file:///workspace/deepspeed/sequence/autosp_fusion.py` L78-169)是基类,定义了跨模态融合的统一四步流程。它的 forward 入参是 `(visual_features, text_embeds, input_ids)`,出参是 `[bs, local_fused_len, lm_hidden]`——已经按 SP 切好的融合序列。

图 11-7:ModalityFusionSPAdapter 的 gather-splice-scatter 工作流。

```mermaid
flowchart TB
    VF["visual_features bs, local_v, vit_hidden"]
    VF -- "self.projection 投影" --> VE["visual_embeds bs, local_v, lm_hidden"]
    VE -- "all_gather 拼 P 片" --> FV["full_visual bs, total_v, lm_hidden"]
    TE["text_embeds bs, text_seq, lm_hidden"]
    TE -- "_splice_visual_into_text" --> Fused["fused bs, fused_len, lm_hidden"]
    FV -- "按 placeholder 替换" --> Fused
    Fused -- "pad 到 P 整除" --> Padded["fused bs, padded_len, lm_hidden"]
    Padded -- "按 rank 切片 scatter" --> Out["bs, local_fused_len, lm_hidden"]
    style FV fill:#fff9c4,stroke:#f9a825
    style Fused fill:#ffe0b2,stroke:#ef6c00
    style Out fill:#c8e6c9,stroke:#388e3c
```

四个子类各自 override `_splice_visual_into_text`,对应四种多模态架构的 splice 规则:

- **`LlavaFusionAdapter`**(L172-227):LLaVA 风格——找到所有 `image_token_id` placeholder(默认 `-200`),按 placeholder 个数把 visual token 均分 N 段,逐段替换。典型场景是单图、一个 placeholder 占位一整段 visual tokens;多图时假设每张图贡献等量 token。
- **`InternVLFusionAdapter`**(L230-262):InternVL 风格——`<IMG_START> <IMG_CONTEXT>×N <IMG_END>` 结构,每个 `IMG_CONTEXT` token 1-to-1 对应一个 ViT visual token,所以替换是 in-place 写入 `out[i, ctx_pos] = visual_embeds[i, :n]`,**序列长度不变**。
- **`Qwen2VLFusionAdapter`**(L265-366):Qwen2-VL 风格——不继承基类(因为 __init__ 签名不同,需要 `vision_start_token_id` + `vision_end_token_id` 两个参数),自己实现完整 forward;splice 时枚举所有 `(start, end)` 对,把内部 placeholder 位置 1-to-1 替换成 visual embeds,**序列长度也不变**。

最后一步 padding + scatter 是统一的:`pad = (world_size - total_len % world_size) % world_size`,然后 `fused[:, rank*local_len:(rank+1)*local_len]`(L146-153)。这保证每个 SP rank 拿到等长的切片,后续 LLM 的 SP attention 才能正确 all-to-all。

### 3.5 SP-aware cross entropy

`vocab_sequence_parallel_cross_entropy`(`file:///workspace/deepspeed/sequence/cross_entropy.py` L59-60)是 SP 模式下专用的交叉熵。普通 CE 在 `[S, B, V]` 的完整 logits 上算,SP 模式下每个 rank 只持有 `[S/P, B, V]` 切片——直接算 CE 会丢失其他 rank 的归一化项。

`_VocabSequenceParallelCrossEntropy.forward`(L13-39)的做法:

```python
softmax = torch.nn.functional.softmax(vocab_seq_parallel_logits, dim=-1)
loss = torch.nn.functional.nll_loss(softmax.log().view(-1, V), target.view(-1), reduction='none')
loss_all = torch.empty(seqlen, batch_size, ...)  # seqlen = S,完整长度
dist.all_gather_into_tensor(loss_all, loss, group=sp_group)
```

注意 softmax 是沿 vocab 维做的,**每个 rank 独立算本地切片的 softmax 完全正确**(分母只依赖该位置的 logits 分布);只有最后的 loss 聚合需要 all-gather,因为每个 rank 只算了自己那 `S/P` 个位置的 loss。

backward(L41-56)更巧:梯度公式是 `softmax - onehot(target)`,只在前向的本地切片上需要更新,所以 `grad_input[arange, target] -= 1` 后再乘以 `grad_output[本rank切片]`,**全程不需要任何额外的集合通信**——前向的 all-gather 在 backward 里被"对偶的 local 切片"抵消掉了。这是 SP CE 设计上最优雅的地方。

### 3.6 mesh device 构造与 sequence_parallel_size 配合

`initialize_sequence_parallel(sequence_parallel_size)`(`file:///workspace/deepspeed/runtime/sequence_parallel/parallel_state_sp.py` L17-58)接受单一参数 `sequence_parallel_size`,内部推出三个派生量:

```python
data_parallel_size = world_size // sequence_parallel_size
sequence_data_parallel_size = sequence_parallel_size * data_parallel_size  # = world_size
num_sequence_parallel_groups = world_size // sequence_parallel_size          # = data_parallel_size
```

这里 `sequence_data_parallel_size == world_size` 看似冗余,但语义上明确:**SDP 组的 world size 等于整个 world_size**,意味着 ZeRO-3 在 SDP 维上做 partition 等价于"跨所有 rank 切模型状态"。这正是 Ulysses 与 ZeRO-3 协同的关键——ZeRO-3 不再只切在 DP 维,而是切在 `DP×SP` 上,把 SDP group 当成更"大"的 DP group 用。

启动时,`UlyssesSPAttentionHF.register_with_transformers`(`ulysses_sp.py` L393-561)会自动调 `mpu.initialize_sequence_parallel(sequence_parallel_size=...)`(L442),用户不需要显式 init。返回的 `mpu` 对象被 `deepspeed.initialize(..., mpu=mpu)` 接收,引擎内部用它定位 SP/SDP group。

`sequence_parallel_size` 在 `ds_config.json` 里顶层声明:

```json
{
  "train_micro_batch_size_per_gpu": 1,
  "sequence_parallel_size": 4,
  "zero_optimization": { "stage": 3 }
}
```

合法约束:`world_size % sequence_parallel_size == 0`、`attn_head_count % sequence_parallel_size == 0`、`seq_length % sequence_parallel_size == 0`(`ulysses_sp.py` L145-150)。

### 3.7 UlyssesSPViTAttention:ViT 专用的 gather-compute-scatter

ViT 的 SP 实现不走标准的"head 切分 + all-to-all",而是"全序列 gather + 本地 attention + 散回切片"。原因是 ViT 自注意力是 non-causal,每个 patch 要看到所有 patch,标准 Ulysses 在本地 `seq/P` 上算 attention 会丢信息。

`UlyssesSPViTAttention.forward`(`file:///workspace/deepspeed/sequence/autosp_vit.py` L76-175)三步走:

**Step 1:all-gather 重组完整序列**(L113-136)。这里有个 padding 处理细节:不同 rank 的 `local_patch_len` 可能不等(当 `num_patches % world_size != 0`),所以先 all-gather 每个 rank 的长度,再 zero-pad 到 max 长度做 all-gather,最后**在 cat 之前 strip padding**——保证 wrapped attention 永远只看到真实 token,不会被 padding 污染 softmax。

**Step 2:调原始 attention**(L141-153)。可选 prepend CLS token,然后 `self.attn(full_input, **kwargs)` 调原始 ViT attention。返回值兼容 tuple(`attn_output, attn_weights`)和单 tensor 两种 HF 风格。

**Step 3:scatter 回本地切片**(L160-175)。按 `cumsum(all_lens)` 算每个 rank 的 offset,而不是简单的 `rank * max_local_len`——因为前一步 strip 了 padding,offset 必须按真实长度算。

`has_cls_token` 参数控制是否把序列第一个 token 当 CLS 处理:`ViTAttention`/`CLIPAttention` 是 True,`SiglipAttention`/`InternVisionAttention`/`Qwen2VLVisionAttention` 等较新架构是 False(查表 `_VIT_HAS_CLS_TOKEN`)。CLS token 在每个 rank 上都复制一份,不参与 SP 切分。

### 3.8 FPDT:序列 chunk 流水 + CPU offload

`FPDT_Attention`(`file:///workspace/deepspeed/sequence/fpdt_layer.py` L1041-1110)是 Ulysses-Offload 论文的核心实现,把"超长序列 attention"切成 `num_chunks` 个 chunk,每个 chunk 走完整的 all-to-all + flash_attn,通过 CPU↔GPU 双缓冲 offload 把单卡显存压到 `1/u`。

`FPDT_InputConstruct.generate`(L107-132)在 attention 之前做"负载均衡 chunk 重排":把全局序列按 chunk_size 切成 `totalChunks = global_seq_len / chunk_size` 份,再 reshape 成 `[num_chunk_per_gpu, sp_size]` 后转置,让每个 GPU 拿到的 chunk 不连续——这样 chunk 之间在 KV cache 上是顺序的,但分配到各 rank 是交错的,避免最后一个 rank 因为序列尾部全是 padding 而负载不足。

`_FPDTGPUOffloadingAttentionImpl_`(L545-1038)是带 offload 的版本,通过 `SequenceChunk` 类(L497-542)管理 GPU/CPU 双缓冲:`load_to_gpu()` 把 pinned-memory CPU chunk 异步拷回 GPU,`offload()` 释放 GPU 副本。compute_stream 和 offload_stream 之间用 `wait_stream` 同步,实现"算当前 chunk 时预取下一个 chunk"的流水。

`TiledMLP`、`TiledFusedLogitsLoss`(同文件 `ulysses_sp.py` L943-1216)是同套思路在 MLP 和 loss 上的扩展:把序列切成 N 片,逐片算 forward,backward 里重算 forward 拿到中间激活再反向。`TiledFusedLogitsLoss` 尤其关键——它**不构造完整 logits 张量**,直接在 sharded logits 上算 loss,把 LM head 的 `[seq, vocab]` 大矩阵显存从 `O(seq·vocab)` 压到 `O(seq·vocab/N)`。

---

## 四、使用指南

### 4.1 ds_config.json 配置

最小可用配置:

```json
{
  "train_micro_batch_size_per_gpu": 1,
  "sequence_parallel_size": 4,
  "zero_optimization": { "stage": 3 },
  "optimizer": {
    "type": "Adam",
    "params": { "lr": 1e-3 }
  }
}
```

SP 必须搭配 ZeRO-3 才能享受"模型状态也切在 SDP 维"的收益;ZeRO-1/2 也能跑但失去模型大小扩展性。

### 4.2 Python 训练代码(面向 HF Transformers)

完整训练循环参考 `docs/_tutorials/ulysses-alst-sequence-parallelism.md`(`file:///workspace/docs/_tutorials/ulysses-alst-sequence-parallelism.md`):

```python
# train.py
from deepspeed.runtime.sequence_parallel.ulysses_sp import (
    UlyssesSPAttentionHF, UlyssesSPDataLoaderAdapter)
from deepspeed.runtime.utils import move_to_device
from deepspeed.utils import groups
from torch import tensor
from transformers import AutoModelForCausalLM
import deepspeed
import deepspeed.comm as dist
import torch

model_name_or_path = 'meta-llama/Llama-2-7b-hf'
seq_length = 8192
sequence_parallel_size = 4
micro_batch_size = 1

config_dict = {
    "train_micro_batch_size_per_gpu": 1,
    "zero_optimization": {"stage": 3},
    "optimizer": {"type": "Adam", "params": {"lr": 1e-3}},
    "sequence_parallel_size": sequence_parallel_size,
}

dist.init_distributed(dist_backend='nccl', dist_init_required=True)

# 关键 1:Ulysses 注入 HF Transformers(必须在 from_pretrained 之前)
mpu = UlyssesSPAttentionHF.register_with_transformers(
    model_name_or_path=model_name_or_path,
    core_attn_implementation="sdpa",          # 或 flash_attention_2 / flex_attention
    sequence_parallel_size=sequence_parallel_size,
    micro_batch_size=micro_batch_size,
    seq_length_is_variable=True,             # 默认 True,按 batch 重算形状
)

model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.bfloat16)
model, _, _, _ = deepspeed.initialize(
    config=config_dict, model=model,
    model_parameters=model.parameters(), mpu=mpu)

# 关键 2:用 SP DataLoader 适配器切 batch
sp_group = groups._get_sequence_parallel_group()
sp_world_size = groups._get_sequence_parallel_world_size()
sp_rank = groups._get_sequence_parallel_rank()
dl = UlyssesSPDataLoaderAdapter(
    dl, sp_rank=sp_rank, sp_group=sp_group,
    sp_world_size=sp_world_size, device=model.device)

for iter, batch in enumerate(dl):
    batch = move_to_device(batch, model.device)
    outputs = model(**batch)
    shift_labels = batch["shift_labels"]   # adapter 已 pre-shift
    loss = model.module.loss_function(
        logits=outputs.logits, labels=None,
        shift_labels=shift_labels,
        vocab_size=model.module.config.vocab_size)

    # 关键 3:跨 SP rank 加权聚合 loss(可微)
    losses_per_rank = torch.distributed.nn.functional.all_gather(
        loss, group=sp_group)
    good_tokens = (shift_labels != -100).view(-1).sum()
    good_tokens_per_rank = torch.distributed.nn.functional.all_gather(
        good_tokens, group=sp_group)
    total_loss = sum(losses_per_rank[r] * good_tokens_per_rank[r]
                     for r in range(sp_world_size))
    loss = total_loss / max(sum(good_tokens_per_rank), 1)

    model.backward(loss)
    model.step()
```

### 4.3 多模态模型的 AutoSP 用法

参考 `sequence/auto_sp.py` docstring(`file:///workspace/deepspeed/sequence/auto_sp.py` L5-30):

```python
from deepspeed.sequence.auto_sp import auto_wrap_model_for_sp
from deepspeed.sequence.autosp_fusion import LlavaFusionAdapter
from deepspeed.utils import groups

model, _, _, _ = deepspeed.initialize(config=ds_config, model=model, ...)
sp_group = groups._get_sequence_parallel_group()

# 1. 自动 wrap ViT attention;LLM attention 仅警告
model = auto_wrap_model_for_sp(model, process_group=sp_group)

# 2. 手动接 fusion adapter(Phase 2 尚未自动化)
model.mm_projector = LlavaFusionAdapter(
    model.mm_projector, sp_group, image_token_id=IMAGE_TOKEN_ID)
```

### 4.4 关键参数表

| 参数 | 位置 | 含义 | 约束 |
|---|---|---|---|
| `sequence_parallel_size` | ds_config.json 顶层 | SP 维度并行度 | `world_size % sp_size == 0` |
| `core_attn_implementation` | `register_with_transformers` | 底层 attention 后端 | `sdpa` / `flash_attention_2` / `flex_attention` / `kernels-community/flash-attn2`;不支持 `eager` |
| `seq_length_is_variable` | `register_with_transformers` | 是否每帧按 batch 重算形状 | 默认 True,固定长度可设 False 省 ~µs |
| `seq_length` | `register_with_transformers` | 全局序列长度 | 必须 `sp_size` 整除;仅 `is_variable=False` 时生效 |
| `disable_in_eval` | `UlyssesSPAttentionHF.__init__` | eval 时是否绕过 SP | HF Trainer eval 数据分布不同时建议 True |
| `micro_batch_size` | `register_with_transformers` | 单卡 micro batch | 与 `train_micro_batch_size_per_gpu` 一致 |
| `has_cls_token` | `UlyssesSPViTAttention.__init__` | ViT 是否有 CLS token | 未知架构默认 True |
| `image_token_id` | `ModalityFusionSPAdapter.__init__` | LLaVA 风格 image placeholder | 默认 -200 |
| `vision_start_token_id` / `vision_end_token_id` | `Qwen2VLFusionAdapter.__init__` | Qwen2-VL 边界 token id | 必填 |

### 4.5 启动命令

```bash
$ deepspeed --num_gpus=8 train.py
```

或带 NCCL 调试:

```bash
$ NCCL_DEBUG=INFO deepspeed --num_gpus=8 train.py
```

建议同时设环境变量以缓解显存碎片:

```bash
$ export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 4.6 常见错误排查

| 错误信息 | 根因 | 解决 |
|---|---|---|
| `Attention head count H is not divisible by SP size P` | `attn_head_count % sp_size != 0` | 调整 `sp_size` 或换模型 |
| `KV attention head count ... not divisible by SP size` | GQA/MQA 下 `kv_heads` 与 `sp_size` 关系不满足 | `kv_heads % sp_size == 0` 或 `sp_size % kv_heads == 0` |
| `batch's seqlen=... isn't divisible by sp-size=...` | 序列长度未对齐 | 在 collator 里 pad 到 `sp_size` 整除 |
| `Ulysses SP requires position_ids in every forward() call` | Trainer 没有把 position_ids 传进 batch | 用 `UlyssesSPDataLoaderAdapter` 或在 collator 里手动加 |
| `transformers>=4.51.3 is required` | HF 版本过低 | `pip install -U transformers>=4.51.3` |
| `eager attn_implementation isn't currently supported` | 用了 eager 后端 | 换 `sdpa` / `flash_attention_2` / `flex_attention` |
| `IndexError: tuple index out of range`(backward) | PyTorch < 2.3 的 `all_gather` backward bug | 升级 PyTorch≥2.3,或改用 weighted `all_reduce` |
| `auto_wrap_model_for_sp: no recognisable attention modules found` | 模型架构未注册 | 把 attention 类名加进 `_VIT_ATTN_CLASSNAMES` 或 `_LLM_ATTN_CLASSNAMES` |
| `AutoSP: LLM attention ... uses a HuggingFace hidden_states interface that is incompatible` | 这是 warning 不是错误 | 手动配置 LLM SP,或忽略(仅 ViT 走 SP) |

---

## 五、案例:LLaMA-8B 长序列训练

案例取自 `docs/_tutorials/ulysses-alst-sequence-parallelism.md`(`file:///workspace/docs/_tutorials/ulysses-alst-sequence-parallelism.md`):LLaMA-8B 在 H100 单卡上跑 500K token 序列,单节点 8 卡跑到 3.7M,4 节点(32 卡)跑到 15M。关键技术栈是 ALST(Arctic Long Sequence Training)= Ulysses SP + ZeRO-3 + 激活检查点 CPU offload + Tiled MLP + Liger-kernel。

图 11-8:4 卡 GPU 上 8K 序列的 SP 切分示意(P=4,每卡持 2K token)。

```mermaid
flowchart TB
    subgraph FullSeq["全局序列 seq_len=8192"]
        T0["token 0-2047"]
        T1["token 2048-4095"]
        T2["token 4096-6143"]
        T3["token 6144-8191"]
    end
    subgraph GPUs["4 张 GPU 各持 2K token"]
        G0["GPU0 rank0 sp=0 持 token 0-2047"]
        G1["GPU1 rank1 sp=1 持 token 2048-4095"]
        G2["GPU2 rank2 sp=2 持 token 4096-6143"]
        G3["GPU3 rank3 sp=3 持 token 6144-8191"]
    end
    T0 --> G0
    T1 --> G1
    T2 --> G2
    T3 --> G3
    G0 -- "all-to-all 沿 head 维" --> G1
    G1 -- "all-to-all" --> G2
    G2 -- "all-to-all" --> G3
    Note["attention 时每卡拿到完整 8K 序列 但只算 H/4 个头"]
    style FullSeq fill:#e1f5ff,stroke:#0288d1
    style GPUs fill:#fff9c4,stroke:#f9a825
```

激活显存收益:8B 模型、8K 序列、`hidden_size=4096`、`num_layers=32`。无 SP 时单卡激活约 `8K × 4096 × 32 × 2B ≈ 2 GB`(粗算,不含 attention 中间量);SP=4 时降到 `2K × 4096 × 32 × 2B ≈ 0.5 GB`,**4 倍节省**。attention 内部因为要 gather 全序列,Q×K 矩阵仍是 `8K × 8K`,但用 flash_attn 不显式构造该矩阵,实际峰值受控。

通信开销:每次 transformer layer 4 次 all-to-all(3 次 QKV + 1 次 context),每 link `4 × 8192 × 4096 × 2B / 4 = 64 MB`。H100 NVLink 带宽 900 GB/s,通信耗时约 70 µs,远小于一次 attention 计算的几百 µs——这就是 Ulysses 在大 P 下能维持 55%+ MFU 的原因。

教程里给出的完整训练循环会输出:

```bash
$ deepspeed --num_gpus 2 train.py
0: loss=tensor(10.4248, device='cuda:0', grad_fn=<DivBackward0>)
1: loss=tensor(10.4248, device='cuda:0', grad_fn=<DivBackward0>)
2: loss=tensor(10.3818, device='cuda:0', grad_fn=<DivBackward0>)
3: loss=tensor(10.3818, device='cuda:0', grad_fn=<DivBackward0>)
```

注意两个 rank 的 loss 完全一致——这是 SP 正确性的最直接验证:所有 SP rank 跑的是同一个 batch 的不同切片,loss 在跨 rank 加权聚合后必然相等。

### 5.1 进阶:Ulysses-Offload 跑 2M 上下文

参考 `blogs/ulysses-offload/README.md`(`file:///workspace/blogs/ulysses-offload/README.md`):在 4 张 A100-40GB 上跑 LLaMA-8B + 2M 上下文,需要 FPDT 把序列进一步切成 `u` 个 chunk,每 chunk 走完整 Ulysses all-to-all,中间用 CPU offload 缓冲 KV。实现见 `sequence/fpdt_layer.py`(`file:///workspace/deepspeed/sequence/fpdt_layer.py`),通过 `SequenceChunk` 双缓冲把 GPU 显存压到 `1/u`(双缓冲 `2/u`)。8B 模型在 4 GPU 上达到 16x 序列长度提升、55% MFU。

---

## 六、本篇小结

1. **DeepSpeed SP 用两次 all-to-all 在"序列切分"和"头切分"间切换**:attention 内部用完整序列但只算 `H/P` 个头,attention 外的 FFN/LN 直接吃本地 `N/P` 切片,激活显存随 SP size 近线性下降,通信量 `4Nh/P` 与 P 反比——这是 Ulysses 相对 Megatron SP `4Nh` 的核心优势。
2. **AutoSP 把"找 attention → 替换"两步合成一次调用**:`detect_model_sp_info` 通过类名注册表(`_VIT_ATTN_CLASSNAMES` / `_LLM_ATTN_CLASSNAMES`)递归扫描模型,ViT 注意力自动 wrap 成 `UlyssesSPViTAttention`,LLM 注意力因接口不兼容只发 warning,多模态融合层走 `ModalityFusionSPAdapter` 的三个子类(LLaVA/InternVL/Qwen2VL)处理跨模态 splice。
3. **SP 与 ZeRO-3 通过 `parallel_state_sp` 在 mesh device 上协同**:`_SEQUENCE_PARALLEL_GROUP` 做 SP 通信,`_SEQUENCE_DATA_PARALLEL_GROUP` 把 SP 切片当成更大 DP 给 ZeRO-3 partition,二者合并让模型状态和激活显存都被切到 `world_size` 上,共同支撑百万级 token 长序列训练。

与相邻模块关系:
- 与 [09-Pipeline](./09-并行范式之Pipeline.md) 互补:PP 切深度,SP 切序列;两者可共存于 `DeviceMesh("pipe","data","sequence")`,但 PP 当前实现与 ZeRO-2/3 冲突,SP 不受此限制。
- 与 [10-MoE](./) 互补:MoE 切专家路由,SP 切序列;`TiledMLP`(`ulysses_sp.py` L943)的 docstring 显式提到 MoE expert 的 `[seqlen, hidden]` 形状兼容。
- 与 [06-通信层](./06-通信层与加速器抽象.md) 强耦合:`_SeqAllToAll` 与 `_DimZeroAllToAll` 都建立在 `deepspeed.comm.all_to_all_single` 之上,通信 overlap 走 `sp_stream` + `register_prehook` 实现 q/k/v all-to-all 与 matmul 的流水。

延伸阅读:
- 论文 [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509):Ulysses SP 原始设计、通信量分析、与 Megatron SP 对比。
- 论文 [Ulysses-Offload / FPDT](https://arxiv.org/abs/2408.16978):序列 chunk 流水 + CPU offload,4 卡 A100 跑 2M 上下文。
- 论文 [Arctic Long Sequence Training (ALST)](https://arxiv.org/abs/2506.13996):Ulysses + Tiled MLP + Tiled Loss + CPU offload 一揽子组合拳。
- 教程 [Ulysses-ALST for HF Transformers](https://www.deepspeed.ai/tutorials/ulysses-alst-sequence-parallelism/):HF Transformers 集成完整代码示例(`file:///workspace/docs/_tutorials/ulysses-alst-sequence-parallelism.md`)。
- 教程 [DeepSpeed-Ulysses for Megatron-DeepSpeed](https://www.deepspeed.ai/tutorials/ds-sequence/):Megatron-Deepspeed 集成(`file:///workspace/docs/_tutorials/ds-sequence.md`)。
- 博客 [DeepSpeed-Ulysses](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/deepspeed-ulysses):Ulysses 发布博客,7B/30B dense/sparse attention 评测结果(`file:///workspace/blogs/deepspeed-ulysses/README.md`)。
- 博客 [Ulysses-Offload](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/ulysses-offload):FPDT 发布博客,8B→2M、30B→3M、70B→4M 评测(`file:///workspace/blogs/ulysses-offload/README.md`)。
