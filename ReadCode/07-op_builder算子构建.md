# 07 - OpBuilder 算子构建系统剖析

> 本篇是 DeepSpeed 源码精读的第 7 篇,聚焦"算子构建子系统"。DeepSpeed 把所有 C++/CUDA 扩展(`cpu_adam`、`fused_adam`、`transformer`、`async_io` 等)抽象成 `OpBuilder` 体系:通过 `pkgutil.iter_modules` 反射注册 20+ Builder 类、用 `builder_closure` 同时支持安装期与运行期、再借 `torch.utils.cpp_extension.load()` 做 JIT 编译。本篇从 [op_builder/__init__.py](file:///workspace/op_builder/__init__.py) 的 `__deepspeed__ = True` 标记讲起,直至跨加速器(cuda/hpu/npu/xpu/sdaa/supa/mlu/cpu)适配与 CUDA 版本校验。

---

## 一、本篇概览

**一句话定位**:本篇把"如何把一段 C++/CUDA 源码安全、按需、跨硬件地变成 PyTorch 可用扩展"压成一条主线——以 `OpBuilder` 为抽象基类,反射组装 `ALL_OPS` 字典,运行期由 `get_accelerator().get_op_builder(name)` 选具体实现,最终落到 `torch.utils.cpp_extension.load()` 完成 JIT 编译或加载预编译 `.so`。

图 7-1:本篇在 DeepSpeed 全局架构中的位置

```mermaid
graph LR
    A["01 总览"] --> B["02 引擎"]
    B --> C["03 配置"]
    C --> D["04 ZeRO"]
    D --> E["05 优化器"]
    E --> F["06 加速器"]
    F --> G["07 op_builder"]
    G --> H["08 启动器"]
    D --> I["09 Pipeline"]
    D --> J["10 MoE"]
    style G fill:#fde68a,stroke:#b45309,stroke-width:2px
```

表 7-1:关键概念速览

| 概念 | 所在文件 | 作用 |
|---|---|---|
| `OpBuilder` (ABC) | [op_builder/builder.py](file:///workspace/op_builder/builder.py) | 抽象基类,定义 `sources/headers/builder/load/jit_load` 等接口 |
| `CUDAOpBuilder` | [op_builder/builder.py](file:///workspace/op_builder/builder.py) | 在 `OpBuilder` 之上扩展 CUDA/nvcc 相关能力(`nvcc_args`、`compute_capability_args`、`filter_ccs`) |
| `TorchCPUOpBuilder` | [op_builder/builder.py](file:///workspace/op_builder/builder.py) | 同时可走 CPU/CUDA 双路径的 Builder,被 `CPUAdamBuilder`/`AsyncIOBuilder` 等使用 |
| `__deepspeed__ = True` | [op_builder/__init__.py:14](file:///workspace/op_builder/__init__.py) | 标记当前 `op_builder` 包是 DeepSpeed 自带而非第三方;abstract accelerator 据此区分 |
| `builder_closure` | [op_builder/__init__.py:28](file:///workspace/op_builder/__init__.py) | 安装期返回惰性闭包、运行期直接返回 builder 类;让顶层 `op_builder.XxxBuilder` 既能"按需加载"又能"直接拿类" |
| `ALL_OPS` | [op_builder/all_ops.py:32](file:///workspace/op_builder/all_ops.py) | `{op.name: op}` 字典,`setup.py` 据此遍历所有算子决定是否预编译 |
| `accelerator.op_builder_dir()` | [accelerator/cuda_accelerator.py:327](file:///workspace/accelerator/cuda_accelerator.py) | 返回当前加速器的 op_builder 子包路径(cuda→`op_builder`、cpu→`op_builder.cpu`、xpu→`op_builder.xpu` 等) |
| `assert_no_cuda_mismatch` | [op_builder/builder.py:90](file:///workspace/op_builder/builder.py) | 校验系统 nvcc 版本与 torch 编译期 CUDA 版本是否一致,支持 `DS_SKIP_CUDA_CHECK=1` 跳过 |

---

## 二、架构与设计原理

### 2.1 op_builder 模块拓扑图

[op_builder/](file:///workspace/op_builder) 目录同时承担两件事:**安装期**被 `setup.py` import 用于枚举所有算子、**运行期**被 `deepspeed.ops.op_builder` re-export 给业务代码。这种"双面性"由 `__deepspeed__ = True` 标记和 `builder_closure` 协同实现。

图 7-2:op_builder 模块拓扑

```mermaid
graph TB
    subgraph Top["op_builder 顶层包(双路径 import)"]
        INIT["__init__.py | __deepspeed__=True"]
        BUILDER["builder.py | OpBuilder / CUDAOpBuilder / TorchCPUOpBuilder"]
        ALLOPS["all_ops.py | 反射组装 ALL_OPS"]
        OPS["各算子 Builder 文件 | cpu_adam.py / fused_adam.py / ..."]
    end

    subgraph ACC["accelerator 选子包"]
        CUDA["op_builder/(CUDA/ROCm)"]
        CPU["op_builder/cpu/"]
        HPU["op_builder/hpu/"]
        NPU["op_builder/npu/"]
        XPU["op_builder/xpu/"]
        MLU["op_builder/mlu/"]
        SDAA["op_builder/sdaa/"]
        SUPA["op_builder/supa/"]
    end

    INIT --> BUILDER
    INIT --> OPS
    OPS --> ALLOPS
    ALLOPS --> ACC
```

关键观察:每个加速器子目录(`cpu/`、`hpu/`、`npu/`、`xpu/`、`mlu/`、`sdaa/`、`supa/`)都有同名算子的不同实现(例如 `cpu_adam.py` 在 8 个加速器目录下都存在),由 `accelerator.op_builder_dir()` 在运行期决定走哪一个。

### 2.2 跨加速器适配关系图

跨加速器适配是 `op_builder` 体系的核心设计目标。`accelerator/` 层暴露 `op_builder_dir()`、`create_op_builder(class_name)`、`get_op_builder(class_name)` 三个方法,把"同名算子在不同硬件下用不同实现"这一复杂性收纳到加速器内部。

图 7-3:跨加速器适配关系

```mermaid
flowchart TB
    USER["用户代码 | op_builder.CPUAdamBuilder()"]
    ACC["get_accelerator()"]
    DECIDE{"调用何种方式"}
    INSTALL["安装期 | setup.py import op_builder"]
    RUNTIME["运行期 | import deepspeed.ops.op_builder"]

    ACC --> DECIDE
    DECIDE -- "安装期" --> INSTALL
    DECIDE -- "运行期" --> RUNTIME

    INSTALL --> CLOSURE["builder_closure 返回惰性闭包"]
    RUNTIME --> DIRECT["get_op_builder(name) 直接返回类"]

    CLOSURE --> ACCDIR["accelerator.op_builder_dir()"]
    DIRECT --> ACCDIR

    ACCDIR --> PICK{"按 _name 选子包"}

    PICK -- "cuda/rocm" --> CUDA_PKG["op_builder/ | 20+ CUDA Builder"]
    PICK -- "cpu" --> CPU_PKG["op_builder/cpu/ | CPUOpBuilder 派生"]
    PICK -- "hpu" --> HPU_PKG["op_builder/hpu/ | CPUOpBuilder 派生"]
    PICK -- "npu" --> NPU_PKG["op_builder/npu/ | NPUOpBuilder 派生"]
    PICK -- "xpu" --> XPU_PKG["op_builder/xpu/ | SYCLOpBuilder 派生"]
    PICK -- "mlu/sdaa/supa" --> OTHER_PKG["对应子包"]
```

[accelerator/abstract_accelerator.py:268-283](file:///workspace/accelerator/abstract_accelerator.py) 把 `op_builder_dir/create_op_builder/get_op_builder/build_extension` 列为抽象方法,因此每加一个新加速器必须实现这四件事。CUDA 的实现见 [accelerator/cuda_accelerator.py:341-379](file:///workspace/accelerator/cuda_accelerator.py)——它用 `_lazy_init_class_dict` 把所有 `*Builder` 类反射进 `class_dict` 缓存。

### 2.3 类继承关系图

图 7-4:OpBuilder 类继承关系

```mermaid
classDiagram
    class OpBuilder {
        <<abstract>>
        +name
        +jit_mode
        +build_for_cpu
        +enable_bf16
        +absolute_name()*
        +sources()*
        +include_paths()
        +nvcc_args()
        +cxx_args()
        +is_compatible()
        +builder()
        +load()
        +jit_load()
        +cpu_arch()
        +simd_width()
        +has_function()
    }
    class CUDAOpBuilder {
        +compute_capability_args()
        +filter_ccs()
        +version_dependent_macros()
        +cuda_capability_major()
        +libraries_args()
    }
    class TorchCPUOpBuilder {
        +get_cuda_lib64_path()
        +extra_ldflags()
        +cxx_args()
    }
    class CPUAdamBuilder
    class FusedAdamBuilder
    class TransformerBuilder
    class AsyncIOBuilder
    class QuantizerBuilder
    class SparseAttnBuilder
    class InferenceBuilder
    class RaggedOpsBuilder
    class DeepCompileBuilder
    class GDSBuilder
    class StochasticTransformerBuilder

    OpBuilder <|-- CUDAOpBuilder
    OpBuilder <|-- SparseAttnBuilder
    CUDAOpBuilder <|-- TorchCPUOpBuilder
    CUDAOpBuilder <|-- FusedAdamBuilder
    CUDAOpBuilder <|-- TransformerBuilder
    CUDAOpBuilder <|-- QuantizerBuilder
    CUDAOpBuilder <|-- InferenceBuilder
    CUDAOpBuilder <|-- RaggedOpsBuilder
    TorchCPUOpBuilder <|-- CPUAdamBuilder
    TorchCPUOpBuilder <|-- AsyncIOBuilder
    TorchCPUOpBuilder <|-- DeepCompileBuilder
    TransformerBuilder <|-- StochasticTransformerBuilder
    AsyncIOBuilder <|-- GDSBuilder
```

继承层次体现了三类需求:

- **`OpBuilder`**:无 CUDA 依赖的纯 C++ 算子(如 `SparseAttnBuilder` 只用 OpenMP),最简洁;
- **`CUDAOpBuilder`**:需要 nvcc、compute capability 等的算子,绝大多数 Builder 派生自此;
- **`TorchCPUOpBuilder`**:既能编译为 CUDA 扩展、也能在没有 CUDA 时编译为纯 CPU 扩展(`build_for_cpu = True`)。它根据 `assert_no_cuda_mismatch` 的结果决定走 `CUDAExtension` 还是 `CppExtension`,这是 ZeRO-Offload 能在 CPU-only 节点上正常工作的关键。

### 2.4 设计权衡

| 设计点 | 选择 | 原因 |
|---|---|---|
| 算子注册 | `pkgutil.iter_modules` 反射 | 新增算子只需新建一个 `*.py` 文件,无需修改中心注册表;符合"开闭原则" |
| 安装期/运行期差异 | `builder_closure` 闭包 | 安装期(torch 未装)返回惰性闭包,运行期返回真 builder 类;让 `from op_builder import CPUAdamBuilder` 在两种语境下都能成立 |
| 双 import 路径 | `try: from op_builder import __deepspeed__` | 顶层 `op_builder/` 在 `setup.py` 期间可见;`pip install deepspeed` 后则只能从 `deepspeed.ops.op_builder` 取。所有 builder 文件用 `try/except ImportError` 兼容两条路径 |
| 编译方式 | JIT 优先,AOT 可选 | JIT 用 `torch.utils.cpp_extension.load()` 走 ninja 增量编译,首次加载慢但后续从 `~/.cache/torch_extensions/` 直读;AOT 把 `.so` 直接装进 `deepspeed.ops.adam.cpu_adam_op` 等位置,无首次启动开销 |
| 跨加速器 | 子包 + `op_builder_dir()` | 每加一个加速器只需建同名子目录,不动顶层 cuda 实现;`accelerator` 决定路由 |
| 版本校验 | 主版本严格、次版本容忍 | `cuda_minor_mismatch_ok` 字典允许 11.0~11.8 互通;`DS_SKIP_CUDA_CHECK=1` 强行放行 |

---

## 三、关键流程逐步解读

### 3.1 算子构建与 JIT 编译时序图

图 7-5:从 `import deepspeed` 到算子加载的完整时序

```mermaid
sequenceDiagram
    participant U as 用户代码
    participant DS as deepspeed
    participant OB as op_builder
    participant ACC as accelerator
    participant TCE as torch.utils.cpp_extension
    participant NINJA as ninja

    U->>DS: import deepspeed
    DS->>OB: from .ops.op_builder import CPUAdamBuilder
    OB->>OB: pkgutil.iter_modules 反射
    OB->>OB: builder_closure("CPUAdamBuilder")
    OB->>ACC: get_accelerator().get_op_builder(name)
    ACC-->>OB: 返回 CPUAdamBuilder 类

    U->>DS: DeepSpeedCPUAdam(...)
    DS->>OB: builder = CPUAdamBuilder()
    OB->>OB: builder.load(verbose)
    OB->>OB: 查 installed_ops 字典

    alt 已预编译
        OB->>OB: validate_torch_version(torch_info)
        OB->>OB: importlib.import_module(absolute_name)
        OB-->>U: 返回预编译 op module
    else 未预编译走 JIT
        OB->>OB: is_compatible() 检查
        OB->>TCE: verify_ninja_availability()
        OB->>OB: 收集 sources/headers/nvcc_args
        OB->>TCE: load(name, sources, ...)
        TCE->>NINJA: 触发 ninja build
        NINJA-->>TCE: 产出 .so
        TCE->>TCE: importlib 加载 .so
        TCE-->>OB: 返回 op module
        OB->>OB: _loaded_ops[name] = op_module
        OB-->>U: 返回 op module
    end
```

时序图清晰展示了 [builder.py:526-543](file:///workspace/op_builder/builder.py) 中 `load()` 的双分支逻辑:先看 `installed_ops.get(self.name, False)`(由 `setup.py` 在 `git_version_info_installed.py` 中写入),命中则直接 import;否则走 `jit_load()`。

### 3.2 builder_closure 惰性加载机制

[op_builder/__init__.py:28-42](file:///workspace/op_builder/__init__.py) 是整个体系的"魔法核心":

```python
def builder_closure(member_name):
    if op_builder_dir == "op_builder":
        # during installation time cannot get builder due to torch not installed,
        # return closure instead
        def _builder():
            from deepspeed.accelerator import get_accelerator
            builder = get_accelerator().create_op_builder(member_name)
            return builder

        return _builder
    else:
        # during runtime, return op builder class directly
        from deepspeed.accelerator import get_accelerator
        builder = get_accelerator().get_op_builder(member_name)
        return builder
```

紧接着反射注册:

```python
# reflect builder names and add builder closure, such as 'TransformerBuilder()'
# creates op builder wrt current accelerator
for _, module_name, _ in pkgutil.iter_modules([os.path.dirname(this_module.__file__)]):
    if module_name != 'all_ops' and module_name != 'builder':
        module = importlib.import_module(f".{module_name}", package=op_builder_dir)
        for member_name in module.__dir__():
            if member_name.endswith('Builder') and member_name != "OpBuilder" and member_name != "CUDAOpBuilder":
                # 等价于: TransformerBuilder = builder_closure("TransformerBuilder")
                this_module.__dict__[member_name] = builder_closure(member_name)
```

三个关键点:

1. **`op_builder_dir` 在 `__init__.py` 顶部就被决定**:[第 17-21 行](file:///workspace/op_builder/__init__.py)用 `try: import deepspeed.ops.op_builder` 探测,成功说明 torch 已装(处于运行期),走 `deepspeed.ops.op_builder` 路径;失败说明安装期,留在 `op_builder` 顶层。
2. **`builder_closure` 是闭包不是函数**:`member_name` 被闭包捕获,因此 `this_module.__dict__["CPUAdamBuilder"]` 实际等价于"安装期返回 `_builder` 函数、运行期返回真 `CPUAdamBuilder` 类"。
3. **运行期 `__dict__[member_name]` 直接就是类**:[第 41-42 行](file:///workspace/op_builder/__init__.py)的 `get_op_builder(member_name)` 走 [cuda_accelerator.py:374-379](file:///workspace/accelerator/cuda_accelerator.py) 的 `class_dict` 查表后返回 `CPUAdamBuilder` 类本身——因此运行期可写 `op_builder.CPUAdamBuilder()`,看上去与普通类无异。

### 3.3 跨加速器适配流程

图 7-6:跨加速器 builder 选择流程

```mermaid
flowchart TB
    START["运行期 import op_builder"]
    START --> PROBE["try: import deepspeed.ops.op_builder"]
    PROBE -- "成功 = 运行期" --> RUN["op_builder_dir = deepspeed.ops.op_builder"]
    PROBE -- "失败 = 安装期" --> INST["op_builder_dir = op_builder"]

    RUN --> ACC1["get_accelerator()"]
    INST --> ACC2["get_accelerator()"]

    ACC1 --> DIR1["acc.op_builder_dir()"]
    ACC2 --> DIR2["acc.op_builder_dir()"]

    DIR1 --> PICK["按加速器 _name 选择子包"]
    DIR2 --> PICK

    PICK -- "cuda" --> CUDA_B["op_builder/ | CUDAOpBuilder 派生"]
    PICK -- "cpu" --> CPU_B["op_builder.cpu/ | CPUOpBuilder 派生"]
    PICK -- "hpu" --> HPU_B["op_builder.hpu/ | CPUOpBuilder 派生"]
    PICK -- "npu" --> NPU_B["op_builder.npu/ | NPUOpBuilder 派生"]
    PICK -- "xpu" --> XPU_B["op_builder.xpu/ | SYCLOpBuilder 派生"]
    PICK -- "mlu" --> MLU_B["op_builder.mlu/ | MLUOpBuilder 派生"]
    PICK -- "sdaa" --> SDAA_B["op_builder.sdaa/ | SDAAOpBuilder 派生"]
    PICK -- "supa" --> SUPA_B["op_builder.supa/ | SUPAOpBuilder 派生"]

    CUDA_B --> ALL_OPS["all_ops.py 反射 ALL_OPS"]
    CPU_B --> ALL_OPS
    HPU_B --> ALL_OPS
    NPU_B --> ALL_OPS
    XPU_B --> ALL_OPS
    MLU_B --> ALL_OPS
    SDAA_B --> ALL_OPS
    SUPA_B --> ALL_OPS
```

[all_ops.py](file:///workspace/op_builder/all_ops.py) 只有 33 行,但它是 `setup.py` 与运行期共用的"算子清单权威":

```python
op_builder_dir = get_accelerator().op_builder_dir()
op_builder_module = importlib.import_module(op_builder_dir)
__op_builders__ = []

for _, module_name, _ in pkgutil.iter_modules([os.path.dirname(op_builder_module.__file__)]):
    if module_name != 'all_ops' and module_name != 'builder':
        module = importlib.import_module("{}.{}".format(op_builder_dir, module_name))
        for member_name in module.__dir__():
            if member_name.endswith('Builder'):
                builder = get_accelerator().create_op_builder(member_name)
                __op_builders__.append(builder)

ALL_OPS = {op.name: op for op in __op_builders__ if op is not None}
accelerator_name = get_accelerator()._name
```

注意 `if op is not None` 这层过滤——当某个加速器没实现某个 Builder(例如 `cpu/supa` 没实现 `TransformerBuilder`),`create_op_builder` 会返回 `None`,自然被剔除出 `ALL_OPS`。这就是不同加速器算子清单可以不同的机制。

### 3.4 CUDA 版本校验流程

[builder.py:47-113](file:///workspace/op_builder/builder.py) 是 DeepSpeed 安装期最严格的校验环节。

图 7-7:CUDA 版本校验流程

```mermaid
flowchart TB
    START["调用 assert_no_cuda_mismatch(name)"]
    START --> NVCC["installed_cuda_version() | 读 nvcc -V"]
    NVCC --> GETSYS["得到 sys_cuda_version = major.minor"]
    GETSYS --> GETTORCH["torch.version.cuda | (torch 编译期 CUDA 版本)"]
    GETTORCH --> CMP{"sys == torch?"}

    CMP -- "相等" --> OK["返回 True 通过"]
    CMP -- "不等" --> MINOR{"都在 cuda_minor_mismatch_ok 列表?"}
    MINOR -- "是(如 11.0 与 11.8)" --> WARN["打印 warning,放行"]
    MINOR -- "否" --> SKIP{"DS_SKIP_CUDA_CHECK == 1?"}
    SKIP -- "是" --> FORCE["WARNING 后强行放行 | 后续可能行为异常"]
    SKIP -- "否" --> RAISE["raise CUDAMismatchException | 编译中止"]
```

关键代码片段:

```python
cuda_minor_mismatch_ok = {
    10: ["10.0", "10.1", "10.2"],
    11: ["11.0", "11.1", "11.2", "11.3", "11.4", "11.5", "11.6", "11.7", "11.8"],
    12: ["12.0", "12.1", "12.2", "12.3", "12.4", "12.5", "12.6", "12.8", "12.9"],
}

def assert_no_cuda_mismatch(name=""):
    cuda_major, cuda_minor = installed_cuda_version(name)
    sys_cuda_version = f'{cuda_major}.{cuda_minor}'
    torch_cuda_version = ".".join(torch.version.cuda.split('.')[:2])
    if sys_cuda_version != torch_cuda_version:
        if (cuda_major in cuda_minor_mismatch_ok and sys_cuda_version in cuda_minor_mismatch_ok[cuda_major]
                and torch_cuda_version in cuda_minor_mismatch_ok[cuda_major]):
            print(f"Installed CUDA version {sys_cuda_version} does not match ...")
            return True
        elif os.getenv("DS_SKIP_CUDA_CHECK", "0") == "1":
            print(f"{WARNING} DeepSpeed Op Builder: ...")
            return True
        raise CUDAMismatchException(...)
    return True
```

注意 `installed_cuda_version` 用 `subprocess.check_output([cuda_home + "/bin/nvcc", "-V"])` 直接拉 nvcc 输出,而非读 `torch.version.cuda`——这是因为用户可能在 torch 编译完后单独升级 CUDA Toolkit。`get_default_compute_capabilities()` 也根据此版本号动态决定默认 compute capability 列表(见 [builder.py:62-78](file:///workspace/op_builder/builder.py)):CUDA 11 自动加 8.0/8.6/9.0,CUDA 12 进一步加 10.0/12.0。

### 3.5 CPU-Adam builder 完整示例

[op_builder/cpu_adam.py](file:///workspace/op_builder/cpu_adam.py) 是最简单的"教学样本",完整代码仅 28 行:

```python
from .builder import TorchCPUOpBuilder


class CPUAdamBuilder(TorchCPUOpBuilder):
    BUILD_VAR = "DS_BUILD_CPU_ADAM"
    NAME = "cpu_adam"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'deepspeed.ops.adam.{self.NAME}_op'

    def sources(self):
        return ['csrc/adam/cpu_adam.cpp', 'csrc/adam/cpu_adam_impl.cpp']

    def libraries_args(self):
        args = super().libraries_args()
        return args

    def include_paths(self):
        return ['csrc/includes']
```

- **`BUILD_VAR = "DS_BUILD_CPU_ADAM"`**:`setup.py` 通过 `op_envvar(op_name)` 读取此属性,决定该算子是否在 `pip install` 时预编译;
- **`NAME = "cpu_adam"`**:既是 `ALL_OPS` 字典的 key,也是 `~/.cache/torch_extensions/cpu_adam/` 目录名;
- **`absolute_name()`**:决定预编译产物在 `deepspeed` 包内的位置——`deepspeed.ops.adam.cpu_adam_op`;
- **`sources()`**:[csrc/adam/cpu_adam.cpp](file:///workspace/csrc/adam/cpu_adam.cpp) 是 `PYBIND11_MODULE` 注册入口,把 `ds_adam_step`、`create_adam`、`destroy_adam` 等函数暴露给 Python;[csrc/adam/cpu_adam_impl.cpp](file:///workspace/csrc/adam/cpu_adam_impl.cpp) 是真正的 AVX/AVX-512/OpenMP 实现。

`CPUAdamBuilder` 没有重写 `cxx_args()` 和 `nvcc_args()`,因此继承自 [TorchCPUOpBuilder.cxx_args()](file:///workspace/op_builder/builder.py) 的默认实现——会自动加 `-march=native`、`-fopenmp`、`-D__AVX512__`/`-D__AVX256__`/`-D__SCALAR__`、`-D__ENABLE_CUDA__`/`-D__DISABLE_CUDA__` 等 flag。`simd_width()` 会调用 `py-cpuinfo` 探测 CPU 是否支持 AVX-512/AVX2,再决定走哪条 SIMD 路径。

### 3.6 算子清单与 BUILD_VAR 对照

表 7-2:DeepSpeed 全部算子(基于 [op_builder/](file:///workspace/op_builder) 顶层目录)

| Builder 类 | NAME | BUILD_VAR | 基类 | sources 关键文件 | absolute_name |
|---|---|---|---|---|---|
| `CPUAdamBuilder` | `cpu_adam` | `DS_BUILD_CPU_ADAM` | `TorchCPUOpBuilder` | `csrc/adam/cpu_adam.cpp` + `cpu_adam_impl.cpp` | `deepspeed.ops.adam.cpu_adam_op` |
| `CPUAdagradBuilder` | `cpu_adagrad` | `DS_BUILD_CPU_ADAGRAD` | `TorchCPUOpBuilder` | `csrc/adagrad/cpu_adagrad.cpp` | `deepspeed.ops.adagrad.cpu_adagrad_op` |
| `CPULionBuilder` | `cpu_lion` | `DS_BUILD_CPU_LION` | `TorchCPUOpBuilder` | `csrc/lion/cpu_lion.cpp` + `cpu_lion_impl.cpp` | `deepspeed.ops.lion.cpu_lion_op` |
| `FusedAdamBuilder` | `fused_adam` | `DS_BUILD_FUSED_ADAM` | `CUDAOpBuilder` | `csrc/adam/fused_adam_frontend.cpp` + `multi_tensor_adam.cu` | `deepspeed.ops.adam.fused_adam_op` |
| `FusedLambBuilder` | `fused_lamb` | `DS_BUILD_FUSED_LAMB` | `CUDAOpBuilder` | `csrc/lamb/fused_lamb_cuda.cpp` + `fused_lamb_cuda_kernel.cu` | `deepspeed.ops.lamb.fused_lamb_op` |
| `FusedLionBuilder` | `fused_lion` | `DS_BUILD_FUSED_LION` | `CUDAOpBuilder` | `csrc/lion/fused_lion_frontend.cpp` + `multi_tensor_lion.cu` | `deepspeed.ops.lion.fused_lion_op` |
| `TransformerBuilder` | `transformer` | `DS_BUILD_TRANSFORMER` | `CUDAOpBuilder` | `csrc/transformer/ds_transformer_cuda.cpp` + 7 个 kernel `.cu` | `deepspeed.ops.transformer.transformer_op` |
| `StochasticTransformerBuilder` | `stochastic_transformer` | `DS_BUILD_STOCHASTIC_TRANSFORMER` | `TransformerBuilder` | 同上 + `-D__STOCHASTIC_MODE__` | `deepspeed.ops.transformer.stochastic_transformer_op` |
| `InferenceBuilder` | `transformer_inference` | `DS_BUILD_TRANSFORMER_INFERENCE` | `CUDAOpBuilder` | `csrc/transformer/inference/csrc/*.cu` 共 10 个 | `deepspeed.ops.transformer.inference.transformer_inference_op` |
| `InferenceCoreBuilder` | `inference_core_ops` | `DS_BUILD_INFERENCE_CORE_OPS` | `CUDAOpBuilder` | `inference/v2/kernels/core_ops/**` | `deepspeed.inference.v2.kernelsinference_core_ops` |
| `InferenceCutlassBuilder` | `cutlass_ops` | `DS_BUILD_CUTLASS_OPS` | `CUDAOpBuilder` | `inference/v2/kernels/cutlass_ops/**` (依赖 `dskernels`) | `deepspeed.inference.v2.kernels.cutlass_ops.cutlass_ops` |
| `RaggedOpsBuilder` | `ragged_device_ops` | `DS_BUILD_RAGGED_DEVICE_OPS` | `CUDAOpBuilder` | `inference/v2/kernels/ragged_ops/**` 16 个文件 | `deepspeed.inference.v2.kernels.ragged_ops.ragged_device_ops` |
| `RaggedUtilsBuilder` | `ragged_ops` | `DS_BUILD_RAGGED_OPS` | `CUDAOpBuilder` | `inference/v2/ragged/csrc/*.cpp` | `deepspeed.inference.v2.ragged_ops` |
| `SpatialInferenceBuilder` | `spatial_inference` | `DS_BUILD_SPATIAL_INFERENCE` | `CUDAOpBuilder` | `csrc/spatial/csrc/*.cu` | `deepspeed.ops.spatial.spatial_inference_op` |
| `QuantizerBuilder` | `quantizer` | `DS_BUILD_QUANTIZER` | `CUDAOpBuilder` | `csrc/quantization/*.cpp/*.cu` 共 7 个 | `deepspeed.ops.quantizer.quantizer_op` |
| `FPQuantizerBuilder` | `fp_quantizer` | `DS_BUILD_FP_QUANTIZER` | `CUDAOpBuilder` | `csrc/fp_quantizer/*.cu` (依赖 triton) | `deepspeed.ops.fp_quantizer.fp_quantizer_op` |
| `RandomLTDBuilder` | `random_ltd` | `DS_BUILD_RANDOM_LTD` | `CUDAOpBuilder` | `csrc/random_ltd/*.cpp/*.cu` | `deepspeed.ops.random_ltd_op` |
| `SparseAttnBuilder` | `sparse_attn` | `DS_BUILD_SPARSE_ATTN` | `OpBuilder` | `csrc/sparse_attention/utils.cpp` (依赖 triton 1.0.0) | `deepspeed.ops.sparse_attention.sparse_attn_op` |
| `EvoformerAttnBuilder` | `evoformer_attn` | `DS_BUILD_EVOFORMER_ATTN` | `CUDAOpBuilder` | `csrc/deepspeed4science/evoformer_attn/*` (依赖 CUTLASS) | `deepspeed.ops.evoformer_attn_op` |
| `AsyncIOBuilder` | `async_io` | `DS_BUILD_AIO` | `TorchCPUOpBuilder` | `csrc/aio/py_lib/*.cpp` 共 12 个 (依赖 libaio) | `deepspeed.ops.aio.async_io_op` |
| `GDSBuilder` | `gds` | `DS_BUILD_GDS` | `AsyncIOBuilder` | `csrc/gds/py_lib/*.cpp` (依赖 cufile) | `deepspeed.ops.gds.gds_op` |
| `DeepCompileBuilder` | `dc` | `DS_BUILD_DEEP_COMPILE` | `TorchCPUOpBuilder` | `csrc/compile/*.cpp` 6 个 | `deepspeed.ops.dc_op` |
| `UtilsBuilder` | `utils` | `DS_BUILD_UTILS` | `OpBuilder` | `csrc/utils/*.cpp` | `deepspeed.ops.utils_op` |

注:`cpu/` 子目录另有 `CCLCommBuilder`、`ShareMemCommBuilder`(来自 [op_builder/cpu/comm.py](file:///workspace/op_builder/cpu/comm.py))仅在 CPU 加速器下可见。

### 3.7 JIT 编译路径细节

[builder.py:545-612](file:///workspace/op_builder/builder.py) 的 `jit_load` 是 JIT 编译的执行者,关键片段:

```python
def jit_load(self, verbose=True):
    if not self.is_compatible(verbose):
        raise RuntimeError(...)
    from torch.utils.cpp_extension import verify_ninja_availability
    try:
        verify_ninja_availability()
    except RuntimeError as e:
        raise RuntimeError(...) from e

    if isinstance(self, CUDAOpBuilder) and not self.is_rocm_pytorch():
        self.build_for_cpu = not torch.cuda.is_available()

    saved_jit_mode = self.jit_mode
    self.jit_mode = True
    ...
    from torch.utils.cpp_extension import load

    sources = [os.path.abspath(self.deepspeed_src_path(path)) for path in self.sources()]
    extra_include_paths = [os.path.abspath(self.deepspeed_src_path(path)) for path in self.include_paths()]

    nvcc_args = self.strip_empty_entries(self.nvcc_args())
    cxx_args = self.strip_empty_entries(self.cxx_args())
    cxx_args.append("-UC10_USE_GLOG")
    nvcc_args.append("-UC10_USE_GLOG")
    if isinstance(self, CUDAOpBuilder):
        if not self.build_for_cpu and self.enable_bf16:
            cxx_args.append("-DBF16_AVAILABLE")
            nvcc_args.append("-DBF16_AVAILABLE")
            nvcc_args.append("-U__CUDA_NO_BFLOAT16_OPERATORS__")
            nvcc_args.append("-U__CUDA_NO_BFLOAT162_OPERATORS__")
            nvcc_args.append("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")

    op_module = load(name=self.name,
                     sources=...,
                     extra_include_paths=...,
                     extra_cflags=cxx_args,
                     extra_cuda_cflags=nvcc_args,
                     extra_ldflags=self.strip_empty_entries(self.extra_ldflags()),
                     with_cuda=True if (isinstance(self, CUDAOpBuilder) and not self.build_for_cpu) else None,
                     verbose=verbose)
    __class__._loaded_ops[self.name] = op_module
    return op_module
```

设计要点:

- **`_loaded_ops` 类变量缓存**:同一进程内重复 `load` 直接命中缓存,避免重复编译;
- **`build_for_cpu` 自动降级**:`CUDAOpBuilder` 子类若发现 `torch.cuda.is_available()` 为 False(纯 CPU 机器但装了 torch-cuda),自动改用 `CppExtension` 编译并去掉 `with_cuda=True`;
- **BF16 宏的传播**:`compute_capability_args()` 在解析出 compute capability >= 8 时会设 `self.enable_bf16 = True`,这里再据此追加 `-DBF16_AVAILABLE` 与三个 `__CUDA_NO_BFLOAT16_*__` 取消宏,确保 bfloat16 算子能被 nvcc 编译;
- **`-UC10_USE_GLOG`**:避免与 PyTorch 内部 c10 日志宏冲突,所有算子都加;
- **`TORCH_CUDA_ARCH_LIST` 临时保存恢复**:[第 561-564 行](file:///workspace/op_builder/builder.py)把进入 `jit_load` 之前的环境变量保存下来,在 `finally` 中恢复——避免污染外部环境。

### 3.8 compute capability 解析(JIT 模式)

[CUDAOpBuilder.compute_capability_args()](file:///workspace/op_builder/builder.py) 是 `jit_load` 之外最复杂的方法,核心逻辑:

1. **JIT 模式优先级**:`_jit_arch_list`(进入 `jit_load` 时保存的 `TORCH_CUDA_ARCH_LIST`)→ 环境变量 `TORCH_CUDA_ARCH_LIST` → 运行期 GPU 探测(`torch.cuda.get_device_capability(i)`);
2. **`+PTX` 自动补全**:JIT 模式下若最高 compute capability 没有 `+PTX` 后缀,自动追加——保证未来 GPU 通过 JIT 仍可前向兼容;
3. **`filter_ccs()` 子类覆写**:不同算子可限定支持的 SM 范围。例如 [InferenceCutlassBuilder.filter_ccs()](file:///workspace/op_builder/inference_cutlass_builder.py) 只保留 `>= 8.0`(Ampere+),[EvoformerAttnBuilder.filter_ccs()](file:///workspace/op_builder/evoformer_attn.py) 只保留 `>= 7.0`(需要 Tensor Core),[InferenceBuilder.filter_ccs()](file:///workspace/op_builder/transformer_inference.py) 只保留 `>= 6.0`(Pascal+);
4. **去重 + 排序**:`canonical` 字典按 `(major, minor)` 去重,把 `8.0` 与 `8.0+PTX` 合并成一条记录;
5. **写回 `TORCH_CUDA_ARCH_LIST`**:[第 737 行](file:///workspace/op_builder/builder.py) 把规范化的 arch list 写回环境变量,让 PyTorch 的 `cpp_extension.load` 自己生成 `-gencode` flag——这就是 JIT 模式 `return []` 的原因(让 PyTorch 自己处理)。

非 JIT 模式(AOT,即 `setup.py` 安装期)则直接返回 `['-gencode=arch=compute_80,code=sm_80', '-gencode=arch=compute_80,code=compute_80', ...]` 的 flag 列表,挂到 `extra_compile_args['nvcc']` 上。

### 3.9 is_compatible 兼容性检查

每个 Builder 都可覆写 `is_compatible(verbose)`,在编译前判断硬件/依赖是否满足。常见模式:

- **`AsyncIOBuilder`**([async_io.py:96-113](file:///workspace/op_builder/async_io.py)):用 `has_function('io_submit', ('aio', ))` 编一个最小测试程序链接 `libaio`,验证 libaio 是否可用;失败时还会调 `check_for_libaio_pkg()` 给出 `apt install libaio-dev` 的安装建议;
- **`GDSBuilder`**([gds.py:58-64](file:///workspace/op_builder/gds.py)):同样用 `has_function('cuFileDriverOpen', ('cufile', ))` 探测 cufile 库;
- **`SparseAttnBuilder`**([sparse_attn.py:67-87](file:///workspace/op_builder/sparse_attn.py)):强制要求 `triton==1.0.0`、torch 1.5~1.x、CUDA 10.1+;
- **`FPQuantizerBuilder`**([fp_quantizer.py:50-78](file:///workspace/op_builder/fp_quantizer.py)):要求 `triton 2.3.x` 或 `3.0.x`、SM 8.0+(Ampere+);
- **`InferenceBuilder`/`InferenceCutlassBuilder`** 系列:统一探测 `cuda_capability_major()`,只在 Pascal+/Ampere+ 上允许编译——注意 [builder.py:617-633](file:///workspace/op_builder/builder.py) 的 `cuda_capability_major()` 特意避免在 fork 子进程或未初始化 CUDA context 时调用 `torch.cuda.get_device_properties`,防止污染 fork(issue #7918)。

`has_function` 是 [builder.py:316-396](file:///workspace/op_builder/builder.py) 一个相当巧妙的设计:它在临时目录里写一段 `void io_submit(void); int main(){ io_submit(); return 0; }` 的 C 程序,用 `distutils.ccompiler` 编译并链接指定库,根据是否抛 `CompileError`/`LinkError` 判断库是否存在——比单纯查 `ldconfig -p` 更可靠。

---

## 四、使用指南

### 4.1 安装期环境变量

表 7-3:安装期(JIT 预编译)环境变量

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `DS_BUILD_OPS=1` | 预编译所有兼容算子 | Linux 下 `0`(走 JIT),Windows 下 `1` |
| `DS_BUILD_CPU_ADAM=1` | 仅预编译 CPUAdam | `0` |
| `DS_BUILD_FUSED_ADAM=1` | 仅预编译 FusedAdam | `0` |
| `DS_BUILD_FUSED_LAMB=1` | 仅预编译 FusedLamb | `0` |
| `DS_BUILD_FUSED_LION=1` | 仅预编译 FusedLion | `0` |
| `DS_BUILD_CPU_ADAGRAD=1` | 仅预编译 CPUAdagrad | `0` |
| `DS_BUILD_CPU_LION=1` | 仅预编译 CPULion | `0` |
| `DS_BUILD_TRANSFORMER=1` | 仅预编译 Transformer | `0` |
| `DS_BUILD_TRANSFORMER_INFERENCE=1` | 仅预编译 transformer 推理 op | `0` |
| `DS_BUILD_STOCHASTIC_TRANSFORMER=1` | 预编译 stochastic transformer | `0` |
| `DS_BUILD_AIO=1` | 预编译异步 I/O(NVMe) | `0` |
| `DS_BUILD_GDS=1` | 预编译 GPUDirect Storage | `0` |
| `DS_BUILD_QUANTIZER=1` | 预编译 quantizer | `0` |
| `DS_BUILD_FP_QUANTIZER=1` | 预编译 FP quantizer | `0` |
| `DS_BUILD_RANDOM_LTD=1` | 预编译 random LTD | `0` |
| `DS_BUILD_SPARSE_ATTN=1` | 预编译 sparse attention | `0` |
| `DS_BUILD_EVOFORMER_ATTN=1` | 预编译 evoformer attention | `0` |
| `DS_BUILD_SPATIAL_INFERENCE=1` | 预编译 spatial inference | `0` |
| `DS_BUILD_INFERENCE_CORE_OPS=1` | 预编译 v2 推理核心算子 | `0` |
| `DS_BUILD_CUTLASS_OPS=1` | 预编译 CUTLASS 推理算子 | `0` |
| `DS_BUILD_RAGGED_DEVICE_OPS=1` | 预编译 ragged device ops | `0` |
| `DS_BUILD_RAGGED_OPS=1` | 预编译 ragged utils | `0` |
| `DS_BUILD_CCL_COMM=1` | 预编译 oneCCL 通信(CPU) | `0` |
| `DS_BUILD_SHM_COMM=1` | 预编译共享内存通信(CPU) | `0` |
| `DS_BUILD_DEEP_COMPILE=1` | 预编译 DeepCompile | `0` |
| `DS_BUILD_UTILS=1` | 预编译 utils | `0` |

### 4.2 运行期控制变量

表 7-4:运行期(JIT 加载)控制变量

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | 指定 JIT 编译目标 compute capability 列表,如 `"6.1;7.5;8.6;9.0"` 或 `"8.0 8.6 9.0 10.0+PTX"` | 空(JIT 时探测当前 GPU) |
| `TORCH_EXTENSIONS_DIR` | JIT 编译产物缓存目录 | `~/.cache/torch_extensions/` |
| `DS_SKIP_CUDA_CHECK=1` | 跳过 nvcc 与 torch.version.cuda 版本一致性检查 | `0`(强制校验) |
| `DS_NVCC_THREADS` | nvcc `--threads=N` 的并发编译线程数 | `min(cpu_count, 8)` |
| `DS_DEBUG_CUDA_BUILD=1` | nvcc 加 `--ptxas-options=-v` 打印寄存器/共享内存占用 | `0` |
| `DS_IGNORE_CUDA_DETECTION=1` | 跳过 inference 算子的 `cuda_capability_major` 探测 | 未设(探测) |
| `DS_ENABLE_NINJA` | 安装期显式启用 ninja | 未设(默认启用) |
| `DS_BUILD_STRING` | 覆盖版本字符串(用于发行) | 空 |
| `PYTORCH_ROCM_ARCH` | ROCm JIT 目标 GPU 架构(如 `gfx906`) | 空(自动 `rocminfo`) |
| `CUTLASS_PATH` | EvoformerAttn 的 CUTLASS 头文件目录 | 空(自动搜索) |
| `CCL_ROOT` | oneCCL 安装根(CCLCommBuilder 用) | 空 |

### 4.3 安装期预编译命令

```bash
# 1. 全量预编译(Linux)
DS_BUILD_OPS=1 pip install .

# 2. 全量预编译 + 并行(快 2-3 倍)
DS_BUILD_OPS=1 pip install . --global-option="build_ext" --global-option="-j8"

# 3. 仅预编译 CPUAdam + FusedAdam
DS_BUILD_CPU_ADAM=1 DS_BUILD_FUSED_ADAM=1 pip install .

# 4. 指定 compute capability
TORCH_CUDA_ARCH_LIST="6.1;7.5;8.6;9.0" DS_BUILD_OPS=1 pip install .

# 5. 本地 inplace 编译(开发用)
python setup.py build_ext --inplace

# 6. 制作 wheel 在多机上分发
DS_BUILD_OPS=1 python -m build --wheel --no-isolation \
  --config-setting="--build-option=build_ext" \
  --config-setting="--build-option=-j8"

# 7. 跳过 CUDA 版本检查(危险)
DS_SKIP_CUDA_CHECK=1 pip install .
```

### 4.4 跨加速器切换

切换加速器只需在 import deepspeed 之前设环境变量,`op_builder_dir()` 会自动指向对应子包:

```bash
# CUDA(默认)
deepspeed train.py

# CPU only
DS_ACCELERATOR=cpu deepspeed train.py

# Intel HPU(Gaudi)
DS_ACCELERATOR=hpu deepspeed train.py

# 华为 NPU(Ascend)
DS_ACCELERATOR=npu deepspeed train.py

# Intel XPU(SYCL)
DS_ACCELERATOR=xpu deepspeed train.py
```

不同加速器下 `ALL_OPS` 字典内容不同——例如 CPU 加速器下没有 `TransformerBuilder`(走 [cpu/no_impl.py](file:///workspace/op_builder/cpu/no_impl.py) 的 `NotImplementedBuilder`),NPU 加速器下有 [npu/inference.py](file:///workspace/op_builder/npu/inference.py) 的 NPU 专属推理算子。

### 4.5 常见错误排查

| 现象 | 原因 | 解决 |
|---|---|---|
| `DeepSpeed Op Builder: Installed CUDA version 11.8 does not match the version torch was compiled with 11.1` | 系统 nvcc 与 torch 编译期 CUDA 不匹配 | 升级/降级 CUDA,或 `DS_SKIP_CUDA_CHECK=1` 强行跳过(可能行为异常) |
| `CUDA_HOME does not exist` | 没装 CUDA Toolkit 或 `CUDA_HOME` 未设 | `apt install nvidia-cuda-toolkit` 或 `export CUDA_HOME=/usr/local/cuda` |
| `Unable to JIT load the X op due to ninja not being installed` | 缺 `ninja` | `pip install ninja` |
| `CUDA error: no kernel image is available for execution on the device` | 编译时未覆盖当前 GPU 的 compute capability | `TORCH_CUDA_ARCH_LIST="你的CC" pip install .` 重新装 |
| `requires the 'libaio' command` 或 `requires the dev libaio .so` | AsyncIO 缺 libaio | `apt install libaio-dev`(Ubuntu) / `yum install libaio-devel`(CentOS) |
| `please install triton==2.3.0, 2.3.1 or 3.0.0` | FPQuantizer 缺 triton | `pip install triton==2.3.1` |
| `please use CUTLASS version >= 3.1.0` | Evoformer CUTLASS 版本太老 | `pip install nvidia-cutlass` 或 `git clone https://github.com/NVIDIA/cutlass` 并 `export CUTLASS_PATH=...` |
| `Didn't find CCL_ROOT` | CCLCommBuilder 缺 oneCCL | 安装 [oneCCL](https://github.com/oneapi-src/oneCCL) 并 `source setvars.sh` |
| `PyTorch version mismatch! DeepSpeed ops were compiled and installed with a different version` | 安装期 torch 与运行期 torch 版本不一致 | 重新 `pip install .` 或切换 torch 版本 |
| `Unable to locate CUTLASS. Install nvidia-cutlass, clone CUTLASS next to DeepSpeed` | Evoformer 找不到 CUTLASS 头文件 | `pip install nvidia-cutlass`,或在 DeepSpeed 同级目录 `git clone cutlass`,或 `export CUTLASS_PATH=/path/to/cutlass` |

---

## 五、案例:CPU-Adam + Fused-Adam 同时预编译

### 5.1 场景

某 ZeRO-Offload 训练任务需要在 GPU 上跑 fused Adam,同时把 optimizer state 卸载到 CPU 跑 CPUAdam。希望避免训练首次启动时被 JIT 编译阻塞数分钟。要求:`DS_BUILD_CPU_ADAM=1 DS_BUILD_FUSED_ADAM=1` 同时预编译两个算子。

### 5.2 编译流程

图 7-8:CPU-Adam + Fused-Adam 联合预编译流程

```mermaid
flowchart TB
    START["DS_BUILD_CPU_ADAM=1 DS_BUILD_FUSED_ADAM=1 pip install ."]
    START --> IMPORT["setup.py: from op_builder.all_ops import ALL_OPS"]
    IMPORT --> REFLECT["all_ops.py 反射出 ALL_OPS 字典 | cpu_adam: CPUAdamBuilder, fused_adam: FusedAdamBuilder, ..."]
    REFLECT --> LOOP["for op_name, builder in ALL_OPS.items()"]

    LOOP --> CHECK1{"op_enabled(op_name)?"}
    CHECK1 -- "DS_BUILD_CPU_ADAM=1" --> COMP_CPU["CPUAdamBuilder.builder()"]
    CHECK1 -- "DS_BUILD_FUSED_ADAM=1" --> COMP_FUSED["FusedAdamBuilder.builder()"]
    CHECK1 -- "其它 op BUILD_VAR 未设" --> SKIP["跳过"]

    COMP_CPU --> B1["CppExtension(name=deepspeed.ops.adam.cpu_adam_op, | sources=[csrc/adam/cpu_adam.cpp, cpu_adam_impl.cpp], | extra_compile_args cxx=[-O3, -march=native, -fopenmp, -D__AVX512__, -D__DISABLE_CUDA__])"]
    COMP_FUSED --> B2["CUDAExtension(name=deepspeed.ops.adam.fused_adam_op, | sources=[fused_adam_frontend.cpp, multi_tensor_adam.cu], | extra_compile_args nvcc=[-O3, --use_fast_math, -gencode=arch=compute_80,code=sm_80, ...])"]

    B1 --> EXT["ext_modules.append(...)"]
    B2 --> EXT
    EXT --> SETUP["setup(ext_modules=ext_modules, | cmdclass=BuildExtension)"]
    SETUP --> INSTALL["装到 site-packages/deepspeed/ops/adam/"]
    INSTALL --> WRITE["写 git_version_info_installed.py: | installed_ops: cpu_adam=True, fused_adam=True, ..."]
```

### 5.3 关键源码回顾

[setup.py:183-202](file:///workspace/setup.py) 的安装循环:

```python
install_ops = dict.fromkeys(ALL_OPS.keys(), False)
for op_name, builder in ALL_OPS.items():
    op_compatible = builder.is_compatible()

    # If op is requested but not available, throw an error.
    if op_enabled(op_name) and not op_compatible:
        env_var = op_envvar(op_name)
        if not is_env_set(env_var):
            builder.warning(f"Skip pre-compile of incompatible {op_name}; One can disable {op_name} with {env_var}=0")
        continue

    # If op is compatible but install is not enabled (JIT mode).
    if is_rocm_pytorch and op_compatible and not op_enabled(op_name):
        builder.hipify_extension()

    # If op install enabled, add builder to extensions.
    if op_enabled(op_name) and op_compatible:
        assert torch_available, f"Unable to pre-compile {op_name}, please first install torch"
        install_ops[op_name] = op_enabled(op_name)
        ext_modules.append(builder.builder())

print(f'Install Ops={install_ops}')
```

最后 [setup.py:286-292](file:////workspace/setup.py) 把 `install_ops` 字典写入 `git_version_info_installed.py`:

```python
with open('deepspeed/git_version_info_installed.py', 'w') as fd:
    fd.write(f"version='{version_str}'\n")
    fd.write(f"git_hash='{git_hash}'\n")
    fd.write(f"git_branch='{git_branch}'\n")
    fd.write(f"installed_ops={install_ops}\n")
    fd.write(f"accelerator_name='{accelerator_name}'\n")
    fd.write(f"torch_info={torch_info}\n")
```

运行期 [builder.py:530-543](file:///workspace/op_builder/builder.py) 的 `load()` 读这个文件:

```python
from deepspeed.git_version_info import installed_ops, torch_info, accelerator_name
from deepspeed.accelerator import get_accelerator
if installed_ops.get(self.name, False) and accelerator_name == get_accelerator()._name:
    # Ensure the op we're about to load was compiled with the same
    # torch/cuda versions we are currently using at runtime.
    self.validate_torch_version(torch_info)
    if torch.cuda.is_available() and isinstance(self, CUDAOpBuilder):
        self.validate_torch_op_version(torch_info)

    op_module = importlib.import_module(self.absolute_name())
    __class__._loaded_ops[self.name] = op_module
    return op_module
else:
    return self.jit_load(verbose)
```

注意三个守护条件:

1. `installed_ops.get(self.name, False)`:必须在 `setup.py` 时被加入 `install_ops`;
2. `accelerator_name == get_accelerator()._name`:运行期加速器必须与安装期一致(防止 CUDA 编译的算子在 CPU 加速器下被错误加载);
3. `validate_torch_version(torch_info)`:torch 主次版本必须一致;CUDA 算子还要 `validate_torch_op_version(torch_info)` 校验 CUDA 版本。

任一不满足则降级到 `jit_load(verbose)` 重新编译——这就是 DeepSpeed "装一次,跨多机用"的安全网。

### 5.4 验证

```bash
ds_report
# 期望输出:
# DeepSpeed C++/CUDA op op_report
# status: installed / compiled / unavailable
# [1] cpu_adam .................... [INSTALLED]
# [2] fused_adam .................. [INSTALLED]
# ...
```

`ds_report` 实际就是 import `op_builder.all_ops.ALL_OPS` 然后对每个 op 调 `is_compatible()` 与 `installed_ops.get(name)` 比对。

---

## 六、本篇小结

### 6.1 三句话回顾

1. **`OpBuilder` 是抽象基类**:[op_builder/builder.py](file:///workspace/op_builder/builder.py) 用三层继承(`OpBuilder → CUDAOpBuilder → TorchCPUOpBuilder`)把"无 CUDA 依赖""纯 CUDA""可 CPU/CUDA 双路径"三种算子形态抽象成统一接口,具体算子只需声明 `sources/headers/include_paths`。
2. **反射注册 + 双路径 import 是核心机制**:[op_builder/__init__.py](file:///workspace/op_builder/__init__.py) 用 `pkgutil.iter_modules` 反射所有 `*Builder` 类、用 `builder_closure` 让顶层 `op_builder.XxxBuilder` 在安装期(返回惰性闭包)与运行期(直接返回类)都能工作,`__deepspeed__ = True` 标记让加速器层能区分自带 op_builder 与第三方实现。
3. **跨加速器适配 + JIT 编译 + 版本校验三件套**:`accelerator.op_builder_dir()` 决定走哪个子包(同 op 名在不同加速器下可有不同实现)、`torch.utils.cpp_extension.load()` 走 ninja JIT 编译并缓存到 `~/.cache/torch_extensions/`、`assert_no_cuda_mismatch` 严格校验 nvcc 与 torch CUDA 版本一致性(支持 `DS_SKIP_CUDA_CHECK=1` 强行跳过)。

### 6.2 与相邻模块关系

图 7-9:op_builder 与相邻模块关系

```mermaid
graph LR
    ACC["06 加速器 | accelerator/"]
    OPB["07 op_builder | 本篇"]
    OPT["05 优化器 | DeepSpeedCPUAdam/FusedAdam"]
    ZERO["04 ZeRO | DeepSpeedZeroOptimizer"]
    INFER["推理 | inference/"]
    COMM["通信 | comm/"]

    ACC -- "op_builder_dir() | create_op_builder()" --> OPB
    OPB -- "load() 返回 op module" --> OPT
    OPB -- "load() 返回 inference kernel" --> INFER
    OPT --> ZERO
    ZERO --> COMM
    OPB -- "compile-time BuildExtension" --> ACC
```

- **上游依赖 06 加速器**:`OpBuilder` 的运行期入口完全由 [accelerator/abstract_accelerator.py:268-283](file:///workspace/accelerator/abstract_accelerator.py) 的四个抽象方法(`op_builder_dir`/`create_op_builder`/`get_op_builder`/`build_extension`)定义,加速器是"路由器",op_builder 是"被路由的实现集合"。
- **下游服务 05 优化器**:[DeepSpeedCPUAdam](file:///workspace/deepspeed/ops/adam/cpu_adam.py) 等优化器在 `__init__` 中调 `op_builder.CPUAdamBuilder().load()` 拿到 C++ module,再调其 `create_adam`/`adam_update` 等函数。本篇的 `absolute_name()` 返回值(`deepspeed.ops.adam.cpu_adam_op`)就是 05 篇优化器导入算子的目标模块名。
- **下游服务 04 ZeRO**:`DeepSpeedZeroOptimizer` 在初始化时根据 `offload_optimizer` 配置决定走 `CPUAdamBuilder` 还是 `FusedAdamBuilder`,二者都由本篇的 `load()` 返回。ZeRO-Offload 的"CPU 跑优化器"特性完全依赖 `TorchCPUOpBuilder` 的 `build_for_cpu` 自动降级能力。
- **下游服务推理**:[inference/v2/](file:///workspace/deepspeed/inference/v2/) 直接派生自 `CUDAOpBuilder`,见 [InferenceCoreBuilder](file:///workspace/op_builder/inference_core_ops.py)、[InferenceCutlassBuilder](file:///workspace/op_builder/inference_cutlass_builder.py)、[RaggedOpsBuilder](file:///workspace/op_builder/ragged_ops.py)。它们的 `absolute_name()` 直接落在 `deepspeed.inference.v2.kernels.*`。

### 6.3 延伸阅读

- 官方安装文档:[docs/_tutorials/advanced-install.md](file:///workspace/docs/_tutorials/advanced-install.md) — `DS_BUILD_*` 全量说明、`TORCH_CUDA_ARCH_LIST`、CUDA mismatch 处理
- PyTorch cpp_extension 文档:https://pytorch.org/docs/stable/cpp_extension.html — JIT `load()` 的官方说明
- 05 篇:[ReadCode/05-混合精度与优化器.md](./05-混合精度与优化器.md) — `DeepSpeedCPUAdam`/`FusedAdam` 优化器如何调用本篇的 op module
- 06 篇:加速器抽象(尚未发布) — `accelerator/` 的 9 种硬件抽象与 `op_builder_dir` 路由
- 01 篇:[ReadCode/01-总览-架构与设计理念.md](./01-总览-架构与设计理念.md#) — `op_builder/` 与 `accelerator/` 为何放在 `/workspace` 顶层而非 `deepspeed/` 包内
- CUTLASS 仓库:https://github.com/NVIDIA/cutlass — `EvoformerAttnBuilder` 与 `InferenceCutlassBuilder` 的外部依赖
- ninja:https://ninja-build.org/ — JIT 编译底层驱动
