# DeepSeek V4.1 Flash 训推一致性改动点梳理

## 概览

**同一策略、同一图文前缀、同一个回答 token，训练和推理算出的 logprob 能否逐位相同？** rollout 在生成时记录分数，Actor 用自己的权重和前向重放实际回答。要让这两份分数一致，从图片展开的位置到最后一次词表归约，每一步都要对上。

本文比较 **1127 原生 A5 基线** 与最终分支 `codex/dsv41-1201_1-optimized`。各节先指出 1127 的分歧，再说明最终代码改了哪一侧。「无修改」指本小节涉及的路径。**所有流程图都画 1127 基线**，双栏图左侧为训练、右侧为推理。

### 各模块的对齐方向

| 模块 | 先看哪里 | 最终版的修改方向 |
| --- | --- | --- |
| 图文前缀 · [1.1](#sec-1-1) | 同一张图展开几个位置？回答从哪一位开始？ | **两侧统一输入**，使用原图、同一模板和实际回答 ID。 |
| 视觉塔 · [1.2–1.3](#sec-1-2) | 线性投影和冻结 Attention 分别落到哪个 NPU 内核？ | **投影是推理对齐训练**，**冻结 Attention 是训练对齐推理**。 |
| Attention · [2.1–2.3](#sec-2-1) | 同一位置的 RoPE 系数、KV 值和历史行号是否相同？ | **推理对齐训练**，统一旋转舍入、BF16 缓存和索引打分。 |
| 分页 KV 与 CP4 · [2.4–2.6](#sec-2-4) | 推理是否写对物理槽？分段训练是否看到正确的历史？ | **推理端**修复写槽、优化取键。**训练对齐推理**的可见范围和压缩索引语义。 |
| mHC 残差混合 · [3.1–3.2](#sec-3-1) | 子层前后的残差怎样混合？小批 decode 实际算了多少行？ | **推理对齐训练**的 pre / post 算术，再缩减推理小批的填充。 |
| FFN / MoE · [4.1–4.4](#sec-4-1) | 选中哪六个专家？各槽何时加权、缩放、加共享输出？ | **两侧统一**路由与激活算术，**推理对齐训练**的回收加权顺序。空分片在训练端修复。 |
| Engram · [5.1](#sec-5-1) | 末轴点积怎样归约？门控怎样处理负零？ | **推理对齐训练**的求和与符号规则，仅涉及启用 Engram 的层。 |
| 输出词表与采样 · [6.1–6.2](#sec-6-1) | 哪些词进入 softmax 分母？两端是否沿同一条回答评分？ | **双向**。推理对齐 Actor 的有效词表，Actor 对齐推理的 BF16 语言头。两侧绑定同一条轨迹。 |
| Actor 评分 · [6.3–6.5](#sec-6-3) | 同一行 logits 怎样算已选词分数？loss 实际用了哪一份？ | **训练对齐推理**的 V2 评分。CP 本地评分是训练通信优化，loss 入口做双侧验收。 |
| BI 与运行时 · [7.1–7.6](#sec-7-1) | 两端实际用了哪一版参数、哪个确定性等级？时间花在哪一阶段？ | **两侧统一**等级和更新后的权重。加载、休眠、主存和重算按各自阶段处理。 |

**怎样看算子的来源。** “推理对齐训练”指训练提供数值参照。要判断工作量，还要看推理是调用已有内核、按训练顺序组合现有算子，还是新写了设备内核。“新增”均相对于锁定的 1127 基线。

<details>
<summary>四个例子看懂“复用算子”和“新增内核”</summary>

| 在哪里 | 谁提供底层计算 | 最终分支具体增加了什么 |
| --- | --- | --- |
| 视觉投影（1.2） | TorchNPU 已有的 `npu_linear` | vLLM Ascend 新增推理包装层，显式选择这个入口。 |
| mHC 前后处理（3.1） | 训练已用的 CANN Transformer 扩展 | 推理增加调用与分块封装，直接复用训练的 pre / post。 |
| RoPE、分页取键（2.1、2.5） | 本次在 vLLM Ascend 增写的两个 Triton 设备内核 | `_rotate` 实现训练式旋转，`_read_index_keys` 融合按页读键和精度转换。 |
| Actor 评分（6.3） | vLLM Ascend V2 在 1127 已有的 Triton 评分内核 | verl 接入已有前向，另外实现 Actor 反向。 |

TorchNPU 是 PyTorch 在昇腾上的扩展。CANN 提供设备算子和运行时接口。ATen 是 PyTorch 的底层张量算子层。Triton 是编写设备内核的工具，所以看到 Triton 时还要看该内核由哪个仓库提供、是否已在基线存在。

</details>

### 已验证的范围

| 代码与模型 | 验证配置 | 四步真实 RL 的结果 |
| --- | --- | --- |
| `1201_1` · 全专家 | 40 层，每层 384 个路由专家，每 token 选 6 个。64 张 Ascend 950DT，训练 TP1 / FSDP64 / EP64 / CP4，推理 TP1 / DP64 / EP64 | 1,024 输入、2,048 输出。**786,432** 个有效位置的 FP32 logprob 零位差，覆盖参数更新和权重同步。 |
| 最终优化版 · Top32 | 每层保留 32 个路由专家，4 卡。在 `1201_1` 上增加共享专家多流、mHC 小批 pre 按活跃行启动和单块去拼接 | 相同输入输出长度，**131,072** 个有效位置零位差。64 条轨迹及原始分数与 `1201_1` 逐位相同。 |

性能计时使用 1,024 输入、512 输出，见第 8 章。[Top32 性能和回归记录](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

<details>
<summary>术语与四个仓库的对照提交</summary>

**BI**（批次不变性）要求同一请求换批或换序时输出仍相同。**PD 一致性**比较同一历史整段输入（prefill）和逐 token 输入（decode）时的对应位置。**CP** 沿序列切分上下文，**EP** 在设备间划分专家，**DP** 用不同副本处理不同请求。文中的位差指同一位置浮点数的原始位型不同。

| 仓库 | 1127 原生 A5 基线 | 最新优化版 |
| --- | --- | --- |
| FSDPTurbo | `936583ced05ab3e00aa5790054546215d9c838af` | `0eee77ab28bb8bf088dede4fd25a3d25015c1a16` |
| verl | `eea0aa6f5df3a1088c2cf85e1004325940041411` | `bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc` |
| vLLM Ascend | `86d4567dfa373c8bb8781737cceec29f1d4d5d05` | `8d0439a67429e57a87177d63dca4b39dae10abb8` |
| vLLM Core | `fd46ca5adaee11331a4c2f1b74483fef491f03cf` | `fd46ca5adaee11331a4c2f1b74483fef491f03cf` |

</details>

<details>
<summary>1127 基线总览 · 一步 RL 怎样经过训练和推理</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 共卡 RL 整步流程
    accDescr: 原生 A5 基线从图文取图、在线采样和 Actor 更新，到权重同步和下一轮生成。
    D["图文请求&nbsp;&nbsp;<br/>通用取图与聊天模板&nbsp;&nbsp;"]
    D --> I["推理 · 原生 A5 rollout&nbsp;&nbsp;<br/>展开图像占位，在线采样&nbsp;&nbsp;"]:::inferStep
    I --> A["训练 · Actor&nbsp;&nbsp;<br/>按实际回答 ID 评分并更新&nbsp;&nbsp;"]:::trainStep
    A --> S["共卡交接&nbsp;&nbsp;<br/>恢复推理权重并同步，再恢复 KV&nbsp;&nbsp;"]
    S --> N["下一轮 rollout&nbsp;&nbsp;<br/>使用已加载的策略&nbsp;&nbsp;"]:::inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

## 1. 视觉与图文输入

一条图文提示里，**模板**拼接角色、文本与图片占位符，并标记助手从哪里开始回答。**图像 processor** 把 RGB 图像缩放并切成 patch（小图块），得到网格尺寸。**token 展开**再据此把一个图片占位符替换成视觉特征所需的一段位置。先核对两侧第一枚回答 token 的位置，再比较视觉塔的数值，才能保证比较的是同一件事。

<a name="sec-1-1"></a>

### 1.1 图文前缀与回答起点

训练在 Actor 前展开图像占位，推理把每张图只占一个位置的紧凑提示交给 vLLM 展开。通用取图入口可能提前缩放原图。一旦两端的网格相差一行，图像 token 的数量和回答起点都会改变。

- **训练侧修改点**　verl 新增 `prepare_training_prompt`，复用 FSDPTurbo 已有的 `prepare_vl_inputs`，用同一模板文本和原图生成展开后的 token 和图像位置，再拼上实际回答 ID。
- **推理侧修改点**　verl 的 `process_multi_modal_info` 改为只解码原始 RGB，让 V4.1 图像 processor 决定尺寸。vLLM Core 沿用已有的 `PromptReplacement`，按网格展开紧凑提示。这几步都是输入处理函数。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 1.1 图文前缀与回答起点
    accDescr: 左侧为基线训练，右侧为基线推理。输入检查。提前缩放可能改变 patch 或网格。两侧展开位置不同会偏移回答起点。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["聊天模板拼接角色、文本和图片占位&nbsp;&nbsp;<br/>通用入口取图&nbsp;&nbsp;"] --> T2["FSDPTurbo processor 切 patch&nbsp;&nbsp;<br/>按网格展开图像占位&nbsp;&nbsp;"] --> T3["将展开前缀和实际回答交给 Actor&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["通用入口取图&nbsp;&nbsp;<br/>紧凑提示每张图保留 1 个占位&nbsp;&nbsp;"] --> I2["vLLM processor 生成 patch 与网格&nbsp;&nbsp;<br/>按网格替换占位 token&nbsp;&nbsp;"] --> I3["用展开前缀生成并回传回答 ID&nbsp;&nbsp;"]
    end
    B["<b>输入检查</b>&nbsp;&nbsp;<br/>提前缩放可能改变 patch 或网格&nbsp;&nbsp;<br/>两侧展开位置不同会偏移回答起点&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-1-2"></a>

### 1.2 视觉线性投影

训练和推理的源码都写作 `nn.Linear`。差别发生在调用之后。推理的 `F.linear` 经过服务进程的算子分派，相同的 BF16 patch 和权重仍可能得到末位不同的投影。

- **训练侧修改点**　无修改。
- **推理侧修改点**　vLLM Ascend 新增视觉层 `DeepseekV41VisionLinear`。训练式开关启用且输入在 NPU 上时，该层显式调用 **TorchNPU 已有的 `torch_npu.npu_linear`**，沿用原有权重和 bias。改动发生在推理的调用入口，覆盖 patch、QKV、Attention 输出、视觉 MLP 和到语言主干的对应投影。

训练源码仍调用 PyTorch 的 `nn.Linear`。这里的“推理对齐训练”说的是投影结果的数值语义。两个框架的 Python 调用名可以不同。 [视觉投影调用入口](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vision.py#L35) · [TorchNPU 的 npu_linear API 声明](https://gitee.com/ascend/op-plugin/blob/b428af8bdd4bf53ccac97578f3b0e77584b0d2f9/op_plugin/config/op_plugin_functions.yaml)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 1.2 视觉线性投影
    accDescr: 左侧为基线训练，右侧为基线推理。投影位差来源。即使输入和权重相同。两端实际内核和舍入仍可能有差异。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["读取 BF16 视觉输入&nbsp;&nbsp;"] --> T2["训练视觉塔调用 nn.Linear&nbsp;&nbsp;"] --> T3["输出 patch、QKV 等投影结果&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["读取 BF16 视觉输入&nbsp;&nbsp;"] --> I2["推理视觉塔调用原生 nn.Linear&nbsp;&nbsp;<br/>经 F.linear 及推理侧算子分派&nbsp;&nbsp;"] --> I3["输出 patch、QKV 等投影结果&nbsp;&nbsp;"]
    end
    B["<b>投影位差来源</b>&nbsp;&nbsp;<br/>即使输入和权重相同&nbsp;&nbsp;<br/>两端实际内核和舍入仍可能有差异&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-1-3"></a>

### 1.3 冻结视觉 Attention

训练用 `npu_fusion_attention`（FlashAttentionScore），推理在 BI 路径用融合推理 Attention（FIA）。即使同一张图的 Q/K/V 和双向可见范围相同，两种内核的归约也可能产生末位差。

- **训练侧修改点**　冻结前向复用**基线推理已用的 BI 融合 Attention**。FSDPTurbo 新增适配，将单图 Q/K/V 从 `[1, S, N, D]` 整理为 `[S, N, D]`，三个维度依次是 token 数、注意力头数、每头维度。传入真实长度 `S`，输出再恢复 batch 维，图内 token 仍双向可见。
- **推理侧修改点**　无修改。

**算子来源。** 训练基线的 `torch_npu.npu_fusion_attention` 由 TorchNPU 提供。替换后的 `npu_fused_infer_attention_score_batch_invariant` 由独立的 `batch_invariant_ops` 扩展注册，配套设备实现随 `cann-ops-batch_invariant` 包交付。1127 的 vLLM Ascend 已将其接到推理 FIA 入口。本次增加的是训练端对该前向算子的调用，适用范围限于无需梯度的冻结视觉塔。 [1127 的 FIA 分派](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/batch_invariant.py#L152) · [BI 设备包与扩展安装](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/csrc/build_batch_invariant_ops.sh#L56)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 1.3 冻结视觉 Attention
    accDescr: 左侧为基线训练，右侧为基线推理。算子分叉点。训练和推理使用各自的融合实现。归约顺序可能引入位差。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["整理冻结视觉塔的 BF16 Q/K/V&nbsp;&nbsp;"] --> T2["以整张图为双向可见序列&nbsp;&nbsp;"] --> T3["npu_fusion_attention&nbsp;&nbsp;<br/>走 FlashAttentionScore&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["整理视觉塔的 BF16 Q/K/V&nbsp;&nbsp;"] --> I2["以整张图为双向可见序列&nbsp;&nbsp;"] --> I3["启用 BI 时走推理融合 Attention&nbsp;&nbsp;"]
    end
    B["<b>算子分叉点</b>&nbsp;&nbsp;<br/>训练和推理使用各自的融合实现&nbsp;&nbsp;<br/>归约顺序可能引入位差&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<details>
<summary>第 1 章源码索引</summary>

- **1.1**　[verl · deepseek_v41_vl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/tokenizer/deepseek_v41_vl.py) · vLLM Core · `vllm/models/deepseek_v41/common/mm_preprocess.py` · [verl · single_turn_agent_loop.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/experimental/agent_loop/single_turn_agent_loop.py) · [prepare_vl_inputs（1127）](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/936583ced05ab3e00aa5790054546215d9c838af/fsdp_turbo/models/deepseek/deepseek_v41/image_processor.py#L205)
- **1.2**　[vllm-ascend · vision.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vision.py)
- **1.3**　[FSDPTurbo · vision_flash_attention.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/vision_flash_attention.py) · [vllm-ascend · vision.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vision.py)

</details>

## 2. Attention

一次 decode 既要**读对值**，也要**找对行**。当前 token 的查询向量 Q 先按全局位置做 RoPE 旋转。索引器用单独的索引 K 选出历史位置，主 Attention 再读这些位置的 KV。推理用页表把逻辑位置映射到物理缓存，连续的两个 token 可以落在不同的页。训练启用 CP4 时，序列被切到四个 rank（参与分布式计算的进程），各段的 Q 仍需看到正确的全局前缀。

<details>
<summary>1127 基线总览 · Attention 的历史读取路径</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · Attention 的两条历史读取路径
    accDescr: 左侧为基线训练，右侧为基线推理。基线分叉点。旋转算术、历史精度和可见行组织均可不同。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["由 CP 位置产生 Q/K 旋转系数&nbsp;&nbsp;"] --> T2["从 BF16 历史选行&nbsp;&nbsp;<br/>汇集 KV 给本段 Q&nbsp;&nbsp;"] --> T3["用 BSND 做稀疏 Attention&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["RoPE 旋转并写入 A5 打包页&nbsp;&nbsp;"] --> I2["量化 Lightning Indexer 选行&nbsp;&nbsp;"] --> I3["混合精度 Attention 读取分页历史&nbsp;&nbsp;"]
    end
    B["<b>基线分叉点</b>&nbsp;&nbsp;<br/>旋转算术、历史精度和可见行组织均可不同&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-2-1"></a>

### 2.1 RoPE 的位置与舍入

对同一全局位置，训练按 `(1 / freq) / factor` 计算 YaRN 插值频率，推理按 `1 / (factor × freq)` 计算，再调用 TorchNPU 已有的 `npu_rotary_mul`。两式在实数上等价，FP32 的中间舍入可能不同。差异一旦写入 K 缓存，后续 decode 会再次读到。

- **训练侧修改点**　无修改。
- **推理侧修改点**　vLLM Ascend 按训练顺序在 CPU 建表，用 PyTorch 的 `torch.polar` 取 FP32 正余弦，再按全局位置旋转 Q/K。适配形状调用**本次新增的 Triton 内核 `_rotate`**，一次读入奇偶元素、以 FP32 算乘加、写回 BF16。调用时关闭乘加融合，以保留中间舍入。其他形状回到使用同一系数的训练式实现。 [新增 Triton 旋转内核](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/triton/dsv41_training_rope.py#L7)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.1 RoPE 的位置与舍入
    accDescr: 左侧为基线训练，右侧为基线推理。旋转位差来源。YaRN 的除法次序和 Q/K 旋转实现不同。差异可以跟随 K 缓存到下一次解码。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按 CP 段的全局位置取系数&nbsp;&nbsp;"] --> T2["YaRN 为 (1 / freq) / factor&nbsp;&nbsp;<br/>构造复数旋转系数&nbsp;&nbsp;"] --> T3["用训练的复数旋转更新 Q/K&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按请求中的 token 位置查表&nbsp;&nbsp;"] --> I2["YaRN 为 1 / (factor × freq)&nbsp;&nbsp;<br/>预先构造 cos / sin&nbsp;&nbsp;"] --> I3["用 npu_rotary_mul 旋转 Q/K&nbsp;&nbsp;<br/>更新推理的 K 缓存&nbsp;&nbsp;"]
    end
    B["<b>旋转位差来源</b>&nbsp;&nbsp;<br/>YaRN 的除法次序和 Q/K 旋转实现不同&nbsp;&nbsp;<br/>差异可以跟随 K 缓存到下一次解码&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[RoPE 公式、融合条件与单项计时](DeepSeek%20V4.1%20Flash%20RoPE%20一致性与性能优化.md)

<a name="sec-2-2"></a>

### 2.2 BF16 主 KV 与索引键

训练保留 BF16 历史。1127 的 A5 推理用 `kv_compress_epilog_v2` 把滑窗 KV 和压缩 KV 分别写成带 scale 的 FP8 和打包 FP4。独立的索引 K 也以打包 FP4 存储。**主 KV** 精度改变，会改变同一行读出的值。**索引 K** 精度改变，还可能让索引器选中另一行。

- **训练侧修改点**　无修改。
- **推理侧修改点**　保留分页与增量写入，将滑窗 KV、压缩 KV 和索引 K 改为 BF16。主 Attention 接入 **CANN Transformer 算子包**已有的 `sparse_flash_mla_metadata` 和 `sparse_flash_mla`。前者整理计算所需的长度、布局等元数据，后者按索引读取 `PA_BBND` 分页 KV 并计算输出。训练已经使用这一算子族。

**基线与改动边界。** 1127 的打包写入通过 vLLM Ascend 的 `_C_ascend.kv_compress_epilog_v2` 绑定调用 `aclnnKvCompressEpilogV2`，混合精度 Attention 使用 A5 配套算子包。1127 代码里也已有 BF16 的 Python 封装。最终版在这套配方中切换缓存与调用路径，并补齐压缩比例等参数。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.2 BF16 主 KV 与索引键
    accDescr: 左侧为基线训练，右侧为基线推理。缓存精度分叉点。主 KV 量化会改变读取值。索引 K 量化还可能改变所选历史行。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["生成 BF16 主 KV 和独立索引 K&nbsp;&nbsp;"] --> T2["保留可见的 BF16 历史&nbsp;&nbsp;"] --> T3["选行后读取主 KV 做稀疏 Attention&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["滑窗 KV 写入打包 FP8 页&nbsp;&nbsp;"] --> I2["压缩 KV 与索引 K 写入打包 FP4 页&nbsp;&nbsp;"] --> I3["索引器选行，混合精度 Attention 读页&nbsp;&nbsp;"]
    end
    B["<b>缓存精度分叉点</b>&nbsp;&nbsp;<br/>主 KV 量化会改变读取值&nbsp;&nbsp;<br/>索引 K 量化还可能改变所选历史行&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-2-3"></a>

### 2.3 稀疏索引器的打分与选行

训练在 BF16 索引键上逐头打分，推理通过 A5 配套 DSL 算子包的量化 Lightning Indexer 在打包键上打分、选行。两个候选在 Top-k 边界接近时，分数的末位差可能换掉一行，使主 Attention 直接读取另一段历史。

- **训练侧修改点**　CP 索引器按真实前缀长度为有效 Q 选行，将补齐位置排除在有效评分之外。
- **推理侧修改点**　vLLM Ascend 新增面向分页缓存的索引器，用 **PyTorch 现有算子组合**复现训练的打分和候选规则。图模式入口为 `select_training_indexer_decode_graph`。下面的 `einsum`、ReLU、求和、`topk` 和排序都是该组合的步骤。

1. **算分。** 将 Q/K 转为 FP32，用 `einsum` 计算每头点积，再做 ReLU、乘该头的权重，最后跨头求和。
2. **限定范围。** 用全局位置、压缩比例和请求真实长度屏蔽不可见行。候选源层按块筛选并保留最新可见块，消费层仅在给定候选块内选 token。
3. **输出行号。** 取 Top-k 后按历史位置排序，固定宽度中的无效项填 `-1`。用这组行号和训练比较，可把选行差异定位在主 Attention 之前。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.3 稀疏索引器的打分与选行
    accDescr: 左侧为基线训练，右侧为基线推理。选行分叉点。键精度和候选规则可能改变边界分数。从而替换 Top-k 中的历史行。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["从 BF16 索引 K 读取可见历史&nbsp;&nbsp;"] --> T2["逐头算点积、ReLU 与加权分数&nbsp;&nbsp;"] --> T3["应用可见范围，选出历史 Top-k&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["把索引 K 量化到 A5 打包页&nbsp;&nbsp;"] --> I2["量化 Lightning Indexer 打分&nbsp;&nbsp;<br/>按层生成或使用候选块&nbsp;&nbsp;"] --> I3["输出给主 Attention 的历史位置&nbsp;&nbsp;"]
    end
    B["<b>选行分叉点</b>&nbsp;&nbsp;<br/>键精度和候选规则可能改变边界分数&nbsp;&nbsp;<br/>从而替换 Top-k 中的历史行&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-2-4"></a>

### 2.4 大型 BF16 页池的单行写槽

训练按序列位置保存 KV，推理要先把该位置映射为物理页号和页内行。在 A5 大页池的独立 BF16 探针中，vLLM Ascend 的 `npu_scatter_nd_update_sk`（绑定 `aclnnScatterNdUpdateSk`）的单行更新曾落到页首，导致下一次 decode 读到旧值。1127 默认 A5 打包缓存另走扁平槽写入。

- **训练侧修改点**　无修改。
- **推理侧修改点**　把页号和页内行换算成绝对行，交给 vLLM Ascend **已有的 `DeviceOperator.scatter_cache` 设备适配入口**。在满足布局条件且接口可用的 A5 上，实际调用 TorchNPU 的 `npu_scatter_pa_cache`，否则适配入口可回退到 `npu_scatter_nd_update_`。本次修复的是单行分派和地址计算。例如每页 128 行时，槽 `[28, 125]` 应写第 `28 × 128 + 125 = 3709` 行，无效槽以 `-1` 跳过。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.4 大型 BF16 页池的单行写槽
    accDescr: 左侧为基线训练，右侧为基线推理。写槽检查。大页池 BF16 探针中，SK 曾写入页首。该现象对应非打包写入分支。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["把新 KV 保存在对应的序列位置&nbsp;&nbsp;"] --> T2["按可见范围读取历史&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["页表给出页号和页内槽位&nbsp;&nbsp;"] --> I2["A5 打包分支按扁平槽写入&nbsp;&nbsp;<br/>非打包分支使用 SK 二维坐标&nbsp;&nbsp;"] --> I3["下一次 decode 按页表读回&nbsp;&nbsp;"]
    end
    B["<b>写槽检查</b>&nbsp;&nbsp;<br/>大页池 BF16 探针中，SK 曾写入页首&nbsp;&nbsp;<br/>该现象对应非打包写入分支&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[单行写槽探针](DeepSeek%20V4.1%20Flash%20性能优化.md)

<a name="sec-2-5"></a>

### 2.5 按物理行读取分页索引键

训练按序列取得索引 K，1127 推理按页读取打包键及 scale。第 2.2 节改用 BF16 后，decode 每步仍要查页、取行并转 FP32，供下一步打分。这里优化的是取键开销。

- **训练侧修改点**　无修改。
- **推理侧修改点**　vLLM Ascend **本次新增 Triton 内核 `_read_index_keys`**，由 `read_decode_keys_fp32` 调用。一个内核完成查页、按物理步幅读取 BF16 键和转 FP32，省去单独取行后的转换。回退路径可用 PyTorch 的 `as_strided` 建立共享存储视图，再用 `index_select` 取行。候选缓冲区按模型最大长度和块大小设上界，每步有效范围仍由请求真实长度决定。 [新增 Triton 取键内核](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/triton/dsv41_index_key_read.py#L10)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.5 按物理行读取分页索引键
    accDescr: 左侧为基线训练，右侧为基线推理。取键分叉点。训练按序列取 BF16 键。推理按页读打包键和量化比例。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按序列位置取得 BF16 索引 K&nbsp;&nbsp;"] --> T2["在训练打分路径消费这些键&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["通过页表定位打包索引键和 scale&nbsp;&nbsp;"] --> I2["量化 Lightning Indexer 读取并打分&nbsp;&nbsp;"] --> I3["按源层或消费层的候选块规则选行&nbsp;&nbsp;"]
    end
    B["<b>取键分叉点</b>&nbsp;&nbsp;<br/>训练按序列取 BF16 键&nbsp;&nbsp;<br/>推理按页读打包键和量化比例&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[分页取键代码路径与实测](DeepSeek%20V4.1%20Flash%20索引键读取优化.md)

<a name="sec-2-6"></a>

### 2.6 CP4 的 BSND 稀疏 Attention

推理从页表获得每个请求的真实历史。训练沿序列切成四段，每个 rank 保留本段 Q，通过 KV-AllGather 取历史。1127 已有 BSND 稀疏前向。当物理补齐长度被当作有效历史，或压缩行号用错坐标系时，同一个 Q 会看到不同的历史行。

- **训练侧修改点**　FSDPTurbo 沿用已有的 KV-AllGather 和 **CANN `cann_ops_transformer.ops` 的稀疏 Attention 前、反向算子**。本次把真实长度传给索引器，并在调用前校正压缩坐标、整理连续布局。
- **推理侧修改点**　无修改。

**分段示例。** 滑窗宽度为 128 时，全局位置 128 的 Q 可以看到位置 1–128，即使这个 Q 是新 CP 段的第一个位置。

1. **前缀和坐标。** 按真实长度为有效 Q 选行，裁出本段需要的全局 KV 前缀。把内部拼接坐标换成压缩区的相对行号，并将 Q、原始 KV、压缩 KV 整理为连续张量。
2. **前向和反向。** `sparse_flash_mla_metadata` 组织长度、窗口和索引，`sparse_flash_mla` 以 BSND（批、序列、头、头维）返回本段输出及 softmax 的对数归一化量 LSE。反向将该输出、LSE 和相同的窗口与索引交给 `sparse_flash_mla_grad`，计算 Q、KV 和 sink 的梯度。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 2.6 CP4 的 BSND 稀疏 Attention
    accDescr: 左侧为基线训练，右侧为基线推理。可见范围检查。训练的分段、补齐和压缩坐标。须与推理页表中的实际历史位置对应。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["每个 CP rank 保留本段 Q&nbsp;&nbsp;<br/>AllGather 汇集所需的 KV 历史&nbsp;&nbsp;"] --> T2["按原有位置和窗口生成索引&nbsp;&nbsp;<br/>构造 BSND 输入&nbsp;&nbsp;"] --> T3["稀疏 Attention 前向并执行反向&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["以请求元数据确定位置与长度&nbsp;&nbsp;"] --> I2["通过页表和压缩索引取历史&nbsp;&nbsp;"] --> I3["执行 A5 分页稀疏 Attention&nbsp;&nbsp;"]
    end
    B["<b>可见范围检查</b>&nbsp;&nbsp;<br/>训练的分段、补齐和压缩坐标&nbsp;&nbsp;<br/>须与推理页表中的实际历史位置对应&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<details>
<summary>第 2 章源码索引</summary>

- **2.1**　[vllm-ascend · rope_dsv4.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/rope_dsv4.py)
- **2.2**　[vllm-ascend · cache_config.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/cache_config.py) · [vllm-ascend · sparse_flash_mla.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/attention/sparse_flash_mla.py) · [vllm-ascend · sparse_flash_mla_tiling.cpp](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/csrc/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp) · [vllm-ascend · mixed_quant_attention.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py) · [1127 已有的 BF16 算子加载入口](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/attention/sparse_flash_mla.py#L17) · [原生打包 KV 的 ACLNN 绑定](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/csrc/attention/kv_compress_epilog_v2/kv_compress_epilog_v2_torch_adpt.h#L126)
- **2.3**　[vllm-ascend · dsv41_training_indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_training_indexer.py) · [FSDPTurbo · context_parallel.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [1127 的量化 DSL 包入口](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/ops/packaged_attention.py#L23)
- **2.4**　[vllm-ascend · dsa_v41.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/attention/dsa_v41.py) · [A5 页缓存写入分派](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/device/device_op.py#L1051) · [SK 的 ACLNN 绑定](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/csrc/torch_binding.cpp#L2017)
- **2.5**　[vllm-ascend · dsv41_index_key_read.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/triton/dsv41_index_key_read.py) · [vllm-ascend · dsv41_training_indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_training_indexer.py) · [vllm-ascend · indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/indexer.py)
- **2.6**　[FSDPTurbo · context_parallel.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [FSDPTurbo · sparse_attention.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/sparse_attention.py) · [1127 的 CANN 前向与反向入口](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/936583ced05ab3e00aa5790054546215d9c838af/fsdp_turbo/ops/npu/sparse_attention.py#L29)

</details>

## 3. mHC

普通残差连接把子层输出加回输入。这里的 **mHC 维护四路残差**。pre 根据当前状态计算混合系数，把四路合成 Attention 或 FFN 的输入。post 再将子层输出和残差混回四路。3.1 对齐混合算术，3.2 解释同一算子为什么还能少算填充行。

<details>
<summary>1127 基线总览 · 子层前后的残差混合</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · mHC 残差混合的算子分工
    accDescr: 左侧为基线训练，右侧为基线推理。基线分叉点。前后处理算子和输入行组织有差别。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按训练序列调用 mHC pre&nbsp;&nbsp;"] --> T2["运行 Attention 或 FFN&nbsp;&nbsp;"] --> T3["mHC post 混回残差并准备反向&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按推理批调用 HcPreV3&nbsp;&nbsp;"] --> I2["运行 Attention 或 FFN&nbsp;&nbsp;"] --> I3["HcPost 混回残差&nbsp;&nbsp;"]
    end
    B["<b>基线分叉点</b>&nbsp;&nbsp;<br/>前后处理算子和输入行组织有差别&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-3-1"></a>

### 3.1 残差混合前后处理

Attention 或 FFN 前，mHC pre 把多路残差混成子层输入。子层算完，post 再把输出混回残差。训练使用 delayed-premix，推理用 `npu_hc_pre_v3` 和 `npu_hc_post`。两套实现的归约次序和 BF16 舍入点可能不同，原生 pre 的归约划分还受 token 行数影响。

- **训练侧修改点**　FSDPTurbo 在已有 CANN mHC 前向外增加 BI 分块，保存 premix 等中间量。反向仍调用同一算子包已有的 `mhc_pre_sinkhorn_premix_backward` 和 `mhc_post_backward`。
- **推理侧修改点**　vLLM Ascend 新增推理封装，两处直接调用**训练已经使用的 CANN mHC 算子**。子层前用 `torch.ops.cann_ops_transformer.mhc_pre_sinkhorn_premix` 生成混合输入，子层后用同一命名空间的 `mhc_post` 混回残差。

**算子来源。** 基线推理的 `npu_hc_pre_v3` 和 `npu_hc_post` 是 vLLM Ascend 的 `_C_ascend` 扩展入口，分别调用 `aclnnHcPre` 和 `aclnnHcPost`。最终版切到 CANN Transformer 扩展的注册入口，推理封装会导入 `cann_ops_transformer_customize`。两端复用同一组前向算子，各自负责分块和输入整理。 [1127 训练端的 mHC 算子注册](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/936583ced05ab3e00aa5790054546215d9c838af/fsdp_turbo/ops/mhc/mhc_ascendc.py#L74) · [推理端调用同一 premix](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/batch_invariant_hc.py#L73)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 3.1 残差混合前后处理
    accDescr: 左侧为基线训练，右侧为基线推理。残差位差来源。pre / post 采用不同算子。归约或舍入差异会随残差传到后续层。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["用 mHC pre 得到混合输入和系数&nbsp;&nbsp;"] --> T2["运行 Attention 或 FFN&nbsp;&nbsp;"] --> T3["mHC post 混回残差，并保留反向状态&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["用 HcPreV3 得到混合输入和系数&nbsp;&nbsp;"] --> I2["运行 Attention 或 FFN&nbsp;&nbsp;"] --> I3["用 HcPost 混回残差&nbsp;&nbsp;"]
    end
    B["<b>残差位差来源</b>&nbsp;&nbsp;<br/>pre / post 采用不同算子&nbsp;&nbsp;<br/>归约或舍入差异会随残差传到后续层&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-3-2"></a>

### 3.2 小批解码的物理行数

训练按序列块执行 mHC，1127 推理的 HcPreV3 根据输入行数选设备 tiling。换成训练式算术后，小批 decode 的成本转而取决于送进 pre / post 的物理行数，哪怕最终只需要 4 个 token。

- **训练侧修改点**　无修改。
- **推理侧修改点**　以 4 个活跃 token 为例，训练 BI 参考按 128 行分块。`1201_1` 在适配的小批分支使用 **pre 16 行、post 16 行**。最终版在已验证的 A5 BF16、等级 3、隐藏维 5,120、四路 mHC 条件下使用 **pre 4 行、post 16 行**。行数选择和单块返回都在第 3.1 节的 vLLM Ascend 封装中完成。底层仍调用同一 CANN pre / post，单块时直接返回有效行，省去 PyTorch 的 `torch.cat`。

4 行图回放探针中，pre 的中位耗时由 83.92 µs 降到 66.79 µs，四路输出的原始位型相同。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 3.2 小批解码的物理行数
    accDescr: 左侧为基线训练，右侧为基线推理。性能检查。训练按序列段组织，推理按小批组织。有效 token 数与设备工作量需分别观察。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按训练段向 mHC 传入序列激活&nbsp;&nbsp;"] --> T2["计算混合输入和残差&nbsp;&nbsp;<br/>保留反向所需数据&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["小批 decode 交给原生 HcPreV3&nbsp;&nbsp;"] --> I2["算子按输入行数做设备 tiling&nbsp;&nbsp;"] --> I3["原生 HcPost 计算返回的活跃行&nbsp;&nbsp;"]
    end
    B["<b>性能检查</b>&nbsp;&nbsp;<br/>训练按序列段组织，推理按小批组织&nbsp;&nbsp;<br/>有效 token 数与设备工作量需分别观察&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[Top32 实测与逐位回归](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

<details>
<summary>第 3 章源码索引</summary>

- **3.1**　[vllm-ascend · batch_invariant_hc.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/batch_invariant_hc.py) · [FSDPTurbo · mhc_ascendc.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/mhc/mhc_ascendc.py)
- **3.2**　[vllm-ascend · batch_invariant_hc.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/batch_invariant_hc.py) · [FSDPTurbo · mhc_ascendc.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/mhc/mhc_ascendc.py)

</details>

## 4. MoE

**路由专家**只处理被分给自己的 token，**共享专家**为每个 token 计算一份额外输出。这个模型为每个 token 选 6 个路由专家。“槽”就是其中一个入选位置，它把专家 ID、专家输出与对应权重配成一组。专家分布在不同设备时，既要找对这 6 组值，也要按同一顺序加权。

<details>
<summary>1127 基线总览 · 专家分派和加权</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · MoE 的专家分派和加权
    accDescr: 左侧为基线训练，右侧为基线推理。基线分叉点。专家选择与加权各用一套原生路径。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["Router 选出专家并得到权重&nbsp;&nbsp;"] --> T2["AllToAll 分派并计算本地专家&nbsp;&nbsp;"] --> T3["回传输出后按来源槽位加权&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按原生 Router 和通信策略分派&nbsp;&nbsp;"] --> I2["计算本地专家及共享分支&nbsp;&nbsp;"] --> I3["按该通信分支加权与跨 rank 归并&nbsp;&nbsp;"]
    end
    B["<b>基线分叉点</b>&nbsp;&nbsp;<br/>专家选择与加权各用一套原生路径&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-4-1"></a>

### 4.1 Router 输入、专家选择与权重归一化

常规路由中，训练先做 gate 投影，再用 sqrt-softplus 算基础分。推理走自己的融合或通用 Top-k 分支。RMSNorm 后的舍入、gate 精度或求和顺序一旦不同，既可能换掉边界专家，也可能在六个 ID 完全相同时改变它们的权重。

- **训练侧修改点**　FSDPTurbo 调整 Gate，保持 FP32 gate 权重，用 PyTorch 的 `exp`、`log1p` 和 `sqrt` 分段计算稳定的 sqrt-softplus。保留未缩放的入选权重，将路由缩放移到专家回收后。
- **推理侧修改点**　对齐 RMSNorm 输出到 BF16 的舍入及 FP32 gate。常规路由用相同的稳定打分，**加偏置选 ID，从未加偏置的基础分取权重**，再用 PyTorch ATen 已有的 `aten.sum.dim_IntList` 求末轴和并归一化。vLLM Ascend 改写的是 Router 中的算术顺序。哈希路由使用独立的选 ID 规则。

**图像 token 的特例。** 1127 推理把连续 5 个 ID 视为图像标记。V4.1 只用 1 个 ID 表示图像跨度，最终分支设 `image_sentinel_count=1`，避免相邻文本 ID 被套用视觉路由偏置。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 4.1 Router 输入、专家选择与权重归一化
    accDescr: 左侧为基线训练，右侧为基线推理。路由检查。核对 Router 输入、专家 ID 与权重。Top-k 边界位差可改变分派。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["Router 将输入投影为 logits&nbsp;&nbsp;"] --> T2["常规路由用 sqrt-softplus 算分&nbsp;&nbsp;"] --> T3["偏置用于选专家&nbsp;&nbsp;<br/>原分数用于归一化和缩放&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按原生分支把激活交给 Router&nbsp;&nbsp;"] --> I2["原生融合或通用 Top-k 路径&nbsp;&nbsp;<br/>按配置计算分数和专家 ID&nbsp;&nbsp;"] --> I3["将路由权重交给专家合并&nbsp;&nbsp;"]
    end
    B["<b>路由检查</b>&nbsp;&nbsp;<br/>核对 Router 输入、专家 ID 与权重&nbsp;&nbsp;<br/>Top-k 边界位差可改变分派&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-4-2"></a>

### 4.2 SwiGLU 截断与路由、共享专家合并

训练的路由专家先做分组 GEMM（把多个专家各自的矩阵乘分组执行，训练 NPU 后端调用 TorchNPU 的 `npu_grouped_matmul`），1127 A5 配方再做融合截断 SwiGLU。推理按专家类型走相应的激活入口。即使输入和专家 ID 一样，先转 BF16 再截断，和先在 FP32 截断、激活再写回 BF16，也可能给出不同的专家输出。

- **训练侧修改点**　FSDPTurbo 关闭 1127 配方中来自 **CANN `cann_ops_nn`** 的融合 `clipped_swiglu`。已有的 `limited_swiglu` 分支用 PyTorch 分别截断 gate 和 up，再经训练侧 NPU 适配调用 TorchNPU 的 `npu_swiglu`。路由输出完成加权回收后再缩放，随后加共享专家输出。
- **推理侧修改点**　在适配的 dense/shared 路径，vLLM Ascend 将输入提到 FP32，对 gate 做上限截断、对 up 做双侧截断。`DeviceOperator.clipped_swiglu` 是设备适配函数。A5 的对齐分支把截断后的两半拼接，调用**与训练同源的 TorchNPU `npu_swiglu`**，再转回输入 dtype。此次调整的是输入精度、截断与合并顺序。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 4.2 SwiGLU 截断与路由、共享专家合并
    accDescr: 左侧为基线训练，右侧为基线推理。激活位差来源。核对截断与乘法的 dtype 和舍入点。再核对路由缩放与共享输出的合并位置。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["专家分组 GEMM 生成 Gate 和 Up&nbsp;&nbsp;"] --> T2["基线 A5 配方启用融合截断 SwiGLU&nbsp;&nbsp;"] --> T3["完成 SwiGLU，再合入共享专家贡献&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["专家投影生成 Gate 和 Up&nbsp;&nbsp;"] --> I2["原生 A5 激活入口做截断与 SwiGLU&nbsp;&nbsp;"] --> I3["按推理分支应用路由缩放和共享贡献&nbsp;&nbsp;"]
    end
    B["<b>激活位差来源</b>&nbsp;&nbsp;<br/>核对截断与乘法的 dtype 和舍入点&nbsp;&nbsp;<br/>再核对路由缩放与共享输出的合并位置&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-4-3"></a>

### 4.3 专家分派和槽位加权合并

训练用 AllToAll 把专家输出送回 token 来源 rank，再按原槽位加权。1127 推理可按批形状选择通信路径，其中一条在各 rank 先算浮点加权小计，再跨卡归并。即使六个专家 ID、权重和各专家输出都一样，两端的浮点累加次序也可能不同。

- **训练侧修改点**　AllToAll 前同步取回各 rank 的分片大小，等主机拿到完整的 token 数再发起通信。来源 rank 仍按原槽位加权。
- **推理侧修改点**　vLLM Ascend 新增专家槽合并逻辑，组合**已有的集合通信**与 **TorchNPU 的 `npu_moe_token_unpermute`**。后一个算子已用于基线训练的槽位恢复和加权。推理固定 AllGather 分派，把未加权槽值送回 token 来源 rank，再统一加权。

**三种通信各做什么？** AllToAll 让每个 rank 向不同专家的所属 rank 分别发送 token。AllGather 让每个参与 rank 收齐各方输入。ReduceScatter 在对应槽位归并数据，并让每个 rank 只取回自己负责的那一段。这里能按整数归并，是因为一个专家槽只有一个 rank 填入真实值。

1. 用 AllGather 分派，按路由映射还原「token × 6 个专家槽」。每个槽只有所属 rank 提供有效 BF16 值，其他 rank 填零。
2. 把相邻 BF16 值的原始位视为 INT32，再做整数 ReduceScatter。唯一提供方的位型可原样恢复，包括负零。
3. 恢复槽值并转 FP32，用 `npu_moe_token_unpermute` 按原槽位和 FP32 路由权重合并，再转回 BF16。

**性能改动。** 适配的 DP 路径复用路由 token ID，小行数、未量化的 TP1/PCP1 分支将激活和 gate 打包，减少 AllGather。最终 Top32 配方还用 `multistream_overlap_shared_expert` 在辅助流计算共享专家，事件同步后按原次序合并。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 4.3 专家分派和槽位加权合并
    accDescr: 左侧为基线训练，右侧为基线推理。累加分叉点。本地加权后浮点归并与回收后统一加权。会改变浮点加法次序。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["AllToAll 向所属专家分派 token&nbsp;&nbsp;"] --> T2["本地专家计算&nbsp;&nbsp;<br/>再 AllToAll 回传&nbsp;&nbsp;"] --> T3["来源 rank 恢复槽位并加权&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按原生通信策略选分派路径&nbsp;&nbsp;"] --> I2["本地专家计算并按路径组合&nbsp;&nbsp;<br/>AllGather 路径可先做本地加权&nbsp;&nbsp;"] --> I3["按通信路径归并跨 rank 的结果&nbsp;&nbsp;"]
    end
    B["<b>累加分叉点</b>&nbsp;&nbsp;<br/>本地加权后浮点归并与回收后统一加权&nbsp;&nbsp;<br/>会改变浮点加法次序&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[Top32 多流配置与实测](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

<a name="sec-4-4"></a>

### 4.4 训练端的空专家分片

一个 rank 可以收到零个本地专家 token，同时又要回收自己发给其他 rank 的非空结果。1127 训练用本地接收量一次决定整轮是否走融合路径，后一段非空合并也可能退回 eager，改变加权舍入。推理侧对应的比较点是同一 token 回收后的槽值。

- **训练侧修改点**　FSDPTurbo 分派器让排列、逆排列按**各自的索引**判空。非空分支沿用基线训练的 TorchNPU 融合算子 `npu_moe_token_permute` 和 `npu_moe_token_unpermute`。这样即使本地专家接收为空，发出的 token 仍能用原有融合算子完成非空回收。
- **推理侧修改点**　无修改。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 4.4 训练端的空专家分片
    accDescr: 左侧为基线训练，右侧为基线推理。训练执行分叉点。本地接收为空时，回传仍可能非空。基线会让该回传同时回退到 eager。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["查看本 rank 收到的专家 token 数&nbsp;&nbsp;"] --> T2["若为零，统一关闭 fused 路径&nbsp;&nbsp;"] --> T3["回传阶段也沿用同一个开关&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按原生通信策略分派&nbsp;&nbsp;"] --> I2["各 rank 计算本地专家输出&nbsp;&nbsp;"] --> I3["由原生通信路径合并结果&nbsp;&nbsp;"]
    end
    B["<b>训练执行分叉点</b>&nbsp;&nbsp;<br/>本地接收为空时，回传仍可能非空&nbsp;&nbsp;<br/>基线会让该回传同时回退到 eager&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[历史反例复核说明](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

<details>
<summary>第 4 章源码索引</summary>

- **4.1**　[vllm-ascend · fused_topk_router.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/fused_moe/router/fused_topk_router.py) · [FSDPTurbo · layers.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/layers.py) · [vllm-ascend · model.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/model.py)
- **4.2**　[vllm-ascend · activation.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/activation.py) · [FSDPTurbo · layers.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/layers.py) · [vllm-ascend · fused_moe.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/fused_moe/fused_moe.py) · [训练融合算子的 CANN 来源](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/clipped_swiglu.py#L30) · [训练非融合截断与 SwiGLU](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/activation.py#L24) · [A5 的 TorchNPU SwiGLU 分派](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/device/device_op.py#L1538) · [训练分组矩阵乘入口](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/grouped_matmul.py#L46)
- **4.3**　[vllm-ascend · dsv41_graph_moe.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_graph_moe.py) · [FSDPTurbo · dispatcher.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/distributed/expert_parallel/dispatcher.py) · [1127 已有的 TorchNPU 加权逆排列](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/936583ced05ab3e00aa5790054546215d9c838af/fsdp_turbo/ops/npu/permute.py#L66)
- **4.4**　[FSDPTurbo · dispatcher.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/distributed/expert_parallel/dispatcher.py)

</details>

## 5. Engram

Engram 根据相邻 token 组成的短序列（N-gram）查表，再把查表结果投影成 key 与 value。模型用当前隐藏状态和 key 计算一个 **0 到 1 的门值**，决定将多少 value 加回残差。本章比较的是门值计算。它发生在查表之后，因此即使两侧取回完全相同的条目，输出也可能不同。

<details>
<summary>1127 基线总览 · 启用 Engram 时的门控</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 启用 Engram 时的门控
    accDescr: 左侧为基线训练，右侧为基线推理。基线分叉点。归约路径和符号判断可能影响门控。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按 N-gram 查表并投影 key / value&nbsp;&nbsp;"] --> T2["乘积和 RMS 缩放得到 dot&nbsp;&nbsp;"] --> T3["用 dot 小于 0 选择符号并计算门值&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["对应层查表并投影 key / value&nbsp;&nbsp;"] --> I2["Tensor.sum 完成末轴归约&nbsp;&nbsp;"] --> I3["用 signbit 选择符号并计算门值&nbsp;&nbsp;"]
    end
    B["<b>基线分叉点</b>&nbsp;&nbsp;<br/>归约路径和符号判断可能影响门控&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-5-1"></a>

### 5.1 第 1、14 层门控

全专家检查点在层索引 1、14 启用 Engram。训练对 FP32 逐通道乘积做末轴求和，并用 `dot < 0` 选符号。推理的 `Tensor.sum` 可能被 BI 替换，又用 `torch.signbit` 选符号。例如，`−0.0 < 0` 为假，`signbit(−0.0)` 为真。

- **训练侧修改点**　无修改。
- **推理侧修改点**　vLLM Ascend 的训练式门控直接调用 **PyTorch ATen 已有的 `aten.sum.dim_IntList`** 做末轴归约，绕开推理进程对 Python `Tensor.sum` 的 BI 替换。其余步骤由 PyTorch 现有算子组成，依次做 RMS 缩放，对 `abs(dot)` 设下限后开方，用 `dot < 0` 决定正负，再用 `sigmoid` 算门值。无效 token 的门值清零。这项适用于未旋转 BF16 的对应层，Top32 配方未启用 Engram。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 5.1 第 1、14 层门控
    accDescr: 左侧为基线训练，右侧为基线推理。门控分叉点。推理的 Tensor.sum 可被 BI 接管。signbit 与小于零的判断语义有差别。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["N-gram 查表并投影 key / value&nbsp;&nbsp;"] --> T2["FP32 逐通道乘积、末轴求和与 RMS 缩放&nbsp;&nbsp;"] --> T3["用 dot 小于 0 决定幅度符号&nbsp;&nbsp;<br/>sigmoid 门控后加回残差&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["启用 Engram 的层查表并投影&nbsp;&nbsp;"] --> I2["FP32 逐通道乘积与 Tensor.sum&nbsp;&nbsp;<br/>按原生路径缩放&nbsp;&nbsp;"] --> I3["用 signbit 决定幅度符号&nbsp;&nbsp;<br/>sigmoid 门控后加回残差&nbsp;&nbsp;"]
    end
    B["<b>门控分叉点</b>&nbsp;&nbsp;<br/>推理的 Tensor.sum 可被 BI 接管&nbsp;&nbsp;<br/>signbit 与小于零的判断语义有差别&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[全量模型报告](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

<details>
<summary>第 5 章源码索引</summary>

- **5.1**　[vllm-ascend · common.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/engram/common.py) · [原生 BI 对 Tensor.sum 的替换](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/batch_invariant.py#L159)

</details>

## 6. 输出、采样与评分

LM Head 把每个位置的隐藏向量投影为词表上的一行 **logits**，即归一化前的分数。rollout 从中采样一枚 token，Actor 重放时给同一枚 token 打分。它的 **logprob** 是该词的 logit 减去整行的 `logsumexp`（对所有有效词的指数求和，再取对数）。所以只核对所选词的 logit 还不够，参与分母的词、求和方式和这枚词对应的历史也必须相同。

<details>
<summary>1127 基线总览 · 原生采样与评分</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 原生采样与评分
    accDescr: 左侧为基线训练，右侧为基线推理。基线分叉点。采样、词表归一化和评分后端分别核对。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["用实际回答构造下一词标签&nbsp;&nbsp;"] --> T2["用 Actor LM Head 生成 logits&nbsp;&nbsp;"] --> T3["原生训练评分后计算 loss&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["用推理 LM Head 生成 logits&nbsp;&nbsp;"] --> I2["采样器选中回答 token&nbsp;&nbsp;"] --> I3["V2 记录已选 token 的分数&nbsp;&nbsp;"]
    end
    B["<b>基线分叉点</b>&nbsp;&nbsp;<br/>采样、词表归一化和评分后端分别核对&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-6-1"></a>

### 6.1 有效输出词表

图片占位 ID `129264` 在输入中标记图像。1127 推理的 `compute_logits` 直接返回语言头输出。只要两端让不同的词表项进入 softmax 分母，即使选中同一个文本词、该词的 logit 也相同，得到的 logprob 仍会不同。

- **训练侧修改点**　显式以 BF16 计算 LM Head，按同一有效词表评分。算熵时令被屏蔽项的贡献为零，避免 `0 × (−∞)` 产生 NaN。
- **推理侧修改点**　vLLM Ascend 修改模型已有的 `compute_logits` 方法，用 PyTorch 张量赋值将 `129264` 对应的 logit 置为 `−∞`。采样和评分继续使用原有实现，但它们读到的有效词表已经一致。

**分母为什么重要？** 假设词表只有 A、B 和图片占位三个词，三个 logit 都是 0。若占位词参与归一化，A 的概率是 1/3。屏蔽占位词后是 1/2。即使始终选择 A，两侧的 logprob 也会不同。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 6.1 有效输出词表
    accDescr: 左侧为基线训练，右侧为基线推理。词表检查。原生推理 LM Head 未显式屏蔽图像占位 ID。应检查两侧归一化分母中的词表项。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["Actor LM Head 生成词表 logits&nbsp;&nbsp;"] --> T2["送入原生训练评分路径&nbsp;&nbsp;"] --> T3["计算回答 token 的 logprob 与熵&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["推理 LM Head 生成词表 logits&nbsp;&nbsp;"] --> I2["compute_logits 直接返回 logits&nbsp;&nbsp;"] --> I3["采样器使用其有效词表归一化&nbsp;&nbsp;"]
    end
    B["<b>词表检查</b>&nbsp;&nbsp;<br/>原生推理 LM Head 未显式屏蔽图像占位 ID&nbsp;&nbsp;<br/>应检查两侧归一化分母中的词表项&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-6-2"></a>

### 6.2 采样轨迹与固定历史重放

rollout 每抽出一个 token，就把它追加到下一步历史。训练在基线就按 rollout 实际返回的 ID 重放。基线按默认采样接口生成，换批后若第一次抽到的 token 就不同，后续同一序号下的两份分数已经以不同历史为条件。

- **训练侧修改点**　无修改。
- **推理侧修改点**　在 verl 的 agent loop 新增 `_trajectory_sampling_seed`，由基础种子、RL 步和请求优先级为每条逻辑请求生成种子，再交给原有采样器。按实际生成的 ID 和原始分数记录轨迹，使同一策略版本、同一回答历史能够逐位置复核。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 6.2 采样轨迹与固定历史重放
    accDescr: 左侧为基线训练，右侧为基线推理。轨迹分叉点。基线自然生成用默认随机采样接口。首次采样分叉后，后续历史随之不同。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["接收 rollout 实际返回的回答 ID&nbsp;&nbsp;"] --> T2["用实际回答重建训练序列&nbsp;&nbsp;"] --> T3["按回答位置计算分数&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按原生采样接口生成&nbsp;&nbsp;"] --> I2["把实际采到的 token 追加到历史&nbsp;&nbsp;"] --> I3["回传回答 ID 及可用的分数&nbsp;&nbsp;"]
    end
    B["<b>轨迹分叉点</b>&nbsp;&nbsp;<br/>基线自然生成用默认随机采样接口&nbsp;&nbsp;<br/>首次采样分叉后，后续历史随之不同&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-6-3"></a>

### 6.3 Actor 的已选 token 评分与反向

训练用 verl 已有的 `logprobs_from_logits` 选择交叉熵等评分后端，推理的 vLLM V2 用 `compute_token_logprobs` 给采样 ID 打分。给两边相同的 logits 和标签，词表归约顺序仍可能让输出相差一个 FP32 末位。

- **训练侧修改点**　verl 新增 `_V2SelectedLogProbs`，这是一个 PyTorch `autograd.Function`。前向用 Actor 自己的 logits 和 INT64 标签直接调用 vLLM Ascend 已有的 `compute_token_logprobs`，其底层是 1127 就存在的 Triton 内核 `_topk_log_softmax_kernel`，每行返回一个 FP32 分数。反向由此次适配补上，在 FP32 中用 PyTorch 的 `softmax` 计算 `one_hot(label) − softmax(logits)`，乘上游梯度并转回 logits 的 dtype。
- **推理侧修改点**　无修改。

[1127 的 V2 Triton 评分内核](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/worker/v2/sample/logprob.py#L29) · [新增的一阶反向](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/dsv41_logprob.py#L15)

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 6.3 Actor 的已选 token 评分与反向
    accDescr: 左侧为基线训练，右侧为基线推理。评分位差来源。训练评分后端与 V2 评分实现独立。给定同一 logits，归约仍可能有位差。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["用 Actor 自身 logits 和下一词标签&nbsp;&nbsp;"] --> T2["原生 logprobs_from_logits 选适用后端&nbsp;&nbsp;"] --> T3["沿该训练评分路径反向&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["用推理自身 logits 和实际采样 ID&nbsp;&nbsp;"] --> I2["vLLM V2 计算已选 token 的 logprob&nbsp;&nbsp;"] --> I3["随实际回答回传分数&nbsp;&nbsp;"]
    end
    B["<b>评分位差来源</b>&nbsp;&nbsp;<br/>训练评分后端与 V2 评分实现独立&nbsp;&nbsp;<br/>给定同一 logits，归约仍可能有位差&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-6-4"></a>

### 6.4 CP 本地评分

1127 的 RL 配方在 LM Head **之前** AllGather 各 CP 段的隐藏状态，然后为整条序列生成词表 logits。rollout 按每个生成位置记录一个已选分数。既然每个位置的评分只依赖该行 logits 和目标 ID，训练可以把通信放到评分之后。

- **训练侧修改点**　全局先移位生成下一词标签，再切 CP 段，各 rank 本地计算 LM Head，调用本次在 verl 新增的 `cp_selected_log_probs`，复用 6.3 的评分。例如，位置 127 的 logits 要给位置 128 的 token 打分，即使两个位置属于不同 rank。最后用 PyTorch Distributed 已有的 `all_gather_tensor_autograd` 按序汇集，保留反向传播。每个位置的通信量从一个隐藏向量降为一个 FP32 分数。
- **推理侧修改点**　无修改。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 6.4 CP 本地评分
    accDescr: 左侧为基线训练，右侧为基线推理。通信和位置检查。基线汇集的是隐藏状态。与 rollout 比较时按回答位置配对。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["CP rank 计算本段隐藏状态&nbsp;&nbsp;"] --> T2["1127 RL 配方先汇集各段隐藏状态&nbsp;&nbsp;"] --> T3["在完整序列跑 LM Head&nbsp;&nbsp;<br/>再按下一词标签评分&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["生成时按请求中的当前位置评分&nbsp;&nbsp;"] --> I2["按回答顺序回传已选 token 分数&nbsp;&nbsp;"]
    end
    B["<b>通信和位置检查</b>&nbsp;&nbsp;<br/>基线汇集的是隐藏状态&nbsp;&nbsp;<br/>与 rollout 比较时按回答位置配对&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-6-5"></a>

### 6.5 真实 loss 入口的零位差验收

rollout 在生成时保存分数，当前 Actor 在带梯度的前向中另算一份。`bypass_mode=True` 时，verl 直接把 `rollout_log_probs` 赋给 `old_log_probs`。这两个字段即使逐位相同，也无法说明当前 Actor 算出了什么。

- **训练侧修改点**　verl 新增 `audit_train_rollout_logprobs`，在实际 loss 入口取**当前带梯度前向**的 Actor 分数。按策略版本和回答 ID 与 rollout 配对，筛出回答掩码内的有效位置，用 PyTorch 的 `torch.isfinite` 查有限值，再以 `view(torch.int32)` 读取原始位型进行比较。验收覆盖实际更新和同步后的下一轮。
- **推理侧修改点**　无修改。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 6.5 原生 loss 路径与评分字段
    accDescr: 左侧为基线训练，右侧为基线推理。验收易混点。bypass 可用 rollout 分数填入旧策略字段。当前 Actor 分数来自独立前向。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["实际训练前向得到当前 Actor 分数&nbsp;&nbsp;"] --> T2["PPO 使用当前分数和旧策略分数&nbsp;&nbsp;<br/>用回答掩码计算 loss&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["生成实际回答并得到 rollout 分数&nbsp;&nbsp;"] --> I2["按配置把这些分数交给训练框架&nbsp;&nbsp;"]
    end
    B["<b>验收易混点</b>&nbsp;&nbsp;<br/>bypass 可用 rollout 分数填入旧策略字段&nbsp;&nbsp;<br/>当前 Actor 分数来自独立前向&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[最新 Top32 的验收口径和结果](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md) · [全专家验收方法的历史记录](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

<details>
<summary>第 6 章源码索引</summary>

- **6.1**　[vllm-ascend · vl_model.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vl_model.py) · [verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py)
- **6.2**　[verl · agent_loop.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/experimental/agent_loop/agent_loop.py)
- **6.3**　[verl · dsv41_logprob.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/dsv41_logprob.py)
- **6.4**　[verl · dsv41_logprob.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/dsv41_logprob.py) · [FSDPTurbo · model.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/model.py)
- **6.5**　[verl · losses.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/utils/losses.py) · [verl · train_rollout_consistency.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/debug/train_rollout_consistency.py) · [verl · rollout_corr_helper.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/trainer/ppo/rollout_corr_helper.py)

</details>

## 7. 跨模块与 RL 运行时

同一批设备先运行 rollout，再运行 Actor。Actor 更新一次权重，就产生一个新的策略版本，下一轮 rollout 需要先接收到这份权重。核对时要区分两类问题。确定性和权重同步决定两侧能否复现同一版本的分数，休眠、主存卸载和重算决定这一轮需要多少内存和时间。

<details>
<summary>1127 基线总览 · 共卡休眠、更新和权重同步</summary>

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 共卡休眠、更新和权重同步
    accDescr: 左侧为基线训练，右侧为基线推理。基线阶段边界。分别记录休眠备份、训练更新与权重恢复。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["在共置设备接续 Actor 更新&nbsp;&nbsp;"] --> T2["清理训练侧设备缓存&nbsp;&nbsp;"] --> T3["导出下一版参数并交给 rollout&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["生成结束后休眠并释放分配&nbsp;&nbsp;"] --> I2["恢复权重区并装载新参数&nbsp;&nbsp;"] --> I3["恢复 KV 区后继续 rollout&nbsp;&nbsp;"]
    end
    B["<b>基线阶段边界</b>&nbsp;&nbsp;<br/>分别记录休眠备份、训练更新与权重恢复&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

</details>

<a name="sec-7-1"></a>

### 7.1 通用 BI 注册与确定性等级

矩阵乘、Attention 和归约可能随批形状更换内核。1127 的 rollout 已注册 BI 算子，参考 A5 运行的设备确定性等级为 0。仅看启动脚本是否打开 BI，无法判断训练和推理 worker 实际用了哪个设备分支。

- **训练侧修改点**　verl 新增 `enable_level3`。它调用 TorchNPU 提供的 `torch_npu.npu.set_deterministic_level(3)` 设置设备等级，再读回核验。
- **推理侧修改点**　verl 新增 `Level3NPUWorker` 接入同一设置。vLLM Ascend 的 BI 注册在 1127 已有：条件命中时，矩阵乘和 FIA 使用 `batch_invariant_ops` 的 Ascend C 实现，部分算子另有 Triton 路径。本次使 BI 初始化保留已设置的等级 3。同一进程重复执行结果稳定和两个框架彼此逐位相同是两项检验，后者还需要逐项对齐前面各章的算术。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.1 通用 BI 注册与确定性等级
    accDescr: 左侧为基线训练，右侧为基线推理。执行配置检查。核对两边的算子入口和设备确定性设置。批分组、形状或图模式可影响路径。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["按原生 Actor 配方装载模型&nbsp;&nbsp;"] --> T2["训练算子按当前配置和 shape 执行&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["按基线 worker 配方启动&nbsp;&nbsp;"] --> I2["原生 BI 注册按配置生效&nbsp;&nbsp;<br/>参考 A5 运行的确定性等级为 0&nbsp;&nbsp;"]
    end
    B["<b>执行配置检查</b>&nbsp;&nbsp;<br/>核对两边的算子入口和设备确定性设置&nbsp;&nbsp;<br/>批分组、形状或图模式可影响路径&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-7-2"></a>

### 7.2 全量专家按归属加载

训练和推理都按全局专家 ID 定位本 rank 负责的权重。1127 A5 训练配方已经用 meta 建模并直读本地分片，推理按 EP 映射加载本地专家。需要解决的是分片前临时权重的主存峰值，以及不同 dtype 参数在分片时的精度归属。

- **训练侧修改点**　FSDPTurbo 和 verl 的模型加载逻辑延迟物化专家投影。PyTorch 的 `meta` 设备只保存形状和 dtype，实际存储可等到知道本 rank 的专家归属后再分配。使用完整检查点时可跳过临时初始化。按 EP 归属加载权重，按子模块划分 FSDP 边界，保留混合 dtype 参数的精度。
- **推理侧修改点**　无修改。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.2 全量专家按归属加载
    accDescr: 左侧为基线训练，右侧为基线推理。加载边界。训练与推理各自解析专家位置。核对专家归属及初始化主存峰值。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["在 meta 设备构建待分片模型&nbsp;&nbsp;"] --> T2["A5 基线配方各 rank 直读本地切片&nbsp;&nbsp;<br/>代码也支持从 rank 0 广播&nbsp;&nbsp;"] --> T3["物化本 rank 持有的专家权重&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["从检查点加载推理模型&nbsp;&nbsp;"] --> I2["按 EP 映射保留本地专家权重&nbsp;&nbsp;"] --> I3["由对应的 worker 执行专家计算&nbsp;&nbsp;"]
    end
    B["<b>加载边界</b>&nbsp;&nbsp;<br/>训练与推理各自解析专家位置&nbsp;&nbsp;<br/>核对专家归属及初始化主存峰值&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-7-3"></a>

### 7.3 策略更新与敏感权重同步

1127 配方已经按全局专家 ID 导出本地专家，rollout 唤醒权重区并接收。第一次前向对齐后，下一轮还要核对专家分片是否发往正确的 rank，以及 FP32 参数是否在导出时提前转成 BF16。两者都会让下一轮推理使用不同于 Actor 的权重。

- **训练侧修改点**　按已有的全局专家归属导出，保留 mHC、router、sink 等敏感参数的 FP32 精度。verl 在共卡唤醒权重区的前后调用 PyTorch Distributed 已有的 `torch.distributed.barrier`。参与同步的 rank 都到达后才能继续，避免设备内存交接的先后顺序因 rank 而异。
- **推理侧修改点**　按节点和本地 DP/EP 拓扑定位接收 worker。可在权重加载后按 worker 核对敏感参数的 dtype 和哈希，再用新策略生成下一轮回答。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.3 策略更新与敏感权重同步
    accDescr: 左侧为基线训练，右侧为基线推理。同步检查。比较发送与接收的专家 ID、参数 dtype。以及实际生效的策略版本。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["Actor 更新后调用权重导出&nbsp;&nbsp;"] --> T2["基线配方按全局专家 ID 导出本地专家&nbsp;&nbsp;"] --> T3["将参数交给 rollout 权重更新&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["唤醒推理权重区&nbsp;&nbsp;"] --> I2["收取参数并加载到本地分片&nbsp;&nbsp;"] --> I3["下一轮用加载后的权重生成&nbsp;&nbsp;"]
    end
    B["<b>同步检查</b>&nbsp;&nbsp;<br/>比较发送与接收的专家 ID、参数 dtype&nbsp;&nbsp;<br/>以及实际生效的策略版本&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[权重同步验收](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

<a name="sec-7-4"></a>

### 7.4 推理休眠与显存复用

推理完成生成后需备份并释放设备内存，Actor 才能更新。更新结束后，推理先恢复权重区、接收参数，再恢复 KV 区。生成结束至设备交还之间的时间会拉长整步，也可能被计入较宽的 rollout 计时区间。

- **训练侧修改点**　无修改。
- **推理侧修改点**　用 `VLLM_ASCEND_SLEEP_PIN_MEMORY` 选择普通或锁页主机备份并兼容旧开关。`sleep` / `wake_up` 是 vLLM Ascend 分配器的方法。底层搬运沿用 1127 已调用的 **CANN AscendCL 运行时 API `acl.rt.memcpy`**，此次按实际字节数传参并检查返回值。比较耗时时单列生成、休眠、Actor 更新和权重同步。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.4 推理休眠与显存复用
    accDescr: 左侧为基线训练，右侧为基线推理。阶段边界。休眠、数据搬运与权重恢复有各自耗时。应与逐 token 解码分别计时。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["rollout 释放设备内存后执行 Actor 更新&nbsp;&nbsp;"] --> T2["清理训练缓存，准备同步权重&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["生成结束后进入 CaMem 休眠&nbsp;&nbsp;"] --> I2["按配置备份和释放设备内存&nbsp;&nbsp;"] --> I3["唤醒权重区、接收更新，再恢复 KV&nbsp;&nbsp;"]
    end
    B["<b>阶段边界</b>&nbsp;&nbsp;<br/>休眠、数据搬运与权重恢复有各自耗时&nbsp;&nbsp;<br/>应与逐 token 解码分别计时&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

<a name="sec-7-5"></a>

### 7.5 Actor 主机内存策略

训练会卸载和取回梯度、参数或优化器状态。推理主要在休眠与唤醒时搬运主机备份。两侧对主存的访问集中在不同阶段，观察整步耗时无法单独归因于 Actor。

- **训练侧修改点**　verl 的 Actor 可通过 `VERL_DSV41_DISABLE_ACTOR_THP` 调用 Linux `prctl`，在本进程关闭透明大页并读回状态。FSDPTurbo 可按分片大小限制梯度卸载时的锁页内存。比较收益时固定题批、步号、CP 评分和重算配置，观察 Actor 更新耗时。
- **推理侧修改点**　无修改。

透明大页改变 Linux 管理主机内存页的粒度。锁页内存则避免相关主机页被换出，便于设备传输。前者是进程级策略，后者约束卸载缓冲区，两处改动分别位于 verl 和 FSDPTurbo。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.5 Actor 主机内存策略
    accDescr: 左侧为基线训练，右侧为基线推理。主存行为检查。Actor 卸载和 rollout 备份属于不同阶段。分别观察主存占用与搬运耗时。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["Actor 按配方卸载参数与优化器状态&nbsp;&nbsp;"] --> T2["使用原生 FSDP 的主存和锁页配置&nbsp;&nbsp;"] --> T3["进入更新阶段取回所需数据&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["CaMem 按旧环境开关选择备份内存&nbsp;&nbsp;"] --> I2["在休眠和唤醒时搬运备份&nbsp;&nbsp;"] --> I3["用恢复后的设备分配继续生成&nbsp;&nbsp;"]
    end
    B["<b>主存行为检查</b>&nbsp;&nbsp;<br/>Actor 卸载和 rollout 备份属于不同阶段&nbsp;&nbsp;<br/>分别观察主存占用与搬运耗时&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[运行时性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

<a name="sec-7-6"></a>

### 7.6 激活重算的配置边界

1127 和最终 Top32 配方都在训练反向重算各层的 FFN 和 Attention。推理只做前向，用分页 KV 复用历史。重算时需要恢复训练前向用过的共享 Attention 状态，否则同一层可能在不同状态下再算一次。

- **训练侧修改点**　verl 在接入 FSDPTurbo 时，为相关层设置 `_recompute_shared_state`，关联该次前向使用的跨层 KV / 索引状态。这项改动是 Actor 的重算状态管理，Attention 和 FFN 继续按已有计划重算。比较这两版 Top32 性能时，两版均开启重算。
- **推理侧修改点**　无修改。

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 7.6 激活重算的配置边界
    accDescr: 左侧为基线训练，右侧为基线推理。执行范围。训练重算影响更新用时和峰值显存。推理耗时受 KV 缓存读写影响。
    subgraph TRAIN["训练侧"]
        direction TB
        T1["1127 Top32 前向按配方启用重算&nbsp;&nbsp;"] --> T2["按计划在反向重算 FFN 和 Attention&nbsp;&nbsp;"] --> T3["用重算结果完成反向与更新&nbsp;&nbsp;"]
    end
    subgraph INFER["推理侧"]
        direction TB
        I1["rollout 前向逐 token 生成&nbsp;&nbsp;"] --> I2["把历史 KV 存入分页缓存&nbsp;&nbsp;"] --> I3["随后的 decode 读取已缓存历史&nbsp;&nbsp;"]
    end
    B["<b>执行范围</b>&nbsp;&nbsp;<br/>训练重算影响更新用时和峰值显存&nbsp;&nbsp;<br/>推理耗时受 KV 缓存读写影响&nbsp;&nbsp;"]:::check
    TRAIN -.-> B
    INFER -.-> B
    class T1,T2,T3 trainStep
    class I1,I2,I3 inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

[历史重算及显存对照](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

<details>
<summary>第 7 章源码索引</summary>

- **7.1**　[vllm-ascend · batch_invariant.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/batch_invariant.py) · [verl · dsv41_determinism.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/dsv41_determinism.py) · [verl · dsv41_worker.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/rollout/vllm_rollout/dsv41_worker.py)
- **7.2**　[verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [FSDPTurbo · layers.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/layers.py)
- **7.3**　[verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [verl · utils.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/rollout/vllm_rollout/utils.py) · [verl · dsv41_weight_precision_audit.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/rollout/vllm_rollout/dsv41_weight_precision_audit.py) · [权重唤醒时的 rank 屏障](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine_workers.py#L792)
- **7.4**　[vllm-ascend · camem.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/device_allocator/camem.py) · [1127 的 AscendCL 拷贝入口](https://gitcode.com/EliasKaslan/vllm-ascend/blob/86d4567dfa373c8bb8781737cceec29f1d4d5d05/vllm_ascend/device_allocator/camem.py#L27)
- **7.5**　[FSDPTurbo · param_group.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/distributed/fine_grained_fully_shard/param_group.py) · [verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py)
- **7.6**　[verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [verl · run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/examples/grpo_trainer/run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh)

</details>

## 8. 复核与消融

从 loss 入口看到位差时，可以沿数据流找出**第一个不同的中间值**。下面的顺序适合固定同一条图文历史做逐项核对。

**1127 基线的数值复核与计时**

```mermaid
---
config:
  flowchart:
    nodeSpacing: 26
    wrappingWidth: 282
    rankSpacing: 23
  themeVariables:
    fontFamily: "system-ui, sans-serif"
    fontSize: 16px
    clusterBkg: "transparent"
    clusterBorder: "#8996a3"
---
flowchart TB
    accTitle: 1127 基线 · 原生路径复核与计时
    accDescr: 同一套 1127 基线下，数值检查固定输入和回答历史，性能检查按原生整步阶段计时。
    A["锁定 1127 代码、配方与初始权重&nbsp;&nbsp;"]
    A --> D{"基线检查项"}
    D -->|数值| I["固定图文输入和回答历史&nbsp;&nbsp;"]:::trainStep
    I --> K["按位置检查旋转、KV 与选行&nbsp;&nbsp;"]:::trainStep
    K --> M["核对专家结果和两侧原生评分&nbsp;&nbsp;"]:::trainStep
    D -->|性能| P["固定设备、批量和输入输出长度&nbsp;&nbsp;"]:::inferStep
    P --> R["记录 rollout、Actor 和权重同步&nbsp;&nbsp;"]:::inferStep
    R --> T["单列首步，汇总暖步整步耗时&nbsp;&nbsp;"]:::inferStep
    classDef trainStep fill:#eaf2ff,stroke:#5390cc,color:#142843
    classDef inferStep fill:#e8f5ef,stroke:#529174,color:#163a2a
    classDef check fill:#fff4d9,stroke:#b57b25,color:#432e0c
```

1. **先核对比较对象。** 策略版本、原图、展开后的输入 ID、回答起点与回答 ID 都一致，才比较该 token 的分数。
2. **定位第一处 Attention 差异。** 依次比 RoPE 后的 Q/K、写入槽的 KV、索引器选出的行号、主 Attention 输出。行号已经不同，就先查索引器。
3. **定位第一处残差或专家差异。** 比 mHC 的 pre / post。MoE 依次比六个 ID、路由权重、未加权槽值和最终加权结果。
4. **核对评分和下一轮策略。** 对同一行 logits 比较有效词表和已选 token 的 logprob，再到实际 loss 入口核对有效位。至少覆盖一次权重同步后的下一轮生成。

### Top32 的端到端耗时

四卡，固定 1,024 输入、512 输出。下表为第 2–4 步均值，单位为秒。

| 耗时 | 1127 基线 | `1201_1` 完整对齐版 | 最终优化版 |
| --- | ---: | ---: | ---: |
| Rollout | 13.45 | 22.42 | 20.71 |
| 整个 RL 步 | 132.31 | 159.65 | 146.42 |

最终版相对 `1201_1` 的 Rollout 缩短 **1.71 秒/步**。这是共享专家多流和 mHC 小批优化合用的结果。单模块消融以 1127 为共同起点。已对齐实现上的单项加速则在同一版本切换开关。涉及 KV 和索引器时，应同时记录缓存 dtype、布局和实际命中的算子。[十组消融和优化实测](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

真实 RL 的整步、Rollout、Actor、权重同步分别按各自的墙钟边界计时。需要区分 decode 和休眠开销时，再拆出 `sleep` 时间。[历史性能复盘](DeepSeek%20V4.1%20Flash%20性能优化.md) · [适配时间线](训推一致性实践-适配时间线.md)
