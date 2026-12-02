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

先对齐图像占了哪些 token 位置，再比同一批 patch 的视觉特征。这两处的对齐方向不同。线性投影以训练为准，冻结 Attention 以推理为准。

<a name="sec-1-1"></a>

### 1.1 图文前缀与回答起点

训练在 Actor 前展开图像占位，推理把每张图只占一个位置的紧凑提示交给 vLLM 展开。通用取图入口可能提前缩放原图。一旦两端的网格相差一行，图像 token 的数量和回答起点都会改变。

- **训练侧修改点**　用同一模板文本和原图调用 `prepare_training_prompt`，由 `prepare_vl_inputs` 生成展开的 token 和未填充的图像位置，再拼上实际回答 ID。
- **推理侧修改点**　rollout 改收原始 RGB，`process_multi_modal_info` 只解码，缩放交给 V4.1 processor。vLLM 沿用 `PromptReplacement` 按网格展开紧凑提示。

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
- **推理侧修改点**　在启用训练式视觉投影的 NPU 路径，`DeepseekV41VisionLinear` 显式调用 `torch_npu.npu_linear`。该入口覆盖 patch、QKV、Attention 输出、视觉 MLP 及到语言主干的对应线性投影。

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

- **训练侧修改点**　仅在无需梯度的冻结视觉前向，把单图 Q/K/V 从 `[1, S, N, D]` 整理为 `[S, N, D]`，传入真实长度 `S`，调用 `npu_fused_infer_attention_score_batch_invariant`。输出再恢复 batch 维，图内 token 仍双向可见。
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

- **1.1**　[verl · deepseek_v41_vl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/utils/tokenizer/deepseek_v41_vl.py) · vLLM Core · `vllm/models/deepseek_v41/common/mm_preprocess.py` · [verl · single_turn_agent_loop.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/experimental/agent_loop/single_turn_agent_loop.py)
- **1.2**　[vllm-ascend · vision.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vision.py)
- **1.3**　[FSDPTurbo · vision_flash_attention.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/vision_flash_attention.py) · [vllm-ascend · vision.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/vision.py)

</details>

## 2. Attention

顺着一次 decode 看，先用位置旋转 Q/K，再把新的 KV 写到缓存。索引器用 index K 选历史位置，主 Attention 用这些位置读取主 KV。训练 CP4 还要让本段 Q 看到全局上正确的历史前缀。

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

对同一全局位置，训练按 `(1 / freq) / factor` 计算 YaRN 插值频率，推理按 `1 / (factor × freq)` 计算，再调用 `npu_rotary_mul`。两式在实数上等价，FP32 的中间舍入可能不同。差异一旦写入 K 缓存，后续 decode 会再次读到。

- **训练侧修改点**　无修改。
- **推理侧修改点**　推理按训练顺序在 CPU 建表，从 `torch.polar` 取 FP32 正余弦，以同一全局位置旋转 Q/K 的奇偶元素，最后写回 BF16。满足布局和形状条件时用 Triton 融合旋转，回退实现沿用相同的系数和舍入点。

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
- **推理侧修改点**　保留分页与增量写入，将滑窗 KV、压缩 KV 和索引 K 都改为 BF16。索引器先给出历史行号，主 Attention 再通过 `sparse_flash_mla_metadata` 和 `sparse_flash_mla` 读取 `PA_BBND` 分页 KV。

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

训练在 BF16 索引键上逐头打分，推理通过量化 Lightning Indexer 在打包键上打分、选行。两个候选在 Top-k 边界接近时，分数的末位差可能换掉一行，使主 Attention 直接读取另一段历史。

- **训练侧修改点**　CP 索引器按真实前缀长度为有效 Q 选行，将补齐位置排除在有效评分之外。
- **推理侧修改点**　按训练的打分、可见范围和候选规则实现选行，过程如下。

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

训练按序列位置保存 KV，推理要先把该位置映射为物理页号和页内行。在 A5 大页池的独立 BF16 探针中，`npu_scatter_nd_update_sk` 的单行更新曾落到页首，导致下一次 decode 读到旧值。1127 默认 A5 打包缓存另走扁平槽写入。

- **训练侧修改点**　无修改。
- **推理侧修改点**　对符合条件的连续 BF16 页池，用 `DeviceOperator.scatter_cache` 按绝对行写入。例如每页 128 行时，槽 `[28, 125]` 应写第 `28 × 128 + 125 = 3709` 行。无效槽用 `-1` 跳过。比较写入后的原始位型即可直接验证地址。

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
- **推理侧修改点**　适配布局用 Triton `read_decode_keys_fp32` 一次完成逻辑位置到物理行的映射、BF16 读取和 FP32 转换。回退路径可用 `as_strided` 建行视图，再用 `index_select` 取行。候选缓冲区按模型最大长度和块大小设上界，每步实际可见行仍由请求长度决定。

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

- **训练侧修改点**　沿用本段 Q 和 KV-AllGather，传入真实长度，并在融合算子入口校正压缩坐标与张量布局。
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
- **2.2**　[vllm-ascend · cache_config.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/cache_config.py) · [vllm-ascend · sparse_flash_mla.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/attention/sparse_flash_mla.py) · [vllm-ascend · sparse_flash_mla_tiling.cpp](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/csrc/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp) · [vllm-ascend · mixed_quant_attention.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py)
- **2.3**　[vllm-ascend · dsv41_training_indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_training_indexer.py) · [FSDPTurbo · context_parallel.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py)
- **2.4**　[vllm-ascend · dsa_v41.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/attention/dsa_v41.py)
- **2.5**　[vllm-ascend · dsv41_index_key_read.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/triton/dsv41_index_key_read.py) · [vllm-ascend · dsv41_training_indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_training_indexer.py) · [vllm-ascend · indexer.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/indexer.py)
- **2.6**　[FSDPTurbo · context_parallel.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [FSDPTurbo · sparse_attention.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/ops/npu/sparse_attention.py)

</details>

## 3. mHC

这一章有两个独立变化。第一项统一子层前后的残差混合算术，第二项减少 decode 为满足算子形状要求而补齐的 token 行。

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

- **训练侧修改点**　BI 封装分块执行前向并保存 premix 等中间量。反向调用 `mhc_pre_sinkhorn_premix_backward` 和 `mhc_post_backward`。
- **推理侧修改点**　用训练的 `mhc_pre_sinkhorn_premix` 生成子层输入，再用 `mhc_post` 把输出混回残差。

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
- **推理侧修改点**　以 4 个活跃 token 为例，训练 BI 参考按 128 行分块。`1201_1` 在适配的小批分支使用 **pre 16 行、post 16 行**。最终版在已验证的 A5 BF16、等级 3、隐藏维 5,120、四路 mHC 条件下使用 **pre 4 行、post 16 行**。单块时直接返回有效行，省去 `torch.cat`。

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

把一个 token 从 router 追到输出，可以依次核对选中的专家 ID、路由权重、未加权的专家输出和通信回收后的合并结果。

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

- **训练侧修改点**　保持 FP32 gate 权重，用分段的 `exp`、`log1p` 和 `sqrt` 稳定计算 sqrt-softplus。保留未缩放的入选权重，将路由缩放移到专家回收后。
- **推理侧修改点**　对齐 RMSNorm 输出到 BF16 的舍入及 FP32 gate。常规路由用相同的稳定打分，**加偏置选 ID，从未加偏置的基础分取权重**，再用 `aten.sum.dim_IntList` 按末轴归一化。哈希路由使用独立的选 ID 规则。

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

训练的路由专家先做分组 GEMM，1127 A5 配方再做融合截断 SwiGLU。推理按专家类型走相应的激活入口。即使输入和专家 ID 一样，先转 BF16 再截断，和先在 FP32 截断、激活再写回 BF16，也可能给出不同的专家输出。

- **训练侧修改点**　对齐配方关闭原生融合 clipped SwiGLU。路由专家完成加权回收后再乘路由缩放因子，随后加共享专家输出。
- **推理侧修改点**　在适用的 dense/shared 分支，以 FP32 对 gate 做上限截断、对 up 做双侧截断，执行 SwiGLU 后再转回输入 dtype。设备入口是 `DeviceOperator.clipped_swiglu`，显式截断路径调用 `npu_swiglu`。路由与共享输出按训练的次序合并。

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
- **推理侧修改点**　固定 AllGather 分派，把**未加权的专家输出**送回 token 来源 rank，再统一加权，分三步完成。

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

- **训练侧修改点**　`npu_moe_token_permute` 和 `npu_moe_token_unpermute` 分别按**本次操作的索引**判空。前一段为空可以单独回退，后一段仍有返回值时继续用融合算子加权。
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
- **4.2**　[vllm-ascend · activation.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/activation.py) · [FSDPTurbo · layers.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/models/deepseek/deepseek_v41/layers.py) · [vllm-ascend · fused_moe.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/fused_moe/fused_moe.py)
- **4.3**　[vllm-ascend · dsv41_graph_moe.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/ops/dsv41_graph_moe.py) · [FSDPTurbo · dispatcher.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/distributed/expert_parallel/dispatcher.py)
- **4.4**　[FSDPTurbo · dispatcher.py](https://gitcode.com/EliasKaslan/FSDPTurbo/blob/0eee77ab28bb8bf088dede4fd25a3d25015c1a16/fsdp_turbo/distributed/expert_parallel/dispatcher.py)

</details>

## 5. Engram

这一节针对启用了 Engram 的全专家检查点，比较的是查表表示进入主干之前的门控前向。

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
- **推理侧修改点**　未旋转 BF16 的训练式门控显式调用 `aten.sum.dim_IntList`，按训练顺序做 RMS 缩放，对 `abs(dot)` 设下限后开方，用 `dot < 0` 决定正负，再经 `sigmoid` 得到门值。无效 token 的门值清零。Top32 配方未启用 Engram，这项只能在启用对应层的模型上核对。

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

- **5.1**　[vllm-ascend · common.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/models/deepseek_v41/engram/common.py)

</details>

## 6. 输出、采样与评分

同一个已选 token 在两端能否得到同一个分数，取决于有效词表、实际生成历史、logprob 实现和标签位置。实际 loss 入口是最终验收的取数点。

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
- **推理侧修改点**　在 `compute_logits` 把输入专用的图片占位 ID `129264` 的 logit 置为 `−∞`，随后生成和评分使用同一有效词表。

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
- **推理侧修改点**　按逻辑请求设置采样种子，由基础种子、RL 步和请求优先级派生。按实际生成的 ID 和原始分数记录轨迹，使同一策略版本、同一回答历史能够逐位置复核。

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

训练用 `logprobs_from_logits` 选择交叉熵等评分后端，推理的 vLLM V2 用 `compute_token_logprobs` 给采样 ID 打分。给两边相同的 logits 和标签，词表归约顺序仍可能让输出相差一个 FP32 末位。

- **训练侧修改点**　Actor 用**自己的前向 logits** 和 INT64 下一词标签调用同一个 `compute_token_logprobs`，每行得到一个 FP32 分数。反向在 FP32 算 `one_hot(label) − softmax(logits)`，乘上游梯度，再转回 logits 的 dtype。这样 loss 能沿 Actor 自己的计算图更新参数。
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

- **训练侧修改点**　全局先移位生成下一词标签，再切 CP 段，各 rank 本地计算 LM Head 和 `cp_selected_log_probs`。例如位置 127 的 logits 要给位置 128 的 token 打分，即使两个位置属于不同 rank。最后用可反向的 `all_gather_tensor_autograd` 按序汇集，每个位置的通信量从一个隐藏向量降为一个 FP32 分数。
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

- **训练侧修改点**　在实际 loss 入口取**当前带梯度前向**的 Actor 分数。按策略版本和回答 ID 与 rollout 配对，筛出回答掩码内的有效位置，用 `torch.isfinite` 查有限值，再将 FP32 视为 INT32 逐位比较。验收覆盖实际更新和同步后的下一轮。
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

每个 RL 步都经历 rollout、Actor 更新和权重交接。设备确定性和权重版本影响相同输入能否在两端复现结果。显存和主存策略则影响各阶段需要多长时间。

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

- **训练侧修改点**　验收 Actor 调用 `enable_level3`，通过 `set_deterministic_level(3)` 设置设备等级并读回。
- **推理侧修改点**　使用 `Level3NPUWorker`，并让 BI 初始化保留已设置的等级 3。原有矩阵乘、FIA 和归约注册仍按各自的形状与配置生效。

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

- **训练侧修改点**　延迟物化专家投影，使用完整预训练检查点时可跳过临时初始化。按 EP 归属加载权重，按子模块划分 FSDP 边界，保留混合 dtype 参数的精度。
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

- **训练侧修改点**　按已有的全局专家归属导出，保留 mHC、router、sink 等敏感参数的 FP32 精度。共卡同步在唤醒权重区前后加入 rank 屏障。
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
- **推理侧修改点**　用 `VLLM_ASCEND_SLEEP_PIN_MEMORY` 选择普通或锁页主机备份并兼容旧开关。`sleep` / `wake_up` 按实际字节数调用 `acl.rt.memcpy`、检查返回值。比较耗时时单列生成、休眠、Actor 更新和权重同步。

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

- **训练侧修改点**　Actor 可用 `VERL_DSV41_DISABLE_ACTOR_THP` 在本进程关闭透明大页，并读回状态。FSDPTurbo 可按分片大小限制梯度卸载时的锁页内存。比较收益时固定题批、步号、CP 评分和重算配置，观察 Actor 更新耗时。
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

- **训练侧修改点**　最终 Actor 在启用重算时，为相关层保存 `_recompute_shared_state`，供重算路径使用。比较这两版 Top32 性能时，两版均开启重算。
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
- **7.3**　[verl · fsdp_turbo_dsv41_impl.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [verl · utils.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/rollout/vllm_rollout/utils.py) · [verl · dsv41_weight_precision_audit.py](https://gitcode.com/EliasKaslan/verl/blob/bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc/verl/workers/rollout/vllm_rollout/dsv41_weight_precision_audit.py)
- **7.4**　[vllm-ascend · camem.py](https://gitcode.com/EliasKaslan/vllm-ascend/blob/8d0439a67429e57a87177d63dca4b39dae10abb8/vllm_ascend/device_allocator/camem.py)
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
