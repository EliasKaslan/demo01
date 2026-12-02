# DeepSeek V4.1 Flash 训推一致性改动点梳理

## 概览

本文对照 **1127 原生 A5 基线 → 最新优化分支 `codex/dsv41-1201_1-optimized`**。`1201_1` 是已通过全专家验收的完整对齐版。最新分支在其上增加了 Top32 共享专家多流，以及 mHC 前处理按活跃行启动和单块输出去拼接。文中的算子分派以对应配方实际启用的开关为准。

- **全专家验证使用 `1201_1`。** 40 层、每层 384 个路由专家、每 token 选择 6 个专家。64 张 Ascend 950DT，训练 TP1 / FSDP64 / EP64 / CP4，推理 TP1 / DP64 / EP64。固定 1,024 输入和 2,048 输出，四步真实 RL 的 786,432 个有效 FP32 logprob 位置零位差，并核验了实际参数更新和权重同步。
- **最新优化版在 Top32 完成验证。** 同样固定 1,024 输入和 2,048 输出，四卡四步真实 RL 的 131,072 个有效 FP32 logprob 位置零位差，64 条轨迹和原始分数均与 `1201_1` 逐位相同。性能另用 1,024 输入和 512 输出计时。 [Top32 性能和回归记录](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

**BI** 是批次不变性，同一个请求换批或换顺序时仍得到一致的结果。**PD** 是 prefill 与 decode 的一致性，要求同一段历史整段输入和逐 token 输入时，对应位置的结果一致。**CP** 沿序列切分上下文，**EP** 把专家分到不同设备，**DP** 让多个推理副本处理不同请求。

**1127 基线的共卡 RL 流程**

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

### 对照提交

| 仓库 | 1127 原生 A5 基线 | 最新优化版 |
| --- | --- | --- |
| FSDPTurbo | `936583ced05ab3e00aa5790054546215d9c838af` | `0eee77ab28bb8bf088dede4fd25a3d25015c1a16` |
| verl | `eea0aa6f5df3a1088c2cf85e1004325940041411` | `bd31f36ba5d3dbb3f4a08cc3dedd635fb13637dc` |
| vLLM Ascend | `86d4567dfa373c8bb8781737cceec29f1d4d5d05` | `8d0439a67429e57a87177d63dca4b39dae10abb8` |
| vLLM Core | `fd46ca5adaee11331a4c2f1b74483fef491f03cf` | `fd46ca5adaee11331a4c2f1b74483fef491f03cf` |

### 各模块的对齐方向

「训练对齐推理」表示训练端采用推理侧的算子、dtype 或数值语义。「推理对齐训练」表示反方向。「其它」标注共同约定、单侧修复、优化或验收工作。

| 模块 | 子模块 | 对齐方向 | 改动 |
| --- | --- | --- | --- |
| 视觉与图文输入 | 图文前缀、图像跨度、回答起点 | 其它（两侧统一输入和重放约定） | 保留原图及实际生成 ID，按同一模板和位置语义重建序列。 |
| 视觉与图文输入 | 视觉线性投影 | 推理对齐训练 | 对应 NPU 线性层使用训练侧的算子入口。 |
| 视觉与图文输入 | 冻结视觉 Attention | 训练对齐推理 | 训练的冻结前向复用推理的 BI FIA。 |
| Attention | RoPE、BF16 KV、稀疏索引 | 推理对齐训练 | 统一位置和舍入、历史值与选行规则。 |
| Attention | 单行写槽、分页取键、候选宽度 | 其它（推理正确性修复及性能优化） | 修正物理槽地址，融合取键和 FP32 转换，限制候选列。 |
| Attention | CP4 有效前缀和 BSND | 训练对齐推理的可见范围与融合算子契约 | 沿用 KV-AllGather，按实际长度选行，整理连续视图并保留反向。 |
| mHC | 残差混合算术 | 推理对齐训练 | 推理调用训练式 delayed-premix 和后处理。训练侧补充 BI 分块。 |
| mHC | 小批行数、单块输出 | 其它（推理性能优化） | 前处理按活跃行启动，前后处理跳过单块拼接。 |
| MoE | 路由、激活、跨卡槽位合并 | 两侧对齐到同一数值约定 | 推理复用训练式加权，训练也调整稳定打分、gate 精度和缩放位置。 |
| MoE | 空专家分片、DP 搬运、共享专家 | 其它（训练边界修复及推理性能优化） | 逐操作判空，复用或打包 DP 数据，在 Top32 配方打开共享专家多流。 |
| Engram | 全专家第 1、14 层门控 | 推理对齐训练 | 显式采用训练侧的 FP32 末轴归约与符号规则。 |
| 输出、采样与评分 | 有效词表、LM Head | 双向（推理对齐 Actor 的有效词表，Actor 对齐推理的 BF16 语言头） | 两侧排除输入专用图片占位词，Actor 明确语言头计算 dtype。 |
| 输出、采样与评分 | 采样与重放 | 其它（两侧绑定同一轨迹） | 逐请求设置种子，Actor 按 rollout 实际抽到的回答重放。 |
| 输出、采样与评分 | Actor 已选 token logprob | 训练对齐推理 | 复用 vLLM V2 评分，训练提供解析反向。 |
| 输出、采样与评分 | CP 本地评分、实际 loss 验收 | 其它（训练通信优化及双侧核验） | 只汇集已选分数，在实际 loss 入口比较两份 FP32 位模式。 |
| 跨模块与 RL 运行时 | BI、确定性等级 | 其它（两侧统一执行约束） | 沿用已有 BI，在验收 worker 设置并核对确定性等级 3。 |
| 跨模块与 RL 运行时 | 专家加载、权重同步、休眠和主存 | 其它（分片、策略版本和资源交接） | 按归属加载和同步权重，保存敏感参数精度，按阶段管理显存与主存。 |

全文图示以 1127 原生 A5 基线为准。双栏图左侧是训练，右侧是推理，底部标出基线中的位差来源或检查项。

## 1. 视觉与图文输入

一条图文消息同时提供文本和图片。**模板决定图片占位符放在哪、回答从哪开始。图像 processor 决定像素如何切成 patch、图片需要占多少位置。token 展开把一个占位符替换成这些位置。** rollout 生成时用展开后的图文前缀，Actor 重放时使用同一前缀和 rollout 实际采样的回答。

### 1.1 图文前缀与回答起点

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

图文前缀决定首个回答 token 的位置，也是两侧比较回答 logprob 的起点。

#### 训推不一致原因

1127 的通用取图入口可能提前缩放图片，改变输入 patch，跨过网格边界时还会改变图像 token 的数量。模板的换行或助手前缀有差异时，回答起点也可能偏移。

**修改思路**　两侧复用同一份原图和模板文本，重点核对图像跨度和首个回答位置。

**推理侧修改点**　rollout 接收原始 RGB，由 V4.1 processor 决定图像尺寸。

**训练侧修改点**　数据过滤和取图优先走 V4.1 专用入口。Actor 按实际回答 ID 重放，并保留图像起点、token 类型和回答掩码。

图文输入入口 `verl/utils/tokenizer/deepseek_v41_vl.py` · 推理占位展开 `vllm/models/deepseek_v41/common/mm_preprocess.py` · 训练回放 `verl/experimental/agent_loop/single_turn_agent_loop.py`

### 1.2 视觉线性投影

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

视觉线性投影把图片送入语言主干能够使用的表示。位差如果在 patch 投影阶段就出现，后续的视觉 Attention 会接着处理这份不同的输入。

#### 训推不一致原因

两端可以拿到相同的 BF16 输入和权重，却因为一个走通用 `F.linear`、另一个走显式 NPU 线性入口，经过不同的算子分派和舍入。

**修改思路**　推理视觉线性向训练侧对齐。固定同一份归一化、切块后的 BF16 patches 及 ViT 网格，沿 patch 投影、QKV 投影、Attention 输出投影、视觉 MLP 和到文本空间的投影逐层比较，找到第一个出现位差的线性层。

**推理侧修改点**　命中训练式视觉开关且输入位于 NPU 时，对应线性层显式调用 `torch_npu.npu_linear`。每层仍使用原来的输入、权重和 bias。

**训练侧修改点**　训练视觉线性是数值参考。复核同时取投影前输入和投影后输出，先排除图像尺寸、归一化和 patch 顺序造成的输入差异。

推理视觉实现 `vllm_ascend/models/deepseek_v41/vision.py`

### 1.3 冻结视觉 Attention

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

视觉塔冻结后，图像经过 Attention 的输出仍会进入语言主干。视觉塔虽然无梯度，前向中的末位差仍会传到主干。

#### 训推不一致原因

训练原先使用 `npu_fusion_attention`，对应 FlashAttentionScore，推理侧使用批次不变的融合推理注意力（FIA）。给它们同一份 BF16 Q/K/V 和相同的双向可见范围，内部归约仍可能产生不同结果。

**修改思路**　在冻结视觉分支里，让训练前向使用推理的 BI FIA。图像内仍是完整的双向 Attention。

**推理侧修改点**　使用现有 BI FIA 前向作为参考，比较两端送进算子的 Q/K/V 及真实序列长度。

**训练侧修改点**　单图 Q/K/V 由 `[1, S, N, D]` 整理为 TND，并传入真实序列终点 `S`，再调用 `torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant`。得到结果后恢复 batch 维。这里 TND 的三个维度分别是打包 token、头和头维。这条分支适用于无需梯度的冻结视觉前向。

训练视觉 Attention `fsdp_turbo/ops/npu/vision_flash_attention.py`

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

### 2.1 RoPE 的位置与舍入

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

RoPE 用 token 的位置决定 Q 和 K 的旋转角度。K 旋转完成后会写入缓存，因此一处偏差能被后续多个 decode 步重复读到。

#### 训推不一致原因

同一个 token 可能用了不同的位置编号，同一位置也可能查到末位不同的系数。以 YaRN 插值为例，原生推理的 `1 / (factor * pos_freqs)` 与训练的 `(1 / pos_freqs) / factor` 在实数上等价，FP32 中间舍入顺序却不同。旋转的乘加顺序以及写回 BF16 的时机也会影响结果。

**修改思路**　同时对齐位置索引、频率表和旋转执行。用同一条历史分别走整段 prefill、逐 token decode 和训练 CP 分段，检查它们能否取到相同的位置系数。

**推理侧修改点**　训练式分支按训练的 YaRN 顺序在 CPU 构造复数位置表，从 `torch.polar` 结果取 FP32 正余弦。旋转时用 FP32 计算奇偶元素对，再写回 BF16。decode 按当前 token 的全局位置查表，逆旋转使用相反符号的 `sin`。

**训练侧修改点**　训练 RoPE 提供参考。CP 本地从该分段的全局起点索引位置表，段首继续使用整条文本的编号。

最新配方在满足 BF16、张量布局和形状约束的路径上用 Triton 融合这段旋转，沿用训练式系数和写回舍入点。其他输入回到训练式未融合分支。 [RoPE 公式、融合条件与单项计时](DeepSeek%20V4.1%20Flash%20RoPE%20一致性与性能优化.md)

推理 RoPE `vllm_ascend/ops/rope_dsv4.py`

### 2.2 BF16 主 KV 与索引键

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

这一处涉及两份不同的数据。**主 KV** 是 Attention 真正计算时读取的历史表示。**索引 K** 是较窄的检索键，用来选中待访问的压缩历史位置。

#### 训推不一致原因

A5 原生推理使用带 scale 的 FP8 滑窗 KV，压缩 KV 和索引 K 则采用打包 FP4。读出并反量化后，与训练侧 BF16 历史可能有差异。主 KV 的差异改变 Attention 的计算输入，索引 K 的差异还可能改变读哪些位置。

**修改思路**　把三处历史存储的有效精度与训练对齐，同时保留推理的分页缓存及增量写入。

**推理侧修改点**　滑窗 KV、压缩 KV 和索引 K 使用 BF16 页。索引器先读取 index K 选行，主 Attention 再把原始和压缩历史页、有效长度与选中索引交给 CANN `sparse_flash_mla`，由 `sparse_flash_mla_metadata` 组织参数。KV 采用 `PA_BBND` 分页布局。纯滑窗层关闭压缩平面，缺省 `cmp_ratio` 归一为 1。验收配方的设备确定性等级为 3，BF16 算子 tiling 按此选用对应分支。

**训练侧修改点**　训练 BF16 历史提供逐位参照。CP4 按本地段及跨段前缀组织训练 KV，具体如何送入融合算子见 2.6。

复核时可以先固定一组选中位置，比较原始和压缩 KV 的读回位型。再恢复索引器的正常选行，比较历史位置集合。这样可以定位是同一行的数值先变了，还是索引器先换了一行。

缓存规格 `vllm_ascend/models/deepseek_v41/cache_config.py` · BF16 算子封装 `vllm_ascend/attention/sparse_flash_mla.py` · 算子 tiling `csrc/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp`

### 2.3 稀疏索引器的打分与选行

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

Indexer 对当前查询和历史 index K 打分，输出一组供主 Attention 使用的压缩历史位置。要定位它的问题，应先看最后选中的 ID，再沿打分和候选过程往回追。

#### 训推不一致原因

量化 Lightning Indexer 和训练实现的键精度及候选规则不同。若两个历史位置的分数刚好在 Top-k 边界附近，末位差就可能换掉一个位置。此时即使主 KV 已经是 BF16，Attention 仍会读取不同的行。

**修改思路**　按顺序对齐每头打分、可见范围、候选块和最终索引。解码图保留固定张量容量，实际可见长度随本步请求变化。

**推理侧修改点**

1. Q、K 转 FP32，用 `einsum` 算每头点积。接着做 ReLU、乘头权重、跨头求和。
2. 用全局位置、压缩比例和真实缓存长度屏蔽不可见行。图的页表和有效长度从设备侧读取，填充请求也按相同规则排除。
3. 候选源层按块打分并保留最新可见块，候选消费层先按候选块筛选，再选 token Top-k。最后按历史位置排序，固定宽度中无效项填 `-1`。

**训练侧修改点**　训练打分和候选规则提供参考。CP 对有效 Q 按真实前缀选行。物理补齐的 Q 使用融合算子可接受的索引，并由掩码排除在有效评分之外。

训练式推理索引器 `vllm_ascend/ops/dsv41_training_indexer.py` · 训练 CP 实现 `fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py`

### 2.4 大型 BF16 页池的单行写槽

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

一次 decode 通常只为当前请求追加一行 KV。在 A5 大页池下，这行写错会让下一步注意力读取到旧值或空值。

#### 训推不一致原因

A5 的旧 SK 写入口在此前的独立探针中曾将单行更新写到物理页第 0 行。对应探针使用每页 128 行、512 维的页池，32,768 和 32,769 页均触发。当前 BF16 分支对连续页池的单行更新使用 PA 绝对行写入。

**修改思路**　在已验证的连续 BF16 页池条件下，将二维槽换算成绝对行，复用设备已有的 PA 行写入口。

**推理侧修改点**　连续 BF16 页池的 A5 单行分支以共享底层存储的行视图调用 `DeviceOperator.scatter_cache`。例如每页 128 行，物理槽 `[28, 125]` 对应绝对行 `28 × 128 + 125 = 3709`。无效槽映射为 `-1`。训练式索引器遇到不支持 SK 带步幅写入的非连续页视图时使用物理行写入辅助路径。

**训练侧修改点**　固定历史的整段训练前向提供参照。核对同一个位置的 KV 原始位和下一步 Attention 输出。 [单行写槽探针](DeepSeek%20V4.1%20Flash%20性能优化.md)

分页写槽代码 `vllm_ascend/attention/dsa_v41.py`

### 2.5 按物理行读取分页索引键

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

1127 原生 A5 使用打包索引缓存。最新代码在启用训练式 BF16 索引器后，分别优化分页取键和候选宽度。

**融合取键**　图模式 decode 在满足缓存布局和 Triton 条件时，按页表、真实长度和物理步幅直接读取 BF16 索引键，并在同一核内写出 FP32 键。打分继续应用可见范围与候选掩码。其它布局走参考读取路径，在可用时用 `as_strided` 建物理行视图，再用 `index_select` 按逻辑顺序取回 BF16 键。

**候选宽度**　按模型最大长度与候选块大小给候选缓冲区列数设上界。源层和消费层使用同一列宽。可见长度仍按本步实际请求读取，最终 Top-k 中无效项仍为 `-1`。

源码为 vLLM Ascend 的 `vllm_ascend/ops/triton/dsv41_index_key_read.py`、`vllm_ascend/ops/dsv41_training_indexer.py` 和 `vllm_ascend/models/deepseek_v41/indexer.py`。 [分页取键代码路径与实测](DeepSeek%20V4.1%20Flash%20索引键读取优化.md)

### 2.6 CP4 的 BSND 稀疏 Attention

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

CP4 把一条长序列切成四段，各 rank 只计算本段 Q。分段改变了计算分工，每个 token 的因果可见范围仍由它在完整序列中的位置决定。

#### 训推不一致原因

1127 已有 KV-AllGather 与 BSND 融合稀疏 Attention。最新路径把真实长度传到 CP 索引器，防止物理补齐改变有效 Q 的候选范围。CANN 前向还要求 Q、原始 KV 和压缩 KV 满足布局要求，分片视图需要在入口整理为连续张量。

**修改思路**　延续本段 Q 访问对应全局 KV 前缀的逻辑，同时校准有效范围和压缩索引坐标。例如本段从全局位置 128 开始、滑窗宽度为 128，第一个 Q 可读位置 1–128。

**推理侧修改点**　推理以分页 KV、页表和稀疏位置调用 `sparse_flash_mla`。窗口、sink 和压缩索引的含义是训练融合前向的参考。

**训练侧修改点**

1. 先融合完整图文 embedding，按压缩和 CP 边界补齐后切段，保存真实长度、全局起点和回答掩码。
2. 保留本段 Q。沿序列维 AllGather 后，按本段末尾裁出所需的原始和压缩 KV。训练 CP 的内部索引使用拼接后坐标，进入 BSND 融合算子前换回压缩区相对坐标。Q 和两类 KV 在算子入口整理为连续视图。
3. 通过 `sparse_flash_mla_metadata` 与 `sparse_flash_mla` 传入这些前缀、压缩 Top-k、滑窗和 sink，得到本段输出和 softmax 的对数归一化量 LSE。
4. 反向把前向输出、LSE、索引和同一组窗口参数交给 `sparse_flash_mla_grad`，把梯度传回 Q、原始和压缩 KV 以及 sink。

基线 CP4 `fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py` · 最终 CP4 `fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py` · 训练前反向算子 `fsdp_turbo/ops/npu/sparse_attention.py`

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

### 3.1 残差混合前后处理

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

mHC 在 Attention 和 MoE 等子层前后混合多路残差。前处理从多路残差构造子层输入，后处理把子层输出写回残差流。两处的结果都会影响下一层输入。

#### 训推不一致原因

推理原生 HcPre/HcPost 与训练的 delayed-premix 在归约顺序和 BF16 舍入点上有差异。原生 HcPre 也可能根据 token 行数改变隐藏维上的归约划分。同一个 token 换批后，进入下一层的数值就可能变化。

**修改思路**　先让推理和训练使用同一套前后处理算术，分别核对 pre 输出、子层输出和 post 输出。小批行数的优化建立在这项对齐之上。

**推理侧修改点**　子层前调用 `mhc_pre_sinkhorn_premix`，子层后调用 `mhc_post`，使用训练式残差混合前向。

**训练侧修改点**　BI 封装按块调用相同的融合前向，保存 premix 等中间状态。反向分别使用 `mhc_pre_sinkhorn_premix_backward` 和 `mhc_post_backward`，将梯度传回残差输入和对应的混合参数。

推理 mHC `vllm_ascend/ops/batch_invariant_hc.py` · 训练 mHC `fsdp_turbo/ops/mhc/mhc_ascendc.py`

### 3.2 小批解码的物理行数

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

一个 decode microbatch 可能只有几条活跃请求。对同一套 mHC 算术，实际送进算子的物理行数可以远大于有效 token 数。

#### 性能较差原因

训练 BI 以 128 行分块，尾块也补足。例如 4 个有效 token 会占用 128 行的物理计算。推理每一步、每层都重复这种填充，算量随之增加。

**修改思路**　保留训练式算术和有效行输出，缩短小批 decode 为了满足算子要求而补出的行。pre 和 post 有各自的入口条件。

**推理侧修改点**　在已验证的 A5、BF16、确定性等级 3、隐藏维 5,120、四路 mHC 等条件下，`1201_1` 的 pre 和 post 均把 1–15 行补到 16 行。最新 pre 改用实际活跃行，post 仍至少 16 行。执行只有一个分块时，两路直接返回裁剪后的连续有效行，省去 `torch.cat`。算子入口及分块回退沿用已对齐的实现。 [Top32 实测与逐位回归](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

**训练侧修改点**　训练 BI 前处理以 128 行分块并裁掉填充行，为推理提供数值参照。4 活跃行的 A5 图回放探针中，pre 中位数从 83.92 µs 降到 66.79 µs，四路输出的原始位型相同。

小批分支 `vllm_ascend/ops/batch_invariant_hc.py` · 训练分块 `fsdp_turbo/ops/mhc/mhc_ascendc.py`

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

### 4.1 Router 输入、专家选择与权重归一化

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

一个 token 经过 router 后得到六个专家 ID 和六个权重。ID 决定把 token 送给谁，权重决定各专家输出在最终结果里占多少。

#### 训推不一致原因

RMSNorm 输出转 BF16 的时机、gate 的精度、偏置加入的位置，以及 Top-k 后的归一化都会影响路由。常见的两种差异是「某个 ID 被换掉」和「六个 ID 都一样，权重却有位差」。

**修改思路**　按因果顺序核对 router 输入位型、基础分数、入选 ID、取出的权重和归一化结果。先固定路由结果，再深入专家算子。

**推理侧修改点**　对齐 RMSNorm 后的 BF16 舍入及 FP32 gate。常规路由的适用分支用训练式稳定 sqrt-softplus 算基础分，用加偏置的分数确定 Top-k ID，然后按 ID 从未加偏置的基础分取权重。归一化用 `aten.sum.dim_IntList`，再按训练规则缩放。哈希路由有独立的分支条件。

**训练侧修改点**　对齐模式保留 FP32 gate 权重，并使用分段的稳定 sqrt-softplus 计算。入选权重完成归一化后保留未缩放值，路由缩放移到专家加权回收之后。两侧用同一个输入核对入选 ID、基础权重和缩放位置。

推理 router `vllm_ascend/ops/fused_moe/router/fused_topk_router.py`

### 4.2 SwiGLU 截断与共享专家缩放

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
    accTitle: 1127 基线 · 4.2 SwiGLU 截断与共享专家缩放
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

选好的专家先做矩阵乘和激活，产生未加权输出。共享专家也有自己的输出和缩放，之后才进入带权合并。

#### 训推不一致原因

SwiGLU 截断在 BF16 还是 FP32 执行、激活后何时转回输入 dtype，都会直接改变专家输出。共享专家的缩放与加权若使用了不同顺序，也会改变合并后的值。

**修改思路**　固定同一份 token 输入、专家 ID 和路由权重，先逐个比较专家或共享路径的中间输出，再比最终合并。这样能区分专家算术与通信后加权的位置。

**推理侧修改点**　在命中的 dense/shared 分支中，gate 和 up 按训练顺序转换到 FP32，再做截断和 SwiGLU。适用分支调用 `npu_swiglu`，完成后转回输入 dtype。共享专家按训练顺序完成缩放和参与合并。

**训练侧修改点**　专家矩阵乘仍走分组 GEMM。对齐配方关闭原生融合 clipped SwiGLU 开关，按显式算子和 dtype 配置执行，核对激活后未加权值及最终共享贡献。

截断与激活 `vllm_ascend/ops/activation.py`

### 4.3 专家分派和槽位加权合并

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

推理和训练用不同的通信方式传输专家数据。最终的数值对齐落在同一个 token 的六个专家槽、各槽路由权重和最后一次加权累加上。

#### 训推不一致原因

原生推理可以按批形状切换分派。如果各 rank 先把本地专家乘权重并求小计，再在设备间做浮点归约，累加次序和舍入点会随专家分布变化。训练回收结果后，会在来源 rank 按原专家槽顺序合并。

**修改思路**　用固定槽把尚未加权的专家输出送回 token 所在 rank，再统一做一次 FP32 加权。每个槽只有专家所属 rank 提供数据，其他 rank 在该槽填零。

**推理侧修改点**

1. 固定 AllGather 分派，根据路由行映射把专家计算结果还原到「token × 6 个槽」。
2. 将相邻的 BF16 原始位视为 INT32，通过整数 ReduceScatter 归并。一个槽只有一个实际提供方，因此能保留 BF16 位模式，包括负零。
3. 恢复各槽的 BF16 值，把槽值和路由权重转 FP32，用 `npu_moe_token_unpermute` 按原顺序加权，最后转回 BF16。

**训练侧修改点**　沿用 AllToAll 分派和回收。专家结果回到 token 来源 rank 后完成融合加权，再按对齐约定缩放并加上共享专家结果。

对齐版在符合条件的 DP 路径复用同一前向中的路由 token ID，并在小行数的未量化 TP1/PCP1 路径打包 BF16 激活与 FP32 gate，减少 AllGather 次数。最新 Top32 启动配方再打开 `multistream_overlap_shared_expert`。共享专家在辅助流执行，按 router 和分派阶段的事件同步，两路结果沿用对齐版合并顺序。 [Top32 多流配置与实测](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

推理槽位合并 `vllm_ascend/ops/dsv41_graph_moe.py` · 训练分派器 `fsdp_turbo/distributed/expert_parallel/dispatcher.py`

### 4.4 训练端的空专家分片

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

EP rank 同时有两个角色。它会接收其他 rank 送来的 token 供本地专家处理，也会把自己的 token 发给其他专家并等结果回来。两个方向的数据量可以不同。

#### 训推不一致原因

某个 rank 可能收到 0 个本地专家 token，却仍要合并其他 rank 返回的非空结果。旧代码只看本地接收量，把后面的非空 `unpermute` 也切到了 eager 算术，改变了加权舍入。

**修改思路**　让每次排列或逆排列只根据自己的索引判空，使非空源端合并始终使用预期的融合算子。

**推理侧修改点**　用推理的槽位输出和加权次序作参照，空接收与非空返回的触发条件在训练分派器验证。

**训练侧修改点**　`npu_moe_token_permute` 和 `npu_moe_token_unpermute` 分别按各自索引判空。某个 rank 即使没有接到本地专家任务，只要它发出去的 token 有非空返回，就继续用融合路径合并。

训练分派器 `fsdp_turbo/distributed/expert_parallel/dispatcher.py` · [历史反例复核说明](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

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

### 5.1 第 1、14 层门控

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

全专家检查点在第 1、14 层使用 Engram。门控用当前 hidden 与查找得到的 key 计算逐 token 的权重，决定这份查表表示向模型注入多少。

#### 训推不一致原因

在 1127 推理路径上，门控的 `Tensor.sum` 可能被 BI 接管，符号判断也使用 `signbit`。训练侧的末轴归约及小于零判断有不同的计算语义。

**修改思路**　将每个位置的门控拆到可直接对照的中间值。依次比较 FP32 乘积、末轴和、经过缩放和符号处理的值、最后的 sigmoid 门值。

**推理侧修改点**　全专家的未旋转 BF16 路径启用训练式门控后，用 FP32 逐通道相乘，并显式调用 `aten.sum.dim_IntList` 做末轴归约。随后做 RMS 缩放、幅度和符号处理、sigmoid，并清零无效 token 的门值。

**训练侧修改点**　全专家检查点保留冻结的主存查找表，训练门控提供算术参考。Top32 配方没有 Engram 层。

Engram 计算 `vllm_ascend/models/deepseek_v41/engram/common.py` · [全量模型报告](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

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

### 6.1 有效输出词表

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

图片占位词在输入端标记图像。到了输出端，同一个 ID 的 logit 是否进入归一化，会影响整张词表上的分数。

#### 训推不一致原因

即使 rollout 和 Actor 拿到同样的 logits 并选中同一个文本词，只要一侧把图片占位词计入 softmax 的分母，文本词的 logprob 就会改变。

**修改思路**　统一两边实际参与归一化的词表。输入阶段仍按模板保留图片占位语义。

**推理侧修改点**　在 `compute_logits` 将配方的图片占位 ID `129264` 对应的输出 logit 设为负无穷。文本词的归一化分母据此计算。

**训练侧修改点**　Actor 的对齐路径把语言头的计算 dtype 显式设为 BF16，并使用同一输出掩码。计算 entropy 时把负无穷 logit 的加权贡献按零处理，避免出现非有限值。

推理词表掩码 `vllm_ascend/models/deepseek_v41/vl_model.py`

### 6.2 采样轨迹与固定历史重放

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

自回归模型会把刚生成的 token 放回历史。第一处分叉之后，即使两边都能给下一词打分，它们也已经在不同的上下文上计算。

#### 训推不一致原因

请求重新分组或换序后，若采样随机状态随 batch 组织变化，同一道题可能抽到不同回答。把这两条回答中同样的序号直接放在一起比较，会把采样分叉和模型前向位差混在一起。

**修改思路**　真实在线测试保留每条请求实际抽到的 token。定位算子时，固定原图、输入 ID 和完整回答历史，让两次运行对同一条件分布评分。

**推理侧修改点**　逐逻辑请求设置采样种子，将实际输出 token、生成时分数及请求标识一起返回。

**训练侧修改点**　Actor 按实际回答 ID 和位置重放，记录用于比较的策略版本。复核可先检查 token 序列和掩码，再找第一个在同一历史上出现位差的分数。

### 6.3 Actor 的已选 token 评分与反向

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

模型前向在每个位置输出整张词表的 logits。RL loss 用的是 rollout 实际选中的那个 token 的 logprob。评分这一步本身也需要对齐。

#### 训推不一致原因

训练的交叉熵、log-softmax 后取值和 vLLM V2 已选 token 评分在数学上可以等价，实际归约顺序或舍入仍会产生 FP32 末位差。训练还要把梯度传回自身的 logits。

**修改思路**　Actor 自己做完整模型前向，评分时使用推理的数值实现，并为这一评分前向接上可微的训练路径。

**推理侧修改点**　vLLM V2 的 `compute_token_logprobs` 是已选 token 的参考评分入口。rollout 保存实际生成时的原始分数供核验。

**训练侧修改点**　向同一入口传入 Actor 自身的连续 logits 和 INT64 目标标签，在满足配置及布局条件时每行返回一个 FP32 分数。一阶反向用 FP32 softmax 计算 `one_hot(label) − softmax(logits)`，乘上游梯度后转回 logits dtype。这样 loss 仍能更新产生这份 logits 的 Actor。

Actor 评分和反向 `verl/utils/dsv41_logprob.py`

### 6.4 CP 本地评分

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

CP4 前向结束时，每个 rank 已经持有本段 logits。每个位置的已选 token 分数可以在这一段直接算出。

#### 性能较差原因

1127 的 RL 配方在 LM Head 前 AllGather 各段隐藏状态，再按完整序列生成词表 logits。最终给 loss 使用的是每个位置的一个已选分数，本地评分可减少跨 rank 搬运和全序列 logits 的显存占用。

**修改思路**　先在全局序列上确定下一词标签，再按 CP 分段，让各 rank 本地完成与 6.3 相同的评分。

**推理侧修改点**　rollout 提供真实生成位置的分数。训练侧把分段结果按顺序拼成全序列后，就能按回答掩码直接对照。

**训练侧修改点**　全局标签先移一位再切段。例如全局位置 127 的 logits 要给位置 128 的 token 评分，即使两者位于不同的 rank。各 rank 计算本地分数，用 `all_gather_tensor_autograd` 汇集标量结果，并保留反向。相对 1127 配方，评分相关的通信从每段「token 数 × 隐藏维度」的隐藏状态变为每段「token 数」的已选分数。

CP 本地评分 `verl/utils/dsv41_logprob.py`

### 6.5 真实 loss 入口的零位差验收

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

零位差验收要观察两处独立计算的结果。rollout 在生成时得到第一份分数，Actor 带梯度的前向再得到第二份。

#### 训推不一致原因

`bypass_mode=True` 时，旧策略分数字段可能直接引用 rollout 分数。比较这两个字段会得到恒为零的结果，无法发现 Actor 实际 loss 路径中的差异。

**修改思路**　取真实 loss 入口的 Actor 分数和 rollout 原始分数，按策略版本、回答 token 与有效位置逐一配对。同时覆盖更新后的下一轮生成。

**推理侧修改点**　记录生成时的原始 FP32 分数、实际回答位置和使用的策略版本。更新同步后，以新版本生成下一轮回答。

**训练侧修改点**　从实际参与 loss 的带梯度前向取值，按回答 mask 选出有效 token，检查分数有限后逐个核对 FP32 原始位。全专家的 `1201_1` 和最新 Top32 各有四个真实更新步的回归。

[最新 Top32 的验收口径和结果](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md) · [全专家验收方法的历史记录](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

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

### 7.1 通用 BI 注册与确定性等级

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

同一请求并入大小不同的 batch，设备可能选择不同核。通用 BI 负责常用算子的跨批次一致性，模型代码还需要满足视觉、MoE、稀疏 Attention 等特定路径的条件。

#### 训推不一致原因

矩阵乘、归一化与归约可根据形状选择不同的计算路径。1127 原生配方已开启 BI。版本差异包括显式设置确定性等级 3，以及阻止通用确定性 setter 覆盖这个等级。

**修改思路**　在实际 worker 内核对 BI 注册、环境条件和设备确定性等级。以同一请求改变批大小或顺序，对照实际命中的算子和有效输出。

**推理侧修改点**

- 两版保留已有的 BI 注册，包括条件命中的矩阵乘、FIA 和归约。1127 A5 对照已经包含显式 `out` 的原生求和回退。
- 对齐启动配方给 rollout 使用 `Level3NPUWorker`。BI 初始化读到等级 3 时直接保留，避免调用通用 setter 后改变设备算子的分派。

**训练侧修改点**　验收 worker 设置并读回等级 3。视觉 FIA、训练 mHC 和 BSND 稀疏 Attention 的生效条件分别在对应章节说明。

BI 注册与求和回退 `vllm_ascend/batch_invariant.py`

### 7.2 全量专家按归属加载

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

全量模型的每个 EP rank 只负责一部分专家。启动时怎样创建权重，决定了主存峰值能否落在机器可用范围内。

#### 性能较差原因

如果所有 rank 先物化一份完整专家张量，再切出自己的部分，短时间内就会同时保有大块临时权重和最终分片。即使稳定运行所需内存足够，也可能在初始化阶段遇到主存瓶颈。

**修改思路**　先决定 EP 归属，再按实际持有的专家切片分配和加载。跨训练与推理传权重时沿用这个分片语义。

**推理侧修改点**　正式加载入口按节点和 EP 归属接收权重，加载属于本地的专家分片。全量启动要能把接收分片与本地专家 ID 对上。

**训练侧修改点**　对齐模式把专家投影先建在 meta 设备，按 EP 划分加载实际持有的专家，并可跳过临时初始化。自定义 FSDP 按子模块优先顺序分片，在实际读取参数的边界解分片，保留混合 dtype 参数的精度归属。

训练加载与导出实现 `verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py`

### 7.3 策略更新与敏感权重同步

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

一次优化器更新结束后，Actor 和下一轮 rollout 需要使用同一份新策略。初始状态对齐，只覆盖了第一轮生成之前的时点。

#### 训推不一致原因

专家分片发给错误的接收 rank，或者 mHC、router、sink 等敏感参数在导出时被统一转成 BF16，都会让推理加载的策略偏离 Actor。原始权重的低位精度可能影响下一轮实际输出。

**修改思路**　保留分片归属和参数 dtype，将同步核验绑定到优化器更新后的策略版本。除了比哈希，还要用接收完成的模型实际生成下一轮。

**推理侧修改点**　各 worker 接收所属的节点与 EP 分片。复核按 worker 和策略版本核对加载后的敏感参数哈希与 dtype。

**训练侧修改点**　按持有的分片导出专家权重，保留 mHC、router、sink 等敏感参数的原始精度。机内共卡同步还在唤醒 weights 前后加入 rank 屏障，避免部分训练进程尚未释放分配，另一些已开始唤醒或准备导出。

训练分片导出 `verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py` · [权重同步验收](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

### 7.4 推理休眠与显存复用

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

同一批设备先生成回答，再运行 Actor 更新。rollout 休眠负责把对应的设备分配交还给训练，下一轮生成前再完成唤醒和权重接收。

#### 性能较差原因

休眠期间可能发生数据备份、设备分配释放和同步等待。生成结束后的这些时间仍会拉长一整步。如果只看总 rollout 窗口，很容易把休眠耗时也算成逐 token 解码变慢。

**修改思路**　按实际调用边界计时，分别记录生成和调度、休眠、Actor 更新、权重同步。备份类型按相同硬件和配方对照。

**推理侧修改点**　两版均支持普通和锁页主机备份。最新版本把选择集中到 `VLLM_ASCEND_SLEEP_PIN_MEMORY` 并兼容旧开关，同时使用实际字节数调用 ACL 拷贝，检查备份和恢复的返回值。

**训练侧修改点**　调度等推理交还对应设备分配后进入 Actor 更新。对照计时保留生成、休眠、更新和权重同步的阶段边界。

显存分配器 `vllm_ascend/device_allocator/camem.py`

### 7.5 Actor 主机内存策略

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

全量训练除了设备显存，也需要主机侧保存和搬运大量参数、梯度或优化器数据。主存策略的影响主要在训练更新阶段观察。

#### 性能较差原因

Actor 的主存访问受到进程页策略和当时内存状态影响。只看不同作业的整步耗时，容易把主存状态、计算和推理阶段的波动混在一起。

**修改思路**　把透明大页开关限制在 Actor 进程，结合相同题批、相同步号的更新耗时观察。记录同时启用的 CP 本地评分、激活重算等条件。

**推理侧修改点**　推理进程按本身的主机备份和休眠配置执行，计时覆盖生成与休眠两个边界。

**训练侧修改点**　Actor 提供进程级透明大页开关。FSDPTurbo 还可按分片大小限制梯度卸载时使用的锁页内存。效果取决于实际开关和主存状态，组合实测只报告对应的组合。

分片锁页限制在 `fsdp_turbo/distributed/fine_grained_fully_shard/param_group.py`。 Actor 内存开关 `verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py` · [运行时性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

### 7.6 激活重算的配置边界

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

重算让训练在反向时重新计算指定的前向激活，以降低驻留显存。1127 与最新 Top32 对照均在配方中启用重算，计划包含每层的 FFN 和 Attention。最新 Actor 在开启重算时还为相关层保留共享 Attention 状态，供重算路径使用。

源码为 verl 的 `verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py` 和 `examples/grpo_trainer/run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh`。早期全量长序列的关闭重算收益属于对应历史配置。 [历史重算及显存对照](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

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

1. **输入与版本。** 核对原图、展开 ID、图像跨度、回答 token、回答 mask 和策略版本。输入及权重都对应到同一条样本后，再进入逐层比较。
2. **Attention。** 先对比位置和 RoPE 后的 Q/K，再读回刚写入的 KV 槽。确认索引器选中的历史 ID，最后比较主 Attention 的输出。读键、写槽、打分和 Attention 前向各有不同的核验点。
3. **mHC 和 MoE。** 先比 mHC pre/post 的有效行。MoE 从 router 的 ID 与权重开始，再固定每个专家的未加权槽，对照通信回收和最终合并。
4. **评分与更新。** 对齐有效输出词表、下一词标签和回答掩码，从真实 loss 入口提取分数。至少核对一次实际更新和权重同步后的下一轮生成。

做性能归因时，先写明两组的代码版本和启用的改动。模块消融使用同一个原生起点，单项优化配对使用同一个已对齐实现切开关。涉及 BF16 主 KV 和训练式 Indexer 时，还需记录主 KV 与 index K 的 dtype、页布局、实际命中的算子，以及是否依赖成组切换。计时写明设备数、输入与输出的实际长度、每步轨迹和所取步号。

固定历史服务可以在相同 token 上比较推理。真实在线 RL 另外记录 rollout、Actor 更新、权重同步与整步墙钟，必要时再拆出休眠。算子设备时间和在线墙钟各有自己的计时范围，组合收益按组合报告。

同卡 Top32 在 1,024 输入、512 输出的固定负载下，1127、`1201_1`、最新优化版的 Rollout 暖步均值分别为 13.45、22.42、20.71 秒，整步分别为 132.31、159.65、146.42 秒。完整对齐版后的两项优化合计追回 1.71 秒 Rollout。 [十组消融和优化实测](DeepSeek%20V4.1%20Flash%20Top32%20八模块性能对照.md)

[历史性能复盘](DeepSeek%20V4.1%20Flash%20性能优化.md) · [适配时间线](训推一致性实践-适配时间线.md)
