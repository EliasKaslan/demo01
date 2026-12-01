# DeepSeek V4.1 Flash 训推一致性改动点梳理

## 概览

本文解释 **DeepSeek V4.1 Flash 是怎样做到训推零位差的**。对照范围是旧原生基线到 **2026 年 11 月 27 日全专家验收版**。后续以 1127 新基线为起点的 RoPE 和取键优化，在 Attention 章附有独立记录。

1. **先对齐输入。** rollout 和 Actor 使用同一张原图、同一组展开后的图文 token，以及实际生成的回答。
2. **再对齐模型前向。** 核对每个 token 写进了哪一行 KV、看到了哪些历史、命中了哪些专家，以及这些输出如何舍入和合并。
3. **最后对齐评分和更新。** Actor 用自己的 logits 给 rollout 选中的 token 评分。每次更新后，下一轮用同步后的策略重新验证。

全专家验收使用 40 层、每层 384 个路由专家、每个 token 选 6 个专家的检查点。8 机 64 张 Ascend 950DT 上，训练为 TP1 / FSDP64 / EP64 / CP4，推理为 TP1 / DP64 / EP64。CountBenchQA 自然 EOS 在线 GRPO 完成 **85 个更新步**，5,440 条回答中的 **122,341 个有效 FP32 logprob 全部逐位相同**。比较的是同一策略版本、同一条回答上，两侧各自算出的分数。 [全专家验收和原生对照](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

文中的 **BI** 是批次不变性，同一个请求换批或换顺序时结果仍一致。**PD** 是 prefill 与 decode 的一致性，同一段历史整段输入或逐 token 输入时，对应位置的结果仍一致。**CP** 沿序列切分上下文，**EP** 把专家分到不同设备，**DP** 让多个推理副本处理不同请求。

以下提交用于代码对照。原生实机组和验收组共享部分加载、CP4 接入和测量代码，阅读运行结果时以实际配方的开关为准。

- FSDPTurbo 对照 [基线 `26542a1`](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/tree/26542a18060d72a7346571ed69da980938023578) 与 [验收版 `6bbc8de`](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/tree/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e)。
- verl 对照 [基线 `8f89a4f6`](https://gitcode.com/EliasKaslan/dsv41-verl/tree/8f89a4f63415e3c744cb69652011f420bf488219) 与 [验收版 `48b8a2a2`](https://gitcode.com/EliasKaslan/dsv41-verl/tree/48b8a2a25d9deb41ac072d5282be01b8c9fedaea)。
- vLLM Ascend 对照 [基线 `fd4be4dbc`](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/tree/fd4be4dbcf751fcff0dd99d18389caf40680e9e7) 与 [验收版 `a45fc71d`](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/tree/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3)。

| 模块 | 子模块 | 修改原因 | 修改思路 |
| --- | --- | --- | --- |
| 视觉与图文输入 | 图文前缀<br>视觉投影与注意力 | 位置或视觉特征有差异 | 统一图文序列<br>对齐视觉算子 |
| Attention | RoPE<br>KV、索引器和 CP4 | 位置、历史值<br>或可见范围有差异 | 对齐旋转和选行<br>修复分页读写 |
| mHC | 残差混合<br>小批行数 | 舍入差异<br>填充计算过多 | 复用训练算术<br>缩小物理行数 |
| MoE | 路由与激活<br>跨卡合并与空分片 | 专家 ID、权重<br>或合并顺序有差异 | 对齐路由与激活<br>按原槽序加权 |
| Engram | 第 1、14 层门控 | 点积归约有位差 | 显式使用训练归约 |
| 输出、采样与评分 | 词表与轨迹<br>Actor 与 CP 评分 | 评分分母或输入不同<br>完整 logits 搬运开销大 | 同词表、同轨迹<br>本地算分后汇集 |
| RL 运行时 | BI、权重交接<br>休眠、主存与重算 | 批次或策略版本有差异<br>资源影响更新耗时 | 核验有效配置与权重<br>按阶段衡量开销 |

## 1. 视觉与图文输入

图文请求有两条入口。rollout 负责生成，Actor 负责重放。两边先要构造相同的 token 序列，再让同一份视觉输入产生相同的前向结果。

### 1.1 图文前缀与回答起点

同一张图在两个进程里各跑一遍预处理，只有在模板、processor 和 token 展开规则相同时，才会变成相同的模型输入。这里首先对齐的是一条请求的完整图文序列。

#### 训推不一致原因

模板里的一处换行、图片尺寸处理或占位符展开差异，都可能让图像跨度和回答起点偏移。即使两边张量形状相同，以错误的起点取分，也会把不同 token 的 logprob 配在一起。

**修改思路**　从原图开始，按「展开后的输入 ID → 图像跨度与 token 类型 → 回答起点 → 实际回答 ID」逐项核对。对最后一项直接使用 rollout 真实采到的 token。

**推理侧修改点**　rollout 按逻辑请求关联原始图文、展开输入和实际生成的回答 ID。入模输入与返回序列能对应到同一条请求。

**训练侧修改点**　数据集和 Actor 在切微批、重排或恢复样本时，一并保留原图、processor 元信息、视觉跨度和回答位置。复核时先比输入 ID 和回答掩码，再比视觉编码或模型前向。

### 1.2 视觉线性投影

视觉线性投影把图片送入语言主干能够使用的表示。位差如果在 patch 投影阶段就出现，后续的视觉 Attention 会接着处理这份不同的输入。

#### 训推不一致原因

两端可以拿到相同的 BF16 输入和权重，却因为一个走通用 `F.linear`、另一个走显式 NPU 线性入口，经过不同的算子分派和舍入。

**修改思路**　推理视觉线性向训练侧对齐。固定同一份预处理后的图像张量，沿 patch 投影、QKV 投影、Attention 输出投影、视觉 MLP 和到文本空间的投影逐层比较，找到第一个出现位差的线性层。

**推理侧修改点**　命中训练式视觉开关且输入位于 NPU 时，对应线性层显式调用 `torch_npu.npu_linear`。每层仍使用原来的输入、权重和 bias。

**训练侧修改点**　训练视觉线性是数值参考。复核同时取投影前输入和投影后输出，避免把预处理位差算到线性算子上。

[推理视觉实现](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/vision.py)

### 1.3 冻结视觉 Attention

视觉塔冻结后，图像经过 Attention 的输出仍会进入语言主干。视觉塔虽然无梯度，前向中的末位差仍会传到主干。

#### 训推不一致原因

训练原先使用 `npu_fusion_attention`，对应 FlashAttentionScore，推理侧使用批次不变的融合推理注意力（FIA）。给它们同一份 BF16 Q/K/V 和相同的双向可见范围，内部归约仍可能产生不同结果。

**修改思路**　在冻结视觉分支里，让训练前向使用推理的 BI FIA。图像内仍是完整的双向 Attention。

**推理侧修改点**　使用现有 BI FIA 前向作为参考，比较两端送进算子的 Q/K/V 及真实序列长度。

**训练侧修改点**　单图 Q/K/V 由 `[1, S, N, D]` 整理为 TND，并传入真实序列终点 `S`，再调用 `torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant`。得到结果后恢复 batch 维。这里 TND 的三个维度分别是打包 token、头和头维。这条分支适用于无需梯度的冻结视觉前向。

[训练视觉 Attention](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/vision_flash_attention.py)

## 2. Attention

顺着一次 decode 看，先用位置旋转 Q/K，再把新的 KV 写到缓存。索引器用 index K 选历史位置，主 Attention 用这些位置读取主 KV。训练 CP4 还要让本段 Q 看到全局上正确的历史前缀。

### 2.1 RoPE 的位置与舍入

RoPE 用 token 的位置决定 Q 和 K 的旋转角度。K 旋转完成后会写入缓存，因此一处偏差能被后续多个 decode 步重复读到。

#### 训推不一致原因

同一个 token 可能用了不同的位置编号，同一位置也可能查到末位不同的系数。以 YaRN 插值为例，原生推理的 `1 / (factor * pos_freqs)` 与训练的 `(1 / pos_freqs) / factor` 在实数上等价，FP32 中间舍入顺序却不同。旋转的乘加顺序以及写回 BF16 的时机也会影响结果。

**修改思路**　同时对齐位置索引、频率表和旋转执行。用同一条历史分别走整段 prefill、逐 token decode 和训练 CP 分段，检查它们能否取到相同的位置系数。

**推理侧修改点**　训练式分支按训练的 YaRN 顺序在 CPU 构造复数位置表，从 `torch.polar` 结果取 FP32 正余弦。旋转时用 FP32 计算奇偶元素对，再写回 BF16。decode 按当前 token 的全局位置查表，逆旋转使用相反符号的 `sin`。

**训练侧修改点**　训练 RoPE 提供参考。CP 本地从该分段的全局起点索引位置表，段首继续使用整条文本的编号。

后续 1127 实验把等价的旋转合成一个 Triton 核，四卡配对 rollout 从 53.71 降到 47.95 秒/步。 [RoPE 实现与配对计时](DeepSeek%20V4.1%20Flash%20RoPE%20一致性与性能优化.md)

[推理 RoPE](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/rope_dsv4.py)

### 2.2 BF16 主 KV 与索引键

这一处涉及两份不同的数据。**主 KV** 是 Attention 真正计算时读取的历史表示。**索引 K** 是较窄的检索键，用来选中待访问的压缩历史位置。

#### 训推不一致原因

A5 原生推理使用带 scale 的 FP8 滑窗 KV，压缩 KV 和索引 K 则采用打包 FP4。读出并反量化后，与训练侧 BF16 历史可能有差异。主 KV 的差异改变 Attention 的计算输入，索引 K 的差异还可能改变读哪些位置。

**修改思路**　把三处历史存储的有效精度与训练对齐，同时保留推理的分页缓存及增量写入。

**推理侧修改点**　滑窗 KV、压缩 KV 和索引 K 使用 BF16 页。索引器先读取 index K 选行，主 Attention 再把原始和压缩历史页、有效长度与选中索引交给 CANN `sparse_flash_mla`，由 `sparse_flash_mla_metadata` 组织参数。KV 采用 `PA_BBND` 分页布局。纯滑窗层关闭压缩平面，缺省 `cmp_ratio` 归一为 1。验收配方的设备确定性等级为 3，BF16 算子 tiling 按此选用对应分支。

**训练侧修改点**　训练 BF16 历史提供逐位参照。CP4 按本地段及跨段前缀组织训练 KV，具体如何送入融合算子见 2.6。

复核时可以先固定一组选中位置，比较原始和压缩 KV 的读回位型。再恢复索引器的正常选行，比较历史位置集合。这样可以定位是同一行的数值先变了，还是索引器先换了一行。

[缓存规格](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/cache_config.py) · [BF16 算子封装](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/attention/sparse_flash_mla.py) · [算子 tiling](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/csrc/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp)

### 2.3 稀疏索引器的打分与选行

Indexer 对当前查询和历史 index K 打分，输出一组供主 Attention 使用的压缩历史位置。要定位它的问题，应先看最后选中的 ID，再沿打分和候选过程往回追。

#### 训推不一致原因

量化 Lightning Indexer 和训练实现的键精度及候选规则不同。若两个历史位置的分数刚好在 Top-k 边界附近，末位差就可能换掉一个位置。此时即使主 KV 已经是 BF16，Attention 仍会读取不同的行。

**修改思路**　按顺序对齐每头打分、可见范围、候选块和最终索引。解码图保留固定张量容量，实际可见长度随本步请求变化。

**推理侧修改点**

1. Q、K 转 FP32，用 `einsum` 算每头点积。接着做 ReLU、乘头权重、跨头求和。
2. 用全局位置、压缩比例和真实缓存长度屏蔽不可见行。图的页表和有效长度从设备侧读取，填充请求也按相同规则排除。
3. 候选源层按块打分并保留最新可见块，候选消费层先按候选块筛选，再选 token Top-k。最后按历史位置排序，固定宽度中无效项填 `-1`。

**训练侧修改点**　训练打分和候选规则提供参考。CP 对有效 Q 按真实前缀选行。物理补齐的 Q 使用融合算子可接受的索引，并由掩码排除在有效评分之外。

[训练式推理索引器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_training_indexer.py) · [训练 CP 实现](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py)

### 2.4 大型 BF16 页池的单行写槽

一次 decode 通常只为当前请求追加一行 KV。在 A5 大页池下，这行写错会让下一步注意力读取到旧值或空值。

#### 训推不一致原因

在独立设备探针里，传给 `npu_scatter_nd_update_sk` 的目标是非零的页内行。实际读回时，新值出现在该物理页第 0 行，目标行没有更新。128 行/页、512 维的受测形状在 32,767 页通过，32,768 和 32,769 页均复现。这定位到旧写算子的边界行为。

**修改思路**　在已验证的连续 BF16 页池条件下，将二维槽换算成绝对行，复用设备已有的 PA 行写入口。

**推理侧修改点**　以共享底层存储的行视图调用 `DeviceOperator.scatter_cache`。例如每页 128 行，物理槽 `[28, 125]` 对应行号 `28 × 128 + 125 = 3709`。占位请求的无效槽沿用 `-1` 跳过。此处换算依赖连续页池，读索引键时的非连续物理步幅规则见 2.5。

**训练侧修改点**　使用固定历史的整段训练前向作参考。原反例修复后，对应位置的 40 层 Attention、FFN 和 block 输出都重新核对了位模式。 [单行写槽与原反例](DeepSeek%20V4.1%20Flash%20性能优化.md)

[分页写槽代码](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/attention/dsa_v41.py)

### 2.5 按物理行读取分页索引键

这项优化处理的是稀疏索引器读取 index K 的方式。比较前后的输入页、读回顺序和打分都一样，开销集中在取数据这一段。

#### 性能较差原因

早期对齐版用「物理页号、页内行号」做二维高级索引。在受测的 A5 设备图上，这会先切出整片有步幅的缓存，再由 AI CPU 做 `Index`。六次 decode 里，这两类操作各出现 48 次。

**修改思路**　在同一块底层存储上直接定位物理行。页间可能有填充，也可能夹着其他缓存平面，所以页首间距取实际步幅。

**推理侧修改点**　用 `as_strided` 创建保留存储偏移的二维行视图。通过「物理页号 ×（实际页间步幅 ÷ 每行元素数）＋ 页内行号」得到索引，再用一次单轴 `index_select` 取回逻辑顺序的 BF16 键。采用其他布局的缓存走对应读法。切换后，受测设备图里的整片 `Slice` 和 AI CPU `Index` 均为 0 次。

**训练侧修改点**　训练式打分和选行作为参考。八卡 Top32 同历史服务对照中，整批推理从 127.20 降至 92.28 秒，两个对齐版分别通过三步原始 FP32 分数核验。整页读取的早期试验，以及 1127 后续的 Triton 融合读键，见独立文档。 [取键做法、性能与适用条件](DeepSeek%20V4.1%20Flash%20索引键读取优化.md)

[分页索引器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_training_indexer.py) · [分页读取性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

### 2.6 CP4 的 BSND 稀疏 Attention

CP4 把一条长序列切成四段，各 rank 只计算本段 Q。分段改变了计算分工，每个 token 的因果可见范围仍由它在完整序列中的位置决定。

#### 训推不一致原因

原生训练 CP4 已有 KV-AllGather。本段 Q 使用汇集后的历史，在 `indexed_sparse_attention` 里经过 `gather`、点积、带 sink 的 softmax 和加权求和。接入融合算子时，如果用本段长度把每一段当成独立序列，本段开头就无法访问上一段的窗口历史。

**修改思路**　让本段 Q 用到截至本段末尾的全局 KV 前缀，再用右下因果对齐恢复正确的窗口。例如本段从全局位置 128 开始，滑窗宽度为 128，则第一个 Q 可以读位置 1–128。

**推理侧修改点**　推理以分页 KV、页表和稀疏位置调用 `sparse_flash_mla`。窗口、sink 和压缩索引的含义是训练融合前向的参考。

**训练侧修改点**

1. 先融合完整图文 embedding，按压缩和 CP 边界补齐后切段，保存真实长度、全局起点和回答掩码。
2. 保留本段 Q。沿序列维 AllGather 后，分别截出本段需要的原始 KV 和压缩 KV 前缀，将传入的视图整理为连续的 BSND，其中 B、S、N、D 对应批次、序列、头和头维。
3. 通过 `sparse_flash_mla_metadata` 与 `sparse_flash_mla` 传入这些前缀、压缩 Top-k、滑窗和 sink，得到本段输出和 softmax 的对数归一化量 LSE。
4. 反向把前向输出、LSE、索引和同一组窗口参数交给 `sparse_flash_mla_grad`，把梯度传回 Q、原始和压缩 KV 以及 sink。

[基线 CP4](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/26542a18060d72a7346571ed69da980938023578/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [最终 CP4](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [训练前反向算子](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/sparse_attention.py)

## 3. mHC

这一章有两个独立变化。第一项统一子层前后的残差混合算术，第二项减少 decode 为满足算子形状要求而补齐的 token 行。

### 3.1 残差混合前后处理

mHC 在 Attention 和 MoE 等子层前后混合多路残差。前处理从多路残差构造子层输入，后处理把子层输出写回残差流。两处的结果都会影响下一层输入。

#### 训推不一致原因

推理原生 HcPre/HcPost 与训练的 delayed-premix 在归约顺序和 BF16 舍入点上有差异。原生 HcPre 也可能根据 token 行数改变隐藏维上的归约划分。同一个 token 换批后，进入下一层的数值就可能变化。

**修改思路**　先让推理和训练使用同一套前后处理算术，分别核对 pre 输出、子层输出和 post 输出。小批行数的优化建立在这项对齐之上。

**推理侧修改点**　子层前调用 `mhc_pre_sinkhorn_premix`，子层后调用 `mhc_post`，使用训练式残差混合前向。

**训练侧修改点**　BI 封装按块调用相同的融合前向，保存 premix 等中间状态。反向分别使用 `mhc_pre_sinkhorn_premix_backward` 和 `mhc_post_backward`，将梯度传回残差输入和对应的混合参数。

[推理 mHC](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/batch_invariant_hc.py) · [训练 mHC](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/mhc.py)

### 3.2 小批解码的物理行数

一个 decode microbatch 可能只有几条活跃请求。对同一套 mHC 算术，实际送进算子的物理行数可以远大于有效 token 数。

#### 性能较差原因

训练 BI 以 128 行分块，尾块也补足。例如 4 个有效 token 会占用 128 行的物理计算。推理每一步、每层都重复这种填充，算量随之增加。

**修改思路**　保留训练式算术和有效行输出，缩短小批 decode 为了满足算子要求而补出的行。pre 和 post 有各自的入口条件。

**推理侧修改点**　对已验证的 A5、确定性等级 3、BF16、隐藏维 5,120、四路 mHC 等条件，1–15 行补至 16 行，16–3,072 行按实长执行。比如 4 行补至 16 后只取前 4 行。条件变化时使用既有分块实现。

**训练侧修改点**　训练仍以 128 行分块并裁掉尾块的填充行，为推理小批路径提供对照。比较时固定有效输入，分别核对 pre 和 post 输出，性能计时只改变物理行数。

[小批分支](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/batch_invariant_hc.py) · [训练分块](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/mhc.py)

## 4. MoE

把一个 token 从 router 追到输出，可以依次核对选中的专家 ID、路由权重、未加权的专家输出和通信回收后的合并结果。

### 4.1 Router 输入、专家选择与权重归一化

一个 token 经过 router 后得到六个专家 ID 和六个权重。ID 决定把 token 送给谁，权重决定各专家输出在最终结果里占多少。

#### 训推不一致原因

RMSNorm 输出转 BF16 的时机、gate 的精度、偏置加入的位置，以及 Top-k 后的归一化都会影响路由。常见的两种差异是「某个 ID 被换掉」和「六个 ID 都一样，权重却有位差」。

**修改思路**　按因果顺序核对 router 输入位型、基础分数、入选 ID、取出的权重和归一化结果。先固定路由结果，再深入专家算子。

**推理侧修改点**　对齐 RMSNorm 后的 BF16 舍入及 FP32 gate。常规路由的适用分支用训练式稳定 sqrt-softplus 算基础分，用加偏置的分数确定 Top-k ID，然后按 ID 从未加偏置的基础分取权重。归一化用 `aten.sum.dim_IntList`，再按训练规则缩放。哈希路由有独立的分支条件。

**训练侧修改点**　以训练 gate 的输入、打分和归一化顺序为参考。对照同一个 token 的专家 ID 时，同时记录路由权重，再把这组值固定给后续专家与合并测试。

[推理 router](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/fused_moe/router/fused_topk_router.py)

### 4.2 SwiGLU 截断与共享专家缩放

选好的专家先做矩阵乘和激活，产生未加权输出。共享专家也有自己的输出和缩放，之后才进入带权合并。

#### 训推不一致原因

SwiGLU 截断在 BF16 还是 FP32 执行、激活后何时转回输入 dtype，都会直接改变专家输出。共享专家的缩放与加权若使用了不同顺序，也会改变合并后的值。

**修改思路**　固定同一份 token 输入、专家 ID 和路由权重，先逐个比较专家或共享路径的中间输出，再比最终合并。这样能区分专家算术与通信后加权的位置。

**推理侧修改点**　在命中的 dense/shared 分支中，gate 和 up 按训练顺序转换到 FP32，再做截断和 SwiGLU。适用分支调用 `npu_swiglu`，完成后转回输入 dtype。共享专家按训练顺序完成缩放和参与合并。

**训练侧修改点**　训练激活和共享专家路径作为参考。专家矩阵乘仍走分组 GEMM。常用对照点是激活前后的分量、转回 BF16 后的未加权输出和最终共享贡献。

[截断与激活](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/activation.py)

### 4.3 专家分派和槽位加权合并

推理和训练用不同的通信方式传输专家数据。最终的数值对齐落在同一个 token 的六个专家槽、各槽路由权重和最后一次加权累加上。

#### 训推不一致原因

原生推理可以按批形状切换分派。如果各 rank 先把本地专家乘权重并求小计，再在设备间做浮点归约，累加次序和舍入点会随专家分布变化。训练回收结果后，会在来源 rank 按原专家槽顺序合并。

**修改思路**　用固定槽把尚未加权的专家输出送回 token 所在 rank，再统一做一次 FP32 加权。每个槽只有专家所属 rank 提供数据，其他 rank 在该槽填零。

**推理侧修改点**

1. 固定 AllGather 分派，根据路由行映射把专家计算结果还原到「token × 6 个槽」。
2. 将相邻的 BF16 原始位视为 INT32，通过整数 ReduceScatter 归并。一个槽只有一个实际提供方，因此能保留 BF16 位模式，包括负零。
3. 恢复各槽的 BF16 值，把槽值和路由权重转 FP32，用 `npu_moe_token_unpermute` 按原顺序加权，最后转回 BF16。

**训练侧修改点**　沿用 AllToAll 分派和回收。结果回到 token 来源 rank 后，由训练融合路径完成加权合并。下面的空分片修复保证非空结果仍走这条路径。

[推理槽位合并](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_graph_moe.py) · [训练分派器](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/distributed/expert_parallel/dispatcher.py)

### 4.4 训练端的空专家分片

EP rank 同时有两个角色。它会接收其他 rank 送来的 token 供本地专家处理，也会把自己的 token 发给其他专家并等结果回来。两个方向的数据量可以不同。

#### 训推不一致原因

某个 rank 可能收到 0 个本地专家 token，却仍要合并其他 rank 返回的非空结果。旧代码只看本地接收量，把后面的非空 `unpermute` 也切到了 eager 算术，改变了加权舍入。

**修改思路**　让每次排列或逆排列只根据自己的索引判空，使非空源端合并始终使用预期的融合算子。

**推理侧修改点**　用推理的槽位输出和加权次序作参照，空接收与非空返回的触发条件在训练分派器验证。

**训练侧修改点**　`npu_moe_token_permute` 和 `npu_moe_token_unpermute` 分别检查对应索引，只有索引为空的操作才走 eager。双卡反例中一侧接收 232 项，另一侧接收 0 项。修复前 14,848 个 BF16 输出字中有 5,026 个不同，修复后输出、输入梯度和路由权重梯度都逐位相同。

[训练修复提交](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/commit/191bd21) · [反例复核说明](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 5. Engram

这一节针对启用了 Engram 的全专家检查点，比较的是查表表示进入主干之前的门控前向。

### 5.1 第 1、14 层门控

全专家检查点在第 1、14 层使用 Engram。门控用当前 hidden 与查找得到的 key 计算逐 token 的权重，决定这份查表表示向模型注入多少。

#### 训推不一致原因

原生推理融合的门控点积和训练的归约顺序不同。通用 BI 还可能接管 `Tensor.sum`，让表面相同的求和走另一个算子。真实权重探针在两层各比较 368,640 个 BF16 元素，原路径分别出现 4 和 23 处位差。

**修改思路**　将每个位置的门控拆到可直接对照的中间值。依次比较 FP32 乘积、末轴和、经过缩放和符号处理的值、最后的 sigmoid 门值。

**推理侧修改点**　在 FP32 下计算逐通道乘积，显式调用 `aten.sum.dim_IntList` 沿末轴归约。随后按训练规则缩放、处理幅度和符号并执行 sigmoid，最后屏蔽无效 token。真实权重探针中，修复后受测 prefill 和逐词输出均为零位差。

**训练侧修改点**　恢复全量检查点中的两层 Engram，冻结主存查找表，并以训练门控前向为参照。无 Engram 的 Top32 配方没有经过这条门控路径。

[Engram 计算](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/engram/common.py) · [全量模型报告](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 6. 输出、采样与评分

同一个已选 token 在两端能否得到同一个分数，取决于有效词表、实际生成历史、logprob 实现和标签位置。实际 loss 入口是最终验收的取数点。

### 6.1 有效输出词表

图片占位词在输入端标记图像。到了输出端，同一个 ID 的 logit 是否进入归一化，会影响整张词表上的分数。

#### 训推不一致原因

即使 rollout 和 Actor 拿到同样的 logits 并选中同一个文本词，只要一侧把图片占位词计入 softmax 的分母，文本词的 logprob 就会改变。

**修改思路**　统一两边实际参与归一化的词表。输入阶段仍按模板保留图片占位语义。

**推理侧修改点**　在 `compute_logits` 将配方的图片占位 ID `129264` 对应的输出 logit 设为负无穷。文本词的归一化分母据此计算。

**训练侧修改点**　Actor 使用同一个输出掩码。算 entropy 时把该词的贡献按零处理，避免以零概率乘负无穷得到非有限值。核对分数时先比目标词 ID 和有效词表掩码。

[推理词表掩码](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/vl_model.py)

### 6.2 采样轨迹与固定历史重放

自回归模型会把刚生成的 token 放回历史。第一处分叉之后，即使两边都能给下一词打分，它们也已经在不同的上下文上计算。

#### 训推不一致原因

请求重新分组或换序后，若采样随机状态随 batch 组织变化，同一道题可能抽到不同回答。把这两条回答中同样的序号直接放在一起比较，会把采样分叉和模型前向位差混在一起。

**修改思路**　真实在线测试保留每条请求实际抽到的 token。定位算子时，固定原图、输入 ID 和完整回答历史，让两次运行对同一条件分布评分。

**推理侧修改点**　逐逻辑请求设置采样种子，将实际输出 token、生成时分数及请求标识一起返回。

**训练侧修改点**　Actor 按实际回答 ID 和位置重放，记录用于比较的策略版本。复核可先检查 token 序列和掩码，再找第一个在同一历史上出现位差的分数。

### 6.3 Actor 的已选 token 评分与反向

模型前向在每个位置输出整张词表的 logits。RL loss 用的是 rollout 实际选中的那个 token 的 logprob。评分这一步本身也需要对齐。

#### 训推不一致原因

训练的交叉熵、log-softmax 后取值和 vLLM V2 已选 token 评分在数学上可以等价，实际归约顺序或舍入仍会产生 FP32 末位差。训练还要把梯度传回自身的 logits。

**修改思路**　Actor 自己做完整模型前向，评分时使用推理的数值实现，并为这一评分前向接上可微的训练路径。

**推理侧修改点**　vLLM V2 的 `compute_token_logprobs` 是已选 token 的参考评分入口。rollout 保存实际生成时的原始分数供核验。

**训练侧修改点**　向同一入口传入 Actor 自身的连续 logits 和 INT64 目标标签，在满足配置及布局条件时每行返回一个 FP32 分数。一阶反向用 FP32 softmax 计算 `one_hot(label) − softmax(logits)`，乘上游梯度后转回 logits dtype。这样 loss 仍能更新产生这份 logits 的 Actor。

[Actor 评分和反向](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/utils/dsv41_logprob.py)

### 6.4 CP 本地评分

CP4 前向结束时，每个 rank 已经持有本段 logits。每个位置的已选 token 分数可以在这一段直接算出。

#### 性能较差原因

先 AllGather 完整 logits，每个 token 都要搬运整张词表。最终给训练 loss 使用的已选分数每个位置只有一个，通信体积与显存占用都可以降下来。

**修改思路**　先在全局序列上确定下一词标签，再按 CP 分段，让各 rank 本地完成与 6.3 相同的评分。

**推理侧修改点**　rollout 提供真实生成位置的分数。训练侧把分段结果按顺序拼成全序列后，就能按回答掩码直接对照。

**训练侧修改点**　全局标签先移一位再切段。例如全局位置 127 的 logits 要给位置 128 的 token 评分，即使两者位于不同的 rank。各 rank 计算本地分数，用 `all_gather_tensor_autograd` 汇集标量结果，并保留反向。通信从每段「token 数 × 词表大小」的 logits 变为每段「token 数」的已选分数。

[CP 本地评分](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/utils/dsv41_logprob.py)

### 6.5 真实 loss 入口的零位差验收

零位差验收要观察两处独立计算的结果。rollout 在生成时得到第一份分数，Actor 带梯度的前向再得到第二份。

#### 训推不一致原因

`bypass_mode=True` 时，旧策略分数字段可能直接引用 rollout 分数。比较这两个字段会得到恒为零的结果，无法发现 Actor 实际 loss 路径中的差异。

**修改思路**　取真实 loss 入口的 Actor 分数和 rollout 原始分数，按策略版本、回答 token 与有效位置逐一配对。同时覆盖更新后的下一轮生成。

**推理侧修改点**　记录生成时的原始 FP32 分数、实际回答位置和使用的策略版本。更新同步后，以新版本生成下一轮回答。

**训练侧修改点**　从实际参与 loss 的带梯度前向取值，按回答 mask 选出有效 token，检查分数有限后逐个核对 FP32 原始位。汇总时记录有效位置数、位差数和分数绝对差。85 步验收使用的就是这一口径。

[验收口径与结果](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 7. 跨模块与 RL 运行时

每个 RL 步都经历 rollout、Actor 更新和权重交接。设备确定性和权重版本影响相同输入能否在两端复现结果。显存和主存策略则影响各阶段需要多长时间。

### 7.1 通用 BI 注册与确定性等级

同一请求并入大小不同的 batch，设备可能选择不同核。通用 BI 负责常用算子的跨批次一致性，模型代码还需要满足视觉、MoE、稀疏 Attention 等特定路径的条件。

#### 训推不一致原因

矩阵乘、归一化与归约可根据形状选择不同的计算路径。若 BI 初始化覆盖了 worker 已设置的 NPU 确定性等级，设备算子也可能再次切换。历史全专家原生实机组读到推理等级 0，验收组读到等级 3。

**修改思路**　在实际 worker 内核对 BI 注册、环境条件和设备确定性等级。以同一请求改变批大小或顺序，对照实际命中的算子和有效输出。

**推理侧修改点**

- AscendC 扩展可用时，`mm`、`matmul` 优先使用 BI 实现。Triton 可用时，也注册 `addmm`、`bmm` 和 softmax 等对应入口。
- 通用 FIA 接入 BI 入口，融合 AddRMSNorm 拆成加法和 `npu_rms_norm`。符合条件的尾轴求和用 BI 实现，显式传入 `out` 的调度器求和保留原有写回语义。
- 启动时保留 worker 已设的确定性等级 3，并核对实际读回值。

**训练侧修改点**　验收 worker 设置并读回等级 3。视觉 FIA、训练 mHC 和 BSND 稀疏 Attention 的生效条件分别在对应章节说明。

[BI 注册与求和回退](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/batch_invariant.py)

### 7.2 全量专家按归属加载

全量模型的每个 EP rank 只负责一部分专家。启动时怎样创建权重，决定了主存峰值能否落在机器可用范围内。

#### 性能较差原因

如果所有 rank 先物化一份完整专家张量，再切出自己的部分，短时间内就会同时保有大块临时权重和最终分片。即使稳定运行所需内存足够，也可能在初始化阶段遇到主存瓶颈。

**修改思路**　先决定 EP 归属，再按实际持有的专家切片分配和加载。跨训练与推理传权重时沿用这个分片语义。

**推理侧修改点**　正式加载入口按节点和 EP 归属接收权重，加载属于本地的专家分片。全量启动要能把接收分片与本地专家 ID 对上。

**训练侧修改点**　专家投影先在 meta 设备描述形状和 dtype，得到 EP 划分后再实体化并读取本地部分。更新后的导出按实际持有的分片组织，接到下一节的权重同步。

[训练加载与导出实现](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py)

### 7.3 策略更新与敏感权重同步

一次优化器更新结束后，Actor 和下一轮 rollout 需要使用同一份新策略。初始状态对齐，只覆盖了第一轮生成之前的时点。

#### 训推不一致原因

专家分片发给错误的接收 rank，或者 mHC、router、sink 等敏感参数在导出时被统一转成 BF16，都会让推理加载的策略偏离 Actor。原始权重的低位精度可能影响下一轮实际输出。

**修改思路**　保留分片归属和参数 dtype，将同步核验绑定到优化器更新后的策略版本。除了比哈希，还要用接收完成的模型实际生成下一轮。

**推理侧修改点**　每个 worker 经正式接口加载自己所属的节点及 EP 分片。按 worker 和版本核对敏感参数的接收哈希及 dtype，再唤醒模型执行 rollout。

**训练侧修改点**　按持有的分片导出专家权重，保留 mHC、router、sink 等敏感参数原精度。把导出版本和接收记录对应起来，下一轮用 6.5 的真实 loss 入口口径验证。

[训练分片导出](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [权重同步验收](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

### 7.4 推理休眠与显存复用

同一批设备先生成回答，再运行 Actor 更新。rollout 休眠负责把对应的设备分配交还给训练，下一轮生成前再完成唤醒和权重接收。

#### 性能较差原因

休眠期间可能发生数据备份、设备分配释放和同步等待。生成结束后的这些时间仍会拉长一整步。如果只看总 rollout 窗口，很容易把休眠耗时也算成逐 token 解码变慢。

**修改思路**　按实际调用边界计时，分别记录生成和调度、休眠、Actor 更新、权重同步。备份类型按相同硬件和配方对照。

**推理侧修改点**　分配器支持普通主机内存和锁页主机内存备份，训练阶段释放对应设备显存。历史原生实机对照也使用普通主机备份。休眠数据按调用前后的墙钟统计，其中包含卸载和等待。

**训练侧修改点**　RL 调度在推理完成显存交接后进入 Actor 更新。全专家自然 EOS 对照曾观察到大部分整步差值落在休眠窗口。该窗口内各子操作的贡献需要各自的分段证据。

[显存分配器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/device_allocator/camem.py)

### 7.5 Actor 主机内存策略

全量训练除了设备显存，也需要主机侧保存和搬运大量参数、梯度或优化器数据。主存策略的影响主要在训练更新阶段观察。

#### 性能较差原因

Actor 的主存访问受到进程页策略和当时内存状态影响。只看不同作业的整步耗时，容易把主存状态、计算和推理阶段的波动混在一起。

**修改思路**　把透明大页开关限制在 Actor 进程，结合相同题批、相同步号的更新耗时观察。记录同时启用的 CP 本地评分、激活重算等条件。

**推理侧修改点**　推理进程按本身的主机备份和休眠配置执行，计时覆盖生成与休眠两个边界。

**训练侧修改点**　Actor 支持关闭本进程透明大页。85 步自然 EOS 配方同时启用了该选项、CP 本地评分和关闭整层重算。归档的组合结果对应这些实际开关。要得到透明大页单项秒数，需要相同配方下的单变量配对。

[Actor 内存开关](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [运行时性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

### 7.6 整层激活重算

激活重算控制反向时怎样得到所需的前向中间状态。开重算会减少需要留下的激活，反向到对应层时重新执行前向。

#### 性能较差原因

全 40 层重算会在训练更新里重复大块计算。关闭后可以省去这部分工作，但前向激活要多占一段 HBM，因此需要一起看墙钟和峰值显存。

**修改思路**　在有显存余量的配方上关闭整层重算。同题比较 Actor 更新耗时，并采样该阶段最高单卡显存。推理与训练分时共用设备，最好按阶段解释各自峰值。

**推理侧修改点**　rollout 阶段提供生成时间和显存交接边界，重算配置由 Actor 读取。

**训练侧修改点**　最终性能配方关闭整层激活重算。全量长序列组合对照中，CP 本地评分、关闭 Actor 透明大页和关闭整层重算一起启用后，训练更新阶段从 76.73 秒降到 65.75 秒。三个采样节点的最高单卡训练显存从 57,814 升到 83,942 MiB。匹配其余配置、只切换重算的 R181 → R19 对照中，后面三个同题步的训练更新从 69.85 降到 65.75 秒。

[长序列性能与显存实测](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 8. 复核与消融

从 loss 入口看到位差时，可以沿数据流找出**第一个不同的中间值**。下面的顺序适合固定同一条图文历史做逐项核对。

1. **输入与版本。** 核对原图、展开 ID、图像跨度、回答 token、回答 mask 和策略版本。输入及权重都对应到同一条样本后，再进入逐层比较。
2. **Attention。** 先对比位置和 RoPE 后的 Q/K，再读回刚写入的 KV 槽。确认索引器选中的历史 ID，最后比较主 Attention 的输出。读键、写槽、打分和 Attention 前向各有不同的核验点。
3. **mHC 和 MoE。** 先比 mHC pre/post 的有效行。MoE 从 router 的 ID 与权重开始，再固定每个专家的未加权槽，对照通信回收和最终合并。
4. **评分与更新。** 对齐有效输出词表、下一词标签和回答掩码，从真实 loss 入口提取分数。至少核对一次实际更新和权重同步后的下一轮生成。

做性能归因时，先写明两组的代码版本和启用的改动。模块消融使用同一个原生起点，单项优化配对使用同一个已对齐实现切开关。涉及 BF16 主 KV 和训练式 Indexer 时，还需记录主 KV 与 index K 的 dtype、页布局、实际命中的算子，以及是否依赖成组切换。计时写明设备数、输入与输出的实际长度、每步轨迹和所取步号。

固定历史服务可以在相同 token 上比较推理。真实在线 RL 另外记录 rollout、Actor 更新、权重同步与整步墙钟，必要时再拆出休眠。算子设备时间和在线墙钟各有自己的计时范围，组合收益按组合报告。

[性能复盘](DeepSeek%20V4.1%20Flash%20性能优化.md) · [适配时间线](训推一致性实践-适配时间线.md)
