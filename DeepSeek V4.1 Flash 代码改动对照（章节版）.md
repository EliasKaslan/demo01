# DeepSeek V4.1 Flash 训推一致性改动点梳理

## 概览

本文按模块展开老基线到 **2026 年 11 月 27 日全专家训推一致验收版**的改动。

- 模型有 40 层、384 个路由专家，每个 token 选择 6 个专家。
- 验收使用 8 机 64 张 Ascend 950DT，训练为 TP1 / FSDP64 / EP64 / CP4，推理为 TP1 / DP64 / EP64。
- 自然 EOS 的 CountBenchQA 在线 GRPO 连续更新 85 步，共核对 122,341 个有效位置，原始 FP32 logprob 位差为 0。

每次评分比较都绑定同一策略版本、图文输入和已生成的回答 token。rollout 保留生成时的分数，Actor 用自身 logits 独立评分，并从实际 loss 入口取值核对。

- **BI** 指同一请求换批或换序时的批次不变性。
- **PD** 指同一段历史分别走 prefill 和逐词 decode 时的评分一致性。

原生实机对照组与验收组共享部分加载、CP4 Actor 接入和测量代码，源码差异与实机组之间的开关差异需要分别读。

- FSDPTurbo 对照 [基线 `26542a1`](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/tree/26542a18060d72a7346571ed69da980938023578) 与 [验收版 `6bbc8de`](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/tree/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e)。
- verl 对照 [基线 `8f89a4f6`](https://gitcode.com/EliasKaslan/dsv41-verl/tree/8f89a4f63415e3c744cb69652011f420bf488219) 与 [验收版 `48b8a2a2`](https://gitcode.com/EliasKaslan/dsv41-verl/tree/48b8a2a25d9deb41ac072d5282be01b8c9fedaea)。
- vLLM Ascend 对照 [基线 `fd4be4dbc`](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/tree/fd4be4dbcf751fcff0dd99d18389caf40680e9e7) 与 [验收版 `a45fc71d`](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/tree/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3)。


| 模块                    | 子模块                         | 修改原因                                               | 修改思路                                                    |
| ----------------------- | ------------------------------ | ------------------------------------------------------ | ----------------------------------------------------------- |
| 视觉与图文输入          | 图文前缀                       | 训推不对齐<br />图像跨度或回复起点不同                 | 对齐原图和展开后的 ID<br />保留实际回答 token               |
| 视觉与图文输入          | 视觉投影<br />与注意力         | 训推不对齐<br />视觉算术入口不同                       | 推理投影向训练对齐<br />冻结视觉注意力复用推理 BI           |
| Attention               | RoPE                           | 训推不对齐<br />位置与旋转舍入不同                     | 统一全局位置与频率表<br />按训练顺序旋转和舍入              |
| Attention               | KV 页与<br />索引键精度        | 训推不对齐<br />量化改变历史 KV 与索引键               | 主 KV 与索引 K 用 BF16<br />保留分页读写                    |
| Attention               | 稀疏索引器                     | 训推不对齐<br />打分与候选规则不同                     | 用训练式 FP32 打分<br />对齐候选和 Top-K 顺序               |
| Attention               | 单行写槽<br />与物理行取键     | 写槽有 PD 位差<br />旧取键搬运开销大                   | 单行写入用绝对物理槽<br />按物理行索引读取键                |
| Attention               | 训练 CP4<br />稀疏注意力       | 训推不对齐<br />分段会影响可见窗口                     | 汇集跨段 KV 前缀<br />BSND SparseFlashMLA<br />对齐可见窗口 |
| mHC                     | 残差混合算术                   | 训推不对齐<br />归约与舍入位置不同                     | 推理复用训练式前后处理                                      |
| mHC                     | 小批行数                       | 性能开销<br />解码计算过多填充行                       | 满足条件时减少物理行数<br />保留训练式算术                  |
| MoE                     | 路由、激活<br />与专家权重     | 训推不对齐<br />路由和激活顺序有差异                   | 对齐专家选择与归一化<br />对齐 SwiGLU 截断与缩放            |
| MoE                     | 通信与加权合并                 | 训推不对齐<br />跨卡累加和舍入顺序不同                 | 固定 AllGather 分派<br />回收未加权槽后按序加权             |
| MoE                     | 训练空专家分片                 | 训推不对齐<br />本地空分片改变非空合并                 | 分别检查排列与逆排列<br />非空合并保留融合路径              |
| Engram                  | 第 1、14 层门控                | 训推不对齐<br />门控归约顺序不同                       | 复用训练式 FP32 门控<br />显式固定末轴归约                  |
| 输出、采样<br />与评分  | 有效词表<br />与采样轨迹       | 占位词改变评分分母<br />采样分叉造成历史错配           | 同步屏蔽输入专用词<br />记录种子和实际 token                |
| 输出、采样<br />与评分  | Actor 已选<br />token 评分     | 训推不对齐<br />评分实现有 FP32 末位差                 | Actor 复用 vLLM V2 评分<br />配套一阶反向                   |
| 输出、采样<br />与评分  | CP 本地评分<br />与验收        | 完整 logits 跨卡开销大<br />bypass 可能掩盖 Actor 位差 | 分段算分后汇集<br />在真实 loss 入口独立核验                |
| 跨模块与<br />RL 运行时 | BI 与确定性                    | 训推不对齐<br />批形状改变算子路径                     | 启用框架 BI 及模型适配<br />核验 worker 确定性等级          |
| 跨模块与<br />RL 运行时 | 参数加载<br />与更新同步       | 全量专家加载主存峰值高<br />分片或精度错配影响下一步   | 按 EP 归属加载和导出<br />校验敏感参数与策略版本            |
| 跨模块与<br />RL 运行时 | 显存复用、重算<br />与主存策略 | 休眠和重算占用墙钟<br />受显存和主存约束               | 分阶段计时与复用显存<br />按容量配置主存与重算              |

## 目录

- [1. 视觉与图文输入](#1-视觉与图文输入)
- [2. Attention](#2-attention)
- [3. mHC](#3-mhc)
- [4. MoE](#4-moe)
- [5. Engram](#5-engram)
- [6. 输出、采样与评分](#6-输出采样与评分)
- [7. 跨模块与 RL 运行时](#7-跨模块与-rl-运行时)
- [8. 复核与消融](#8-复核与消融)

## 1. 视觉与图文输入

### 1.1 图文前缀与回答起点

让 Rollout 和 Actor 对同一条逻辑请求重建相同的图文序列。

#### 训推不一致原因

模板里的换行、图片预处理或占位符展开不同，会改变图像跨度、输入 token ID 或回答的起点。即使 tensor 形状能对齐，按不同序列位置取得的 logprob 也会失去可比性。

#### 修改思路

先核对原图、展开后的输入 ID、图像跨度和回答起点，再比较视觉张量与模型输出。用实际采到的回答 ID 固定训练重放的 token 历史。

#### 推理侧修改点

rollout 按逻辑请求传递图文输入，关联展开后的输入与实际生成的回答 ID，供训练方回放同一条序列。

#### 训练侧修改点

数据集和 Actor 保留原图、视觉跨度、token 类型及回复位置。切微批、整理 batch 或恢复输入时，同时维护这些字段与 processor 元信息的对应关系。

### 1.2 视觉线性投影

缩小视觉编码器进入主干模型之前的 BF16 位差。

#### 训推不一致原因

patch 投影、QKV、Attention 输出投影和视觉 MLP 在两端可经过不同的线性后端。相同权重和输入经不同的实现分派，可能产生不同的 BF16 输出。

#### 修改思路

**推理向训练对齐。** 核对视觉线性层的实际入口，沿用训练侧对应的线性计算路径。

#### 推理侧修改点

在对齐配置下，把相关视觉线性层从通用 `F.linear` 路径改为显式调用 `torch_npu.npu_linear`，覆盖 patch 投影、QKV、输出投影和视觉 MLP 中相应的层。 [推理视觉实现](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/vision.py)

#### 训练侧修改点

训练视觉线性提供参考路径。对照从同一份图像输入取得对应投影输出，确认位差是否在进入 Attention 之前产生。

### 1.3 冻结视觉 Attention

让训练侧视觉 Attention 的输出与推理侧批次不变路径一致。

#### 训推不一致原因

训练原融合入口是 `npu_fusion_attention`，对应 FlashAttentionScore。推理侧使用批次不变的 FIA。

两端即使使用同一组 BF16 Q/K/V 和同样的双向 mask，归约与舍入仍有差异。

#### 修改思路

**训练向推理对齐。** 在已冻结的视觉编码器上复用推理侧 BI Attention 前向，保持整张图内部的双向可见性。

#### 推理侧修改点

以推理视觉的 BI Attention 前向及其有效长度语义为参照，核对两端输入 Q/K/V 和输出。

#### 训练侧修改点

冻结视觉分支把单图 BF16 Q/K/V 整理为 TND，传入真实序列长度，调用 `torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant`。该分支覆盖冻结视觉的前向。 [训练视觉 Attention](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/vision_flash_attention.py)

## 2. Attention

### 2.1 RoPE 的位置与舍入

让同一个历史 token 在 prefill、decode 与训练 CP 分段下使用同样的位置和旋转算术。

#### 训推不一致原因

频率表、YaRN 运算顺序、位置起点及 FP32 到 BF16 的舍入时机都能改变旋转后的 Q/K。写进 KV 缓存的 K 一旦出现位差，后续 token 会继续读取它。

#### 修改思路

**推理向训练对齐。** 使用训练侧的频率和旋转顺序。推理两种执行方式都用全局位置，确保增量步与整段前向取同一个频率项。

#### 推理侧修改点

训练式 RoPE 分支按训练频率表和 YaRN 运算顺序取值，在 FP32 中执行旋转，再转回 BF16。增量 decode 用当前 token 的全局位置取 RoPE。 [推理 RoPE](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/rope_dsv4.py)

#### 训练侧修改点

使用训练 RoPE 算术作为参考。CP 按当前分段的全局起点取频率，跨段位置延续整条序列的编号。

### 2.2 BF16 主 KV 与索引键

让推理保存与训练精度相同的历史表示，同时保留分页读取和增量写入。

#### 训推不一致原因

A5 原生推理把滑窗 KV 存为带 scale 的 FP8，把压缩 KV 和索引 K 存为打包 FP4。推理取数时的反量化通常无法逐位恢复训练侧的 BF16 历史。

主 KV 的误差会进入 Attention，索引 K 的误差还可能改变入选行。

#### 修改思路

**推理向训练对齐。** 分别把主 KV 和 Indexer 使用的 K 切到 BF16。主 KV 保存 Attention 最终读取的内容，索引 K 负责决定读哪些历史行。

#### 推理侧修改点

滑窗 KV、压缩 KV 和索引 K 都使用 BF16 分页存储。

- Indexer 读取索引 K，主 Attention 通过 BF16 封装调用 CANN `sparse_flash_mla`，配套 metadata 使用 `sparse_flash_mla_metadata`。
- 封装把 KV 统一为 `PA_BBND`，按页表和有效长度组织参数。
- 纯滑窗层的压缩平面保持关闭，同时将缺省的 `cmp_ratio` 归一为 `1`。
- 实测配方的 NPU 确定性等级为 3，算子 tiling 据此选用批次一致性分支。 [缓存规格](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/cache_config.py) · [BF16 算子封装](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/attention/sparse_flash_mla.py) · [算子 tiling](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/csrc/attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp)

#### 训练侧修改点

训练 BF16 历史表示作为数值参考。训练 CP4 的 KV 仍按本地段与跨段前缀组织，融合算子如何消费这些前缀见本章的 CP4 小节。

### 2.3 稀疏索引器的打分与选行

让推理按训练算术选中同样的历史位置。

#### 训推不一致原因

量化 Lightning Indexer 与训练侧的打分精度和候选范围不同。如果两个接近的分数跨过 top-k 边界，后续 Attention 会读取不同的历史行，即使主 KV 已经是 BF16。

#### 修改思路

**推理向训练对齐。** 对齐打分、因果可见范围、候选筛选及索引最终的排列顺序。decode 图维持静态容量，真实请求长度作为动态输入参加 mask 计算。

#### 推理侧修改点

1. 用 FP32 `einsum` 计算 Q/K 点积，依次做 ReLU、乘各头权重和跨头求和。
2. 候选源层生成候选块，消费层按候选范围做 top-k，最后按历史位置排序。
3. 图回放从设备读取本步的长度、位置和页表，屏蔽填充请求及不可见键。 [训练式推理索引器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_training_indexer.py)

#### 训练侧修改点

以训练打分及候选规则为参考。CP 分支对有效 Q 按真实长度生成索引，对为分块而补齐的 Q 提供融合算子可接受的索引；补齐位置由相应掩码排除在有效评分之外。 [训练 CP 实现](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py)

### 2.4 大型 BF16 页池的单行写槽

修复只有一行更新时，decode 写入错误物理位置的边界问题。

#### 训推不一致原因

在 A5 大型 BF16 缓存池的单行 case 中，传给 `npu_scatter_nd_update_sk` 的目标是页内非零行，读回时新 KV 却出现在该页第 0 行。正确位置仍未更新。

后续 decode 与整段 prefill 看到的历史因此不同。复现已定位到旧写算子边界。

#### 修改思路

**修复推理内部 PD。** 连续缓存的单行更新改用现有 PA 行写，把页号和页内行号换算为绝对物理行。

#### 推理侧修改点

在 A5 BF16 连续页的单行分支，把原缓存按共享存储的二维视图传给 `DeviceOperator.scatter_cache`。

例如每页 128 行时，`[28, 125]` 对应绝对行 `28 × 128 + 125 = 3709`。

无效槽保留 `-1`，让图回放的占位请求跳过写入。 [分页写槽代码](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/attention/dsa_v41.py)

#### 训练侧修改点

使用同一历史的整段训练前向作为数值参照。这个修复发生在推理分页缓存的写入边界。

### 2.5 按物理行读取分页索引键

降低每次 decode 取索引 K 的开销。

#### 性能较差原因

旧二维高级索引能够读到正确的 K，但设备跟踪看到整片缓存的 `Slice` 和 AI CPU `Index`。对小批 decode 而言，这些额外访问容易盖过后面的 FP32 打分开销。

#### 修改思路

在同一存储上直接定位要读取的物理行，保持读出的值、顺序和后续选行算术一致。

#### 推理侧修改点

符合布局条件时，用 `as_strided` 为原存储建立行视图，按真实物理页步幅和页内偏移换算一维地址，再用一次单轴 `index_select` 取行。

其他布局沿用对应的读取分支。

单机 Top32 的设备及固定历史计时见性能报告。 [分页索引器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_training_indexer.py) · [分页读取性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

#### 训练侧修改点

使用训练式打分与选行结果作参照。物理行读取优化发生在推理索引键的分页访问。

### 2.6 CP4 的 BSND 稀疏 Attention

让上下文并行分段执行时，仍能用与整段前向相同的历史窗口。

#### 训推不一致原因

原生训练 CP4 已经做 `kv_allgather`。本地 Q 和汇集后的 KV 原先经 `indexed_sparse_attention`，依次执行 `gather`、`einsum`、含 sink 的 softmax 和第二次 `einsum`。

接融合算子时，如果把 CP 本地片当作独立序列，段首可见历史会缩短，改变 Attention 的实际计算范围。

#### 修改思路

**融合前向向推理对齐，分段可见性向整段训练对齐。** 每个 rank 用自己的 Q，但根据全局位置准备可见的原始 KV 和压缩 KV 前缀。

#### 推理侧修改点

推理以分页 KV、页表和压缩历史索引调用 `sparse_flash_mla`，提供参考窗口、sink 及稀疏位置语义。训练 CP 切段在训练端处理。

#### 训练侧修改点

1. 图文 embedding 融合后按压缩边界补齐并切成 CP 段。
2. 每个 rank 保留本段 Q，汇集 KV 后准备截至本段末尾的原始、压缩连续前缀。
3. BSND `sparse_flash_mla` 接收这两类 KV、压缩 top-k、滑窗和 sink，以右下对齐保留段首对前一段窗口的访问。
4. 反向保存前向输出和 softmax LSE，用同样的窗口及压缩参数调用 `sparse_flash_mla_grad`，返回 Q、KV 和 sink 梯度。 [基线 CP4](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/26542a18060d72a7346571ed69da980938023578/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [最终 CP4](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py) · [训练前反向算子](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/sparse_attention.py)

## 3. mHC

### 3.1 残差混合前后处理

对齐 Attention 和 MoE 等子层前后的残差混合算术。

#### 训推不一致原因

推理的 HcPre/HcPost 与训练的 delayed-premix 路径在归约顺序和舍入位置上有差异。原生 HcPre 的归约划分还可能随输入 token 行数改变，导致同一个 token 换批后出现末位差。

#### 修改思路

**推理向训练对齐。** 复用训练式前后处理，保留原有的训练反向依赖。

#### 推理侧修改点

前处理调用 `mhc_pre_sinkhorn_premix`，后处理调用 `mhc_post`。两处使用训练式残差混合算术。 [推理 mHC](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/batch_invariant_hc.py)

#### 训练侧修改点

训练 BI 封装按块调用融合前向，保存反向需要的状态，分别使用 `mhc_pre_sinkhorn_premix_backward` 和 `mhc_post_backward`。 [训练 mHC](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/mhc.py)

### 3.2 小批解码的物理行数

保留训练式 mHC 算术，减少单条和少量请求 decode 时处理的填充行。

#### 性能较差原因

按 128 行分块时，尾块也可能被补齐到 128 行。例如只有 4 个有效 token 的调用仍计算一个 128 行块，这个开销会在多层、每一步 decode 中重复。

#### 修改思路

在实际验证过的设备、dtype、形状及确定性条件内缩小物理行数，返回时裁剪到有效行。前处理和后处理各自判断能否走小批路径。

#### 推理侧修改点

在 A5、确定性等级 3、BF16、隐藏维 5,120、四路 mHC 等条件满足时，`mhc_pre_sinkhorn_premix` 和 `mhc_post` 的 1–15 行补至 16 行，16–3,072 行按实长执行。

其余形状走原有分块。 [小批分支](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/batch_invariant_hc.py)

#### 训练侧修改点

训练 BI 的前后处理用 128 行分块，尾块补齐后取有效行，作为本次小批 decode 对照的参考算术。 [训练分块](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/ops/npu/mhc.py)

## 4. MoE

### 4.1 Router 输入、专家选择与权重归一化

让同一个 token 选中相同专家，并给这些专家相同的权重。

#### 训推不一致原因

RMSNorm 后何时转 BF16、gate 用什么精度、路由偏置在哪一步参与，以及 top-k 后如何归一化，都会影响专家 ID 或最终权重。只比较专家 ID 会漏掉权重差异。

#### 修改思路

**推理向训练对齐。** 按顺序比较 router 的输入位型、门控分数、专家 ID 和归一化后的权重。

#### 推理侧修改点

对齐 RMSNorm 后的 BF16 舍入与 FP32 gate。

适用的常规路由分支按训练式 sqrt-softplus 打分，用加偏置的分数选 top-k，再按入选 ID 从原始分数中取权重，使用 `aten.sum.dim_IntList` 做归一化。 [推理 router](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/fused_moe/router/fused_topk_router.py)

#### 训练侧修改点

训练 gate、top-k 与归一化顺序作为参照。把专家选择和权重先对齐，再比较 grouped GEMM、激活及合并。

### 4.2 SwiGLU 截断与共享专家缩放

对齐选中专家之后的前向算术。

#### 训推不一致原因

即使专家 ID 和权重相同，SwiGLU 的截断发生在 BF16 还是 FP32、激活后何时转回输入 dtype，以及共享专家的加权和缩放顺序，都可能改变最终专家输出。

#### 修改思路

**推理向训练对齐。** 先比较单个专家或共享路径的输出，再比较带权合并结果。

#### 推理侧修改点

对应的 dense/shared 分支以 FP32 执行截断和 SwiGLU，适用分支调用 `npu_swiglu`，随后转回输入 dtype。共享专家的加权顺序也按训练方式对齐。 [截断与激活](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/activation.py)

#### 训练侧修改点

训练激活和共享专家算术提供参照，专家矩阵乘沿用分组 GEMM。对照时固定输入和路由，核对合并前的专家结果。

### 4.3 专家分派和槽位加权合并

让两端在跨卡通信之后按相同的专家槽位顺序计算每个 token 的输出。

#### 训推不一致原因

原生推理可能按 batch 形状切换分派路径。若先在各卡求浮点加权小计，再跨卡归约，累加顺序和舍入点会随专家分布变化。训练侧在分派回收之后按原槽序合并。

#### 修改思路

**推理内固定分派，并向训练对齐加权顺序。** 先按槽位传回每个专家尚未加权的输出，再按训练次序做一次 FP32 加权合并。

#### 推理侧修改点

1. 使用 AllGather 分派。每个 token 的 6 个专家各有一个槽，非所属 rank 在该槽填零。
2. 用 BF16 数据的原始位模式做整数 ReduceScatter，恢复未加权的专家槽后，以 `npu_moe_token_unpermute` 按原序做 FP32 加权，最后转回 BF16。 [推理槽位合并](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/ops/dsv41_graph_moe.py)

#### 训练侧修改点

训练沿用 AllToAll 分派和回收，最后在 token 来源 rank 合并。空专家分片如何保住同一合并算术，见下一节。 [训练分派器](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/blob/6bbc8ded3644618ae30e954db0ac78bc4ff7e13e/fsdp_turbo/distributed/expert_parallel/dispatcher.py)

### 4.4 训练端的空专家分片

让收到零个本地专家 token 的 rank 仍能正确合并从远端返回的结果。

#### 训推不一致原因

本地专家收到了零个 token，来源端仍可能有非空的返回结果。旧分支用前一个空输入条件连带切换了后一个非空 `unpermute`，导致加权走 eager 算术并引入位差。

#### 修改思路

**修复训练侧边界。** 让每一次排列或逆排列根据自己的索引判空，保住非空输入的融合加权路径。

#### 推理侧修改点

推理的槽位合并提供需要对齐的加权次序。空专家触发与修复在训练分派器上验证。

#### 训练侧修改点

在融合配置下分别检查 `npu_moe_token_permute` 与 `npu_moe_token_unpermute` 的索引。只有对应索引为空时才走该操作的 eager 路径。

双卡反例在修复前有 5,026 / 14,848 个 BF16 输出字不同，修复后输出、输入梯度和路由梯度逐位一致。 [训练修复提交](https://gitcode.com/EliasKaslan/dsv41-fsdp-turbo/commit/191bd21) · [反例复核说明](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 5. Engram

### 5.1 第 1、14 层门控

对齐全专家模型两层 Engram 的门控乘积与归约。

#### 训推不一致原因

原推理融合点积与训练的归约顺序有差异。启用全局 BI 后，普通 `Tensor.sum` 也可能被重新分派。

真实权重探针分别比较了两层各 368,640 个 BF16 元素，在第 1 层和第 14 层观察到 4 和 23 处位差。

#### 修改思路

**推理向训练对齐。** 固定门控乘积、末轴归约、缩放和符号处理的顺序。

#### 推理侧修改点

在 FP32 下构造门控乘积，显式调用 `aten.sum.dim_IntList` 做末轴求和，随后按训练次序做缩放、带符号幅度处理和 sigmoid。 [Engram 计算](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/engram/common.py)

#### 训练侧修改点

训练门控算术作为参考。全量权重加载恢复对应两层，主存 Engram 查找表冻结。该项的证据来自带 Engram 的全量模型和真实权重探针。 [全量模型报告](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 6. 输出、采样与评分

### 6.1 有效输出词表

让两端在相同的可生成 token 集合上归一化。

#### 训推不一致原因

输入可以含图片占位符。这个位置若参与输出 softmax，就会改变普通文本词的分母。即使最终采到了同一个文本词，它的 logprob 也可能不同。

#### 修改思路

两端保留同一个输入占位语义，在输出和评分时屏蔽同一个输入专用词。

#### 推理侧修改点

在 `compute_logits` 屏蔽该配方的图片占位 ID `129264`，将对应 logit 设为负无穷。 [推理词表掩码](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/models/deepseek_v41/vl_model.py)

#### 训练侧修改点

Actor 对同一个占位词使用相同输出掩码。计算 entropy 时，该词贡献按零处理，避免出现非有限值。

### 6.2 采样轨迹与固定历史重放

让逐 token 比较来自同一个逻辑请求和同一条已选轨迹。

#### 训推不一致原因

请求随机数状态随请求组织变化时，采到的 token 可能不同。自回归历史随后分叉，之后的 logprob 就对应不同条件分布。这里的差异来自比较对象错配。

#### 修改思路

按逻辑请求记录采样种子和实际 token。定位算子位差时固定图文前缀和已选历史，质量评估再使用实际采样结果。

#### 推理侧修改点

rollout 用逻辑请求粒度的种子驱动采样，保留实际生成的回答 ID 与原始分数。

#### 训练侧修改点

Actor 按 rollout 返回的 token 与回答位置评分，跟踪当前策略版本，供同轨迹对照和在线验收使用。

### 6.3 Actor 的已选 token 评分与反向

让 Actor 对 rollout 选中的 token 独立打出相同的原始 FP32 分数。

#### 训推不一致原因

两端 logits 即使相同，交叉熵等价式与 vLLM 已选 token 评分的归约实现仍可能在 FP32 末位有差异。Actor 的评分还需要梯度。

#### 修改思路

**训练向推理对齐评分前向。** 让 Actor 使用自己的 logits，通过 vLLM V2 的评分入口取得分数，并提供与该前向语义配套的一阶反向。

#### 推理侧修改点

vLLM V2 的 `compute_token_logprobs` 作为已选 token 的参考评分实现，其实际生成分数保留供验收。

#### 训练侧修改点

- 将 Actor 自身 logits 与 INT64 标签交给 `compute_token_logprobs`。
- 反向以 FP32 softmax 计算 `one_hot(label) − softmax(logits)`，乘上游梯度后转回 logits dtype。 [Actor 评分和反向](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/utils/dsv41_logprob.py)

### 6.4 CP 本地评分

减少训练侧为评分而跨卡搬运整张词表 logits 的开销。

#### 性能较差原因

先汇集完整 logits 再评分，通信负载随本地 token 数和词表大小增长。最终需要拼回的量是各位置已选 token 的分数。

#### 修改思路

在评分算术对齐之后，把评分下推到 logits 所在的 CP 分段。按全局位置组织标签，只跨卡拼接评分后的结果。

#### 推理侧修改点

rollout 按实际生成位置提供逐 token 分数，作为训练汇集后的评分对照。

#### 训练侧修改点

1. 在全序列上先把标签对齐到下一个 token，再切到 CP 本地。
2. 各 rank 用本地 logits 计算已选 token 的分数，通过 `all_gather_tensor_autograd` 按序汇集，同时保留反向通路。 [CP 本地评分](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/utils/dsv41_logprob.py)

### 6.5 真实 loss 入口的零位差验收

让验收覆盖 Actor 真正参与训练的独立前向。

#### 训推不一致原因

`bypass_mode=True` 时，旧策略分数可以直接引用 rollout 分数。如果把这两个字段拿来做逐位比较，结果会恒为零，掩盖 Actor 实际前向的差异。

#### 修改思路

取两侧各自算出的 raw logprob，按同一策略、同一回答 token 和 mask 一一核对，并覆盖参数更新后的下一步生成。

#### 推理侧修改点

导出 rollout 生成时的原始 FP32 分数及对应位置，跟随本步策略版本进入对照。

#### 训练侧修改点

从实际 loss 入口取得 Actor 的带梯度评分，按回答 mask 与 rollout 逐位比较，并记录有效 token 数及位差数。 [验收口径与结果](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 7. 跨模块与 RL 运行时

### 7.1 通用 BI 注册与确定性等级

让批大小、请求顺序或模板形状变化时，仍能使用约定的确定性执行路径。

#### 训推不一致原因

随 batch 形状选择的矩阵乘、归一化与归约路径会改变浮点执行顺序。启用框架 BI 时如果覆盖了 worker 已设置的 NPU 确定性等级，设备算子也可能切换内部实现。

原生全专家实机组的推理确定性等级为 0，发布验收配方为 3。

#### 修改思路

**推理内部做批次对齐，两端核验各自的有效配置。** 沿用框架通用 BI 注册，补齐模型和调度器需要的 ABI，保证 BI 初始化与设备确定性等级配合。

#### 推理侧修改点

- AscendC 扩展可用时，`mm` 和 `matmul` 优先走 BI 实现；Triton 可用时注册 BI `addmm`、`bmm` 和 `softmax` 等。
- 通用 FIA 接入 BI 入口，`npu_add_rms_norm` 拆为加法和 `npu_rms_norm`，符合条件的末轴求和走 BI。
- 调度器使用的 `sum(..., out=...)` 保留原生写回语义。
- 初始化保留 worker 已设定的确定性等级 3。 [BI 注册与求和回退](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/batch_invariant.py)

#### 训练侧修改点

训练验收 worker 设置并读回等级 3。冻结视觉、mHC 和稀疏 Attention 的具体算子接口分别见各模块。

### 7.2 全量专家按归属加载

让 384 专家的训练启动落在可用主存范围内。

#### 性能较差原因

各 rank 先分配或物化全套专家权重，再分片保留本地部分，会抬高启动期间的主存峰值。这个问题直接影响全量模型能否在目标拓扑上拉起。

#### 修改思路

先确定 EP 归属，再分配和读取 rank 实际持有的专家切片。

#### 推理侧修改点

推理按节点和 EP 归属接收并加载对应权重分片，沿用正式权重加载入口。

#### 训练侧修改点

专家投影先在 meta 设备声明，在确定 EP 归属后物化、加载对应本地切片。导出也按持有的分片组织，以便推理端加载。 [训练加载与导出实现](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py)

### 7.3 策略更新与敏感权重同步

让下一次 rollout 和 Actor 都基于同一个刚更新的策略版本。

#### 训推不一致原因

更新后如果专家分片发送给错误的接收者，或者 mHC、router、sink 等敏感参数在导出或接收时被降为 BF16，下一次生成的模型就会偏离训练更新后的策略。

#### 修改思路

按训练分片与原始参数 dtype 导出，明确训练侧和推理侧的通信角色。对版本、分片归属和敏感参数的收发哈希做核对，再验收下一步生成。

#### 推理侧修改点

各 worker 经正式加载路径接收所属节点和 EP 分片。验收按 worker 与策略版本核对敏感参数的值和 dtype。

#### 训练侧修改点

按分片导出专家参数，保留 mHC、router 和 sink 等敏感参数的精度。将实际优化器更新后的版本及其导出结果对应到推理同步记录。 [训练分片导出](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [权重同步验收](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

### 7.4 推理休眠与显存复用

让训练更新阶段能复用推理侧释放的设备显存。

#### 性能较差原因

rollout 结束进入休眠时，设备内存备份、卸载及等待都会占用墙钟时间。保留与训练阶段重叠的推理分配也会压缩 Actor 的显存余量。

#### 修改思路

把生成、休眠、Actor 更新和同步分别计时。按同机运行时的内存需求选择主机备份内存类型。

#### 推理侧修改点

显存分配器支持选择使用普通或固定页主机内存作为休眠备份，训练期间释放相应推理显存。比较休眠耗时时按调用墙钟统计备份、卸载及等待。原生实机对照也使用普通主机内存备份。 [显存分配器](https://gitcode.com/EliasKaslan/dsv41-vllm-ascend/blob/a45fc71d241b22ce1cef6aa38c5ecf000d4534c3/vllm_ascend/device_allocator/camem.py)

#### 训练侧修改点

Actor 按 RL 调度的显存交接时机进入训练。主机内存和激活保留策略见后两节。

### 7.5 Actor 主机内存策略

将关闭透明大页的实验限制在训练 Actor 进程。

#### 性能较差原因

全量参数和优化器状态带来大量主机内存访问。Actor 更新墙钟会受到主机侧状态和内存策略影响，需要结合相同负载的配对计时判断。归档中的这项策略与 CP 本地评分等优化一同实测。

#### 修改思路

以进程级开关隔离透明大页设置，比较实际的 Actor 阶段时间。

#### 推理侧修改点

推理进程按自身的休眠和备份配置执行。阶段计时分别记录生成和休眠。

#### 训练侧修改点

Actor 支持选择关闭本进程透明大页。85 步自然 EOS 配方启用了该开关、CP 本地评分及关闭整层重算。组合结果按实际配置报告。 [Actor 内存开关](https://gitcode.com/EliasKaslan/dsv41-verl/blob/48b8a2a25d9deb41ac072d5282be01b8c9fedaea/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py) · [运行时性能记录](DeepSeek%20V4.1%20Flash%20性能优化.md)

### 7.6 整层激活重算

在显存允许时降低反向阶段的重复前向成本。

#### 性能较差原因

整层激活重算释放前向中间状态，反向时需要重新跑相应前向。它节省激活显存，同时增加训练更新的计算量。

#### 修改思路

在显存空间足够的配方上，直接保留激活给反向使用。对照同时记录训练墙钟和峰值显存。

#### 推理侧修改点

训练重算配置由 Actor 使用。推理侧保持既定的 rollout 调用和显存交接，用其阶段计时区分变化发生的位置。

#### 训练侧修改点

最终优化配方关闭整层激活重算。

- 全量长序列对照中，CP 本地评分与关闭 Actor 透明大页、关闭整层重算的组合，将训练更新阶段均值从 76.73 秒降至 65.75 秒。
- 三个采样节点测得的最高单卡训练显存从 57,814 升至 83,942 MiB。
- 这里的耗时是组合对照，显存是这些节点的观测值。 [长序列性能与显存实测](DeepSeek%20V4.1%20Flash%20全量模型训推一致性技术报告.md)

## 8. 复核与消融

复核 Attention 时，依次锁定位置、KV 写槽与读回字、选中的历史行、最后的 Attention 输出。

缓存精度与训练式 Indexer 有配置依赖，实验至少应记录实际主 KV dtype、索引 K dtype、选行规则和命中的算子。

复核 MoE 时，先固定 router 输出和未加权的专家槽，再去比较跨卡回收及加权合并。

固定历史推理、真实在线 rollout、Actor 更新和权重同步各自记录墙钟。组合调整按组合报告，单个算子的设备累计时间单列。 [性能复盘](DeepSeek%20V4.1%20Flash%20性能优化.md) · [适配时间线](训推一致性实践-适配时间线.md)
