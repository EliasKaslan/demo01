# DeepSeek V4.1 Flash RoPE 一致性与性能优化

在四卡 Top32 CountBenchQA 固定 1K→2K 实验中，训练式 RoPE 从未融合切到融合后，稳态 rollout 从 **53.71 降到 47.95 秒/步**，减少 **5.76 秒（10.72%）**。优化把推理侧多条张量操作合进一个 Ascend Triton 核，沿用训练式位置系数、FP32 运算顺序和 BF16 舍入规则。

## 1. 1127 原生基线

**位置系数。** 推理侧按原有 YaRN 公式计算频率。例如插值分支使用 `1 / (factor * pos_freqs)`。将位置与频率做外积后，在设备上分别计算 `cos` 和 `sin`，再缓存给各层用。

**应用旋转。** `DeviceOperator.apply_partial_rotary_inplace` 调用 Ascend 自定义算子 `torch.ops._C_ascend.inplace_partial_rotary_mul`。算子以 `interleave` 模式处理指定切片，将相邻的偶数维和奇数维当作一对，旋转后直接写回。Attention 输出需要逆旋转时，使用相反符号的 `sin`。

**对齐的原因。** 训练侧的 YaRN 插值先算 `1 / pos_freqs`，再除以 `factor`，位置表使用 CPU 上的 `torch.polar`。两套公式在实数上等价，实际使用的 FP32 中间舍入顺序和三角函数实现却有差异。即使同一个 token 使用相同位置索引，查到的系数也可能出现末位差。对齐覆盖了系数生成和应用旋转两处。

## 2. 优化前的训推对齐版

### 2.1 使用训练式位置表

推理初始化时在 CPU 上复现训练端的频率公式和 YaRN 运算顺序。用 `torch.outer` 生成位置与频率的角度表，再用 `torch.polar` 生成复数表。将实部和虚部取作 FP32 `cos`、`sin`，按交错布局展开，搬到设备供推理查表。

### 2.2 用 PyTorch 张量操作应用旋转

1. 取出 RoPE 切片并转成 FP32，将偶数维和奇数维拆成 `left`、`right` 两路。查到的系数按元素对使用，逆旋转时对 `sin` 取负。
2. 分别计算 `left * cos - right * sin` 和 `right * cos + left * sin`，共四次乘法、一次减法、一次加法。
3. 用 `stack`、`flatten` 把两路结果交错排回原顺序，转成 BF16，再用 `copy_` 写回原张量的 RoPE 切片。

这是推理侧对齐训练侧的实现。主 Attention 的 Q、KV、输出逆旋转以及稀疏索引器的 Q、K 都有调用。多条张量操作的核启动和临时张量读写会随解码反复发生。

## 3. 优化后的 Triton 融合版

`rotate_bsnd_inplace` 启动单个 `_rotate` 核。核按 token、头和通道索引直接定位输入与系数，把一对元素读成 FP32，在核内完成旋转，再把两个 BF16 结果直接写回原地址。单独的交错拼接、转类型和回写因此并入了这次核调用。

为了保持逐位一致，核内使用原有 FP32 `cos`、`sin`，对逆旋转采用相同的符号规则。编译时设置 `enable_fp_fusion=False`，保留分开的 FP32 乘法和加减及其舍入。最终以 `rtne` 按最近偶数舍入写回 BF16。

两个开关的共有前缀为 `VLLM_ASCEND_DSV41_`。

| 路径 | 训练式开关<br>`TRAINING_ROPE` | 融合开关<br>`FUSED_TRAINING_ROPE` |
| --- | ---: | ---: |
| 1127 原生 | 0 | 0 |
| 对齐未融合 | 1 | 0 |
| 对齐融合 | 1 | 1 |

融合入口检查 Triton 可用性、BF16 输入、末维连续、旋转区间为合法偶数宽度，以及系数表的形状和步长。满足条件时走 Triton，其余对齐输入继续走第 2 节的张量实现。

## 4. 性能与数值验证

### 4.1 四卡固定负载

BF16 Top32 CountBenchQA，实长输入 1,024、输出 2,048，每步 16 条轨迹。训练 TP1 / FSDP4 / EP4 / CP4，推理 TP1 / DP4 / EP4。各跑四步，以下取第 2–4 步平均。耗时单位为秒/步。

| 版本 | Rollout | Actor | 权重同步 | RL 整步 | 输出<br>token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| C00 · 1127 完整原生 | 49.02 | 318.13 | 6.89 | 374.04 | 668.5 |
| C03 · 原生 RoPE 对照 | 47.76 | 92.44 | 6.96 | 147.16 | 686.1 |
| C04 · 训练式 RoPE，未融合 | 53.71 | 111.58 | 6.25 | 171.54 | 610.1 |
| C05 · 训练式 RoPE，融合 | **47.95** | 90.92 | 6.30 | 145.18 | **683.3** |

C03–C05 共有输出词表屏蔽与视觉改动。C03 到 C04 加入训练式 RoPE 后，rollout 增加 **5.95 秒**。C04 和 C05 共用 vLLM Ascend 提交 `0d1522874`，切换融合开关后收回 **5.76 秒**，约为前述增量的 **96.7%**。C05 比这组原生 RoPE 对照慢 **0.20 秒/步**，两组的暖步范围重叠。C00 提供整套 1127 原生性能参照，Actor 与整步墙钟波动较大，RoPE 收益以 C04 与 C05 的 rollout 配对为准。 [四卡递增实测汇总](DeepSeek%20V4.1%20Flash%201127%20%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94%E4%B8%8E%E9%80%92%E5%A2%9E%E5%AE%9E%E9%AA%8C%EF%BC%88%E5%A4%87%E4%BB%BD%EF%BC%89.md#2-逐改动整步耗时)

### 4.2 单算子与在线验收

早期同卡 ACL 图回放微测中，单次旋转的典型耗时如下。完整九组形状的融合和未融合输出 BF16 位差均为 0。

| Token 数 | 头数 × 头维 | 未融合 μs | 融合 μs |
| ---: | ---: | ---: | ---: |
| 1 | 1 × 512 | 11.12 | 2.51 |
| 4 | 64 × 512 | 20.30 | 4.55 |
| 16 | 64 × 512 | 28.06 | 11.03 |

此前的同机八卡 CP1 实验也做了四步严格在线验证。融合与未融合两版各核验 **281,715 个有效 FP32 logprob，训练与推理逐位一致**，384 条轨迹的输出和分数逐条吻合。该轮 rollout 从 **113.73 降到 108.77 秒/步**。四卡 CP4 的 C04、C05 耗时来自单独运行的性能计时场，逐位审计在上述严格场执行。

八卡 CP4 的 1127 固定负载实验中，完整原生、未优化完整一致版、三项优化组合的 rollout 分别为 **50.75、98.80、91.76 秒/步**。三项组合包含融合 RoPE、融合分页读键和收窄索引候选，**7.04 秒/步**是三项合计收益。 [八卡与四卡性能归档](DeepSeek%20V4.1%20Flash%201127%20%E6%80%A7%E8%83%BD%E5%AF%B9%E6%AF%94%E4%B8%8E%E9%80%92%E5%A2%9E%E5%AE%9E%E9%AA%8C%EF%BC%88%E5%A4%87%E4%BB%BD%EF%BC%89.md#1-模块级训练与推理耗时)

## 5. 代码入口

- **系数表**　`vllm_ascend/ops/rope_dsv4.py` 中的 `ComplexExpRotaryEmbedding`。
- **旋转分派与未融合实现**　`vllm_ascend/device/device_op.py` 中的 `apply_partial_rotary_inplace`。
- **融合实现**　`vllm_ascend/ops/triton/dsv41_training_rope.py` 中的 `rotate_bsnd_inplace` 和 `_rotate`。
- **训练参考**　FSDPTurbo 的 `fsdp_turbo/models/deepseek/deepseek_v41/layers.py` 中的 `precompute_freqs_cis` 和 `apply_rotary_emb`。 [Attention 改动章节](DeepSeek%20V4.1%20Flash%20%E4%BB%A3%E7%A0%81%E6%94%B9%E5%8A%A8%E5%AF%B9%E7%85%A7%EF%BC%88%E7%AB%A0%E8%8A%82%E7%89%88%EF%BC%89.md#2-attention)
