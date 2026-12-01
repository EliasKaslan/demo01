# DeepSeek V4.1 Flash Top32 八模块性能对照

40 层 BF16 Top32，CountBenchQA 每步 2 题 × 8 条。每条实长 1,024 输入 token 和 512 输出 token，忽略 EOS。训练 TP1 / FSDP4 / EP4 / CP4，推理 TP1 / DP4 / EP4。
十组均在计算柜 09 的 rack09os4 物理卡 0–3 上完成。每组完成 4 步在线 RL，表中取第 2–4 步的算术平均。相对增幅按（本组均值 ÷ 1127 基线均值 − 1）× 100 计算。

| 修改模块 | 整步耗时（秒） | 整步耗时相对原生增加（%） | Rollout耗时（秒） | Rollout耗时相对原生增加（%） | Actor耗时（秒） | Actor耗时相对原生增加（%） | 权重同步耗时（秒） | 权重同步耗时相对原生增加（%） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1127 原生基线 | 132.31 | +0.00 | 13.45 | +0.00 | 112.36 | +0.00 | 6.50 | +0.00 |
| 1201_1 完整训推一致版 | 159.65 | +20.67 | 22.42 | +66.69 | 129.19 | +14.98 | 8.04 | +23.71 |
| 视觉与图文输入 | 144.40 | +9.13 | 14.03 | +4.31 | 123.92 | +10.29 | 6.44 | -0.90 |
| Attention | 127.47 | -3.66 | 14.93 | +11.00 | 106.23 | -5.46 | 6.31 | -2.92 |
| mHC 与残差 | 147.02 | +11.11 | 15.89 | +18.16 | 124.48 | +10.79 | 6.64 | +2.20 |
| FFN / MoE | 124.50 | -5.91 | 16.18 | +20.28 | 101.95 | -9.27 | 6.37 | -2.02 |
| 输出词表 / LM Head | 120.09 | -9.24 | 13.52 | +0.53 | 100.83 | -10.26 | 5.73 | -11.77 |
| 采样与 Actor logprob | 140.09 | +5.88 | 13.81 | +2.64 | 119.75 | +6.58 | 6.53 | +0.53 |
| 全局 BI 与确定性 | 131.08 | -0.93 | 13.54 | +0.62 | 110.87 | -1.32 | 6.66 | +2.54 |
| RL 运行时与权重同步 | 168.94 | +27.68 | 13.53 | +0.61 | 147.74 | +31.49 | 7.66 | +17.89 |

## Rollout 优化目标

- FFN / MoE，Rollout 耗时增加 20.28%。
- mHC 与残差，Rollout 耗时增加 18.16%。
- Attention，Rollout 耗时增加 11.00%。
- 视觉与图文输入，Rollout 耗时增加 4.31%。

表中单模块行衡量该模块在 1127 配置中的独立开销。mHC 的活行分派还受 Rollout 确定性等级 3 控制。Top32 权重没有 Engram 层。完整对齐版同时启用这些模块和运行条件。

完整对齐版的 Rollout 均值比 1127 增加 8.97 秒。同一组暖步中，最慢请求的生成窗口均值从 11.62 秒增至 19.79 秒，增加 8.17 秒。RL 运行时与权重同步组主要增加了 Actor 耗时，Actor 均值增加 31.49%，Rollout 增加 0.61%。

## 版本

- 1127 原生基线使用 fsdp_turbo `936583ced05ab3e00aa5790054546215d9c838af`、verl `eea0aa6f5df3a1088c2cf85e1004325940041411`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `86d4567dfa373c8bb8781737cceec29f1d4d5d05`。
- 1201_1 完整训推一致版使用 fsdp_turbo `0eee77ab28bb8bf088dede4fd25a3d25015c1a16`、verl `31302d69b0a74ce3128a028b3de6f7e6ba0e0d7a`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `8d831eaa85893ebb0df0b3c3aa5a8fcbf85b3d22`。
- 视觉与图文输入使用 fsdp_turbo `80f1c645f673e64465941885dece2e98d8afcced`、verl `aa37f657591124c5e1923b94098d80b0bcf18ce2`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `07db8d7c0b39e40e6c71229783bad4344ed11de6`。
- Attention使用 fsdp_turbo `d76f88399d07a555a0aadce45ccc74842cda4cb4`、verl `e07ee85b73b982db7a4f1286224741fd40a3ee3e`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `6647d55f106f50dc2be83ca6394cac4dbce99120`。
- mHC 与残差使用 fsdp_turbo `d043e5e674351e9eaf7f2dbf4c5cd90b790a170d`、verl `eea0aa6f5df3a1088c2cf85e1004325940041411`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `2a44cd871c71f2dedd343f9ae28193c5b10894d5`。
- FFN / MoE使用 fsdp_turbo `88834727c7e9feee5554c45e724a661a70d1ab05`、verl `9f769e614f7da0f894b4e579001602f4e6d072d7`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `524c6814fa39aa5ad64070d587899d5fb292c25f`。
- 输出词表 / LM Head使用 fsdp_turbo `936583ced05ab3e00aa5790054546215d9c838af`、verl `c161cc886b7b91bc65da1797dd90452404b81b31`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `41e41036477fdc7f0b8960d5a725099661542b77`。
- 采样与 Actor logprob使用 fsdp_turbo `936583ced05ab3e00aa5790054546215d9c838af`、verl `9bfab68df592755084a84cf1154e60e51567560f`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `86d4567dfa373c8bb8781737cceec29f1d4d5d05`。
- 全局 BI 与确定性使用 fsdp_turbo `936583ced05ab3e00aa5790054546215d9c838af`、verl `c09c6776f58b85e5dc815212cc4d047b028a14da`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `fb3635ffb87dabc97e5e264e91f2955055e0b7be`。
- RL 运行时与权重同步使用 fsdp_turbo `778fbf12e6788bf81d81040be63ac8350c1d9b2e`、verl `24b5f4b552f7d5486440c47ffc053f8825a73043`、vllm `fd46ca5adaee11331a4c2f1b74483fef491f03cf`、vllm_ascend `c18911578363090af32727e0cf37b7fcdcfb95d0`。
