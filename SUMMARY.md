# Qwen3-8B + DSpark 测试总结

日期：2026-11-18
工作目录：`/data/workspace/chenpengfei/dspark_longbench`

## 1. 环境与模型

- Target：`/data/hf_models/Qwen3-8B`（BF16，36 层）
- Draft：`/data/hf_models/dspark_qwen3_8b_block7`
  - `Qwen3DSparkModel`，block_size=7，target_layer_ids=[1,9,17,25,33]
  - 含 `markov_head`（rank=256）和训练好的 `confidence_head.proj`
- vLLM：本仓库 editable 安装（Python 3.12，torch 2.14+cu130），单卡 H100
- 全程使用空闲 GPU（主要是 GPU 6），测试前用 `nvidia-smi` 确认

## 2. LongBench-v2 接受长度基准

数据：`/data/workspace/chenpengfei/datasets/LongBench-v2/data.json`
选 30 条（6 个 domain，context 10k–31k tokens），官方模板 + Qwen3 chat
template（enable_thinking=False），greedy，每请求 256 token，max_model_len=40960。

| 指标 | 值 |
|---|---|
| 加权平均接受长度（含 bonus，上限 8） | **4.039** |
| draft token 接受率 | **0.434** |
| 每 prompt 接受长度 mean / median | 4.225 / 3.924 |
| min / max / std | 3.036 / 6.293 / 0.935 |
| 总 request-step | 1915 |

每步接受 0..7 个 draft 的占比：
`[0.172, 0.191, 0.139, 0.119, 0.080, 0.075, 0.052, 0.173]`
—— 明显双峰（17% 全拒、17% 全收）。

按 domain：

| domain | n | steps | 接受长度 |
|---|---|---|---|
| Code Repository Understanding | 3 | 229 | 3.362 |
| Long In-context Learning | 7 | 437 | 4.119 |
| Long Structured Data Understanding | 1 | 61 | 4.279 |
| Long-dialogue History Understanding | 7 | 372 | 4.876 |
| Multi-Document QA | 6 | 428 | 3.624 |
| Single-Document QA | 6 | 388 | 3.966 |

单请求下 adaptive verification 几乎不生效（1915 步仅 4 步 verified 7→3），
baseline 与 adaptive 的 `per_step_accepted` 完全一致。

## 3. Confidence head 校准（batch=1）

| 指标 | 值 |
|---|---|
| mean conf vs 实际接受率 | 0.822 vs 0.786（+0.036） |
| ECE(10 bins) | 0.038 |
| Brier | 0.130 |
| 预测 EL vs 实际 EL | 4.396 vs 4.039（+9%） |
| 逐 step Pearson r | 0.729 |
| 逐 prompt 平均 Pearson r | 0.961 |

- 0.9–1.0 桶校准良好（0.974→0.959）
- 0.6–0.8 桶过自信最明显（0.65→0.56、0.75→0.64）

64/256 并发下乐观更明显：逐位置 gap +0.067，ECE 0.067，
reach 预测 0.337 vs 实际 0.218。

## 4. Adaptive verification 高并发效果

120 条互不相同的短 prompt（1.8k–3.6k tokens），每请求 200 token，greedy，
fp8 KV，warm prefix cache 后测 3 次（std 很小）。

| 并发 | 模式 | wall | 吞吐 | 接受长度 | verified/drafted |
|---|---|---|---|---|---|
| 64 | baseline | 1.555 s | 8231 tok/s | 3.728 | 100% |
| 64 | adaptive | **1.377 s** | **9298 tok/s (+13.0%)** | 3.784 | 75.0% |
| 256 | baseline | 5.241 s | 9769 tok/s | 3.812 | 100% |
| 256 | adaptive | **4.572 s** | **11198 tok/s (+14.6%)** | 3.640 | 64.1% |

## 5. 269 并发：精确 batch step（加了 execute_model 计数器）

269 个提交请求、每请求 200 token、3 次重复。batch step = 引擎实际
`execute_model` 次数；decode = 其中带 spec token 的 verify 步。

| 配置 | wall | 吞吐 | batch steps (decode) | ms/batch step | ms/decode step | EL | verified |
|---|---|---|---|---|---|---|---|
| raw，无插桩 | 4.773 s | 11271 tok/s | 83 (82) | 57.51 | 58.21 | 3.639 | 63.9% |
| GPU hooks-only (lr=0) | 4.780 s | 11255 tok/s | 83 (82) | 57.59 | 58.29 | 3.639 | 63.9% |
| GPU 全校准 (budget=cal) | 4.893 s | 10995 tok/s | 85.3 (84.3) | 57.34 | 58.02 | 3.558 | 58.6% |
| GPU 混合 (budget=raw) | 4.967 s | 10832 tok/s | 84.3 (83.3) | 58.90 | 59.61 | 3.642 | 64.1% |
| Python 全校准 | 5.985 s | 8989 tok/s | 86.0 (85.0) | 69.60 | 70.42 | 3.563 | 59.2% |

相对 raw：

| 配置 | wall 变化 | batch step 变化 | 每 step 时间变化 |
|---|---|---|---|
| GPU hooks-only | +0.14% | 0% | +0.14% |
| GPU 全校准 | +2.51% | +2.8% | −0.3% |
| GPU 混合 | +4.05% | +1.6% | +2.4% |
| Python 全校准 | +25.4% | +3.6% | +21% |

注意：269 请求不是每步都同时活跃（平均每 decode step 约 182 个请求），
所以实际 batch decode step 是 82–85 个，而不是 request-step/269 的 ~56。
每 batch step 时间约 57.5 ms（不是之前误算的 86 ms）。

## 6. 逐 step / 逐 request 分析

文件：

- `step_tables.tsv` / `step_tables.md`：raw 版本，8 个代表 step
- `step_tables_calibrated.tsv` / `step_tables_calibrated.md`：校准版本，
  额外带 `raw_conf/raw_survival/raw_cond/raw_exante` 对照列

列：`call, req, sched, ver, acc, trim, reach, cond, exante, mconf, conf,
survival, raw_*`

关键统计（64 并发，3410 个 mapped request-step）：

- reach=True 743（21.8%），**reach=False 2667（78.2%）**
- 发生裁剪的 request-step：2055
  - reach=True（裁剪可能造成损失）：278（13.5%），条件损失合计 184.49
  - reach=False（裁剪损失为 0）：1777（86.5%）
- 实际条件期望损失 ≈ **2.88 draft/request**（占实际接受量 1.94%）
- 先验期望损失 5.29/request（head 乐观 + 包含未到达裁剪点的概率）
- 单 step 示例：call 3 里 req 111（ver=3, acc=3, trim=4）
  cal conf `[0.629,...,0.862]`，cond=2.094，exante=0.597；
  raw cond=2.509，exante=0.908

## 7. 在线校准

实现：每步用 target 的验证结果更新逐位置偏差
`b[j] ← b[j] + lr·(cum_mean(raw[j]-y) - b[j])`，
再把置信度改成 `clip(raw - b[j])`。

| 方案 | 校准精度 | 每 step 开销 | 269 端到端 |
|---|---|---|---|
| Python 逐 label EMA | ECE 0.066→0.030 | +21%/step | −25% |
| GPU 向量化（bias/raw/cap 全在 GPU） | ECE 0.066→0.030 | **+0.3–0.5%** | −2.5%（step 多 2.8%） |
| GPU 混合（raw 预算 + 校准 admission） | ECE 0.063→0.028 | +0.4% | −4.0%（每 step 慢 2.4%） |

- GPU 版最终 bias 与实测 `mean(raw-y)` 几乎一致；
  `mean(cal-y)` 基本在 0 附近（pos5 略过冲）
- 校准本身几乎免费，但校准后预算变小 → EL 下降 → step 数增加
- 混合模式恢复 EL/step 数，但 admission 排序更集中，每 step 变贵
- **纯吞吐最优仍是 raw**；校准后的 confidence 更适合观测/损失估计，
  或配合修正后的 cost model

## 8. Trace 与开销

- `trace_decode_step_256.json`：一个 decode step（target verify + 采样 + draft）
- `trace_draft_to_step_end.json`：draft → inter-step 调度 → 下一步 verify → step 结束
  - draft 阶段：128 kernels，13.2 ms
  - target verify step：451 kernels，48.9 ms
  - `_assign_draft_token_budget_kernel`：1 次，**0.016 ms**
- host 侧 `get_num_tokens` + `reallocate_drafts` + `record_confidences`
  ≈ 2.1 ms/step（0.83 + 0.89 + 0.35）
- Perfetto 上大量 `python_function` 是 `with_stack=True` 的堆栈记录产物，
  不是真实并行工作；inter-step 120ms 被 profiler 放大，
  生产 host/engine 约 20–30 ms/step

## 9. 核心结论

1. Adaptive verification 在高并发下有效：64 并发 +13%，256 并发 +14.6%，
   代价是接受长度小幅下降（~1–5%）。
2. Confidence head 排序好（逐 prompt r=0.96）、绝对值偏乐观
   （逐位置 +0.036~+0.067，ECE 0.038~0.067）。
3. 校准能显著改善 ECE（→0.03），但不会提升吞吐：
   预算变小 → step 数增加，端到端反而略降。
4. 大多数裁剪没有实际损失：86.5% 的被裁 request-step 在裁剪点之前
   已经拒绝；实际损失约 2–3% 的接受量。
5. Cost model 存在请求形状与 KV 长度相关的预测偏差，但不能据此断言
   它是唯一瓶颈，或 raw 的乐观恰好抵消成本偏差。续测表明，修准成本
   预测并没有稳定提高吞吐；269 请求下仍以 raw 为最佳已测方案（见 §12）。
6. GPU 在线校准本身可做到 <0.5%/step，是“几乎免费”的准确度改进；
   问题在于它会改变预算行为，而不是计算开销。

## 10. 下一步建议（优先级）

### P0：修 cost model
- 用真实序列长度/KV 长度重新 profile verify 成本（二维成本表）；
- 让 admission 排序感知序列长度，避免验证集中到长上下文 request；
- 用实测 step time 重新拟合 `argmax accepted/cost`。

### P1：真实 serving 指标 + 任务准确率
- `vllm serve` + `vllm bench serve` 测 TTFT/TPOT/P50/P99；
- LongBench-v2 上算答案准确率，确认裁剪不改变输出质量；
- 对比 raw / 校准 / 混合的真实并发表现。

### P2：校准方案改进
- 试 temperature scaling / 全局单一 bias（保序性更好）；
- 校准只用于观测/损失估计，预算路径继续用 raw；
- 在线 EMA 加 warmup/tail 抑制；
- 在 temperature>0 / probabilistic draft 下验证。

### P3：workload/模型多样性
- 非 greedy 采样；
- 不同 draft checkpoint / block size；
- 64K–128K 长上下文、全唯一 prompt（无 prefix 共享）；
- Qwen3-32B/MoE、TP/DP 多卡、512 并发；
- 对比 DFlash/EAGLE/MTP 的 adaptive verification。

### P4：工程化与可观测性
- 把 GPU 在线校准做成正式 hook（raw/cal 可配置）；
- 用单个 Triton kernel 融合 bias 更新；
- trace 增加 target forward / sampling / draft 的显式 annotation，或用 nsys；
- 生产中加入 per-step budget/verified/reach 指标。

## 11. 文件索引

脚本：
`prepare_longbench.py`、`build_short_prompts.py`、`run_eval.py`、`analyze.py`、
`run_concurrency.py`、`step_breakdown.py`、`step_breakdown_calib.py`、
`per_request_loss.py`、`run_online_calib.py`、`run_gpu_calib.py`、
`dump_step_tables.py`、`dump_step_tables_calib.py`、`profile_step.py`、
`profile_draft_step.py`

数据/结果：
`prompts.jsonl`、`short_prompts.jsonl`、`results_baseline.jsonl`、
`results_adaptive.jsonl`、`conc_*.json`、`online_calib_*.json`、
`gpu_calib_*.json`、`steps_*.json`、`per_request_loss.json`、
`step_breakdown.json`、`step_breakdown_calib.json`

表格：
`step_tables.tsv/.md`、`step_tables_calibrated.tsv/.md`

Trace：
`trace_decode_step_256.json`、`trace_draft_to_step_end.json`、
`trace_decode_step_256.summary.txt`、`*.meta.json`

## 12. P0 续测：成本模型诊断与受控测量（2026-11-18）

### 12.1 范围与方法

只扩展本目录的 `run_concurrency.py`，未修改 vLLM 正式代码。
沿用 greedy、ignore_eos、fp8 KV、warm prefix cache，每请求 200 token，
每组独立初始化模型后测 3 次。269 请求重复使用 120 条短 prompt；
长上下文组取 `prompts.jsonl` 前 16 条，10,145–24,352 token，
平均 13,905 token；该组 max_model_len=40960，其余吞吐组为 4096。
GPU 6 用于端到端对照，GPU 0 用于受控成本网格，均先确认空闲。

新增实验选项：`--cost-diagnostics`、`--profile-context-len`、
`--cost-overhead-ms`、`--cost-fit`、`--cost-grid-contexts`、`--prompts`。
CUDA 事件按完整 forward/draft 配对，运行结束统一取时；
没有 draft 的尾步不强行对齐到完整计时样本。

### 12.2 真实 step 的成本预测偏差

269 请求的默认成本诊断，按实际活跃请求数分组：

| 活跃请求组 | step 数 | 平均活跃请求 | 预测 verify | 实测 forward | 预测 draft | 实测 draft |
|---|---|---|---|---|---|---|
| 1–64 | 21 | 23.3 | 16.74 ms | 8.75 ms | 2.46 ms | 2.30 ms |
| 65–128 | 4 | 96.0 | 41.75 ms | 22.59 ms | 6.00 ms | 5.83 ms |
| 129–200 | 8 | 162.9 | 49.50 ms | 36.72 ms | 9.80 ms | 9.02 ms |
| 201–269 | 49 | 263.7 | 56.87 ms | 53.80 ms | 14.04 ms | 14.07 ms |

偏差主要在 verify，尤其是 batch 收尾阶段；draft 预测接近实测。
原成本表只有总 target token 数这个索引，而 dummy profiling 的请求数
接近 min(token 数, max_seqs)，与真实多 token/request 的验证形状不同。
因此，不能把所有偏差都归因于上下文长度，更不能直接当成边际成本偏差。

该次测量 wall=4.762 s，forward 合计 3.398 s，draft 合计 0.851 s；
剩余 wall 时间约 6.18 ms/batch step。这个差值包含 sampling、调度、
同步与其他未计时部分，不是纯 host 开销，也不等同于 profiler 的分段时长。

### 12.3 实测成本拟合与吞吐对照

实验成本模型按 FULL / non-FULL 分开拟合：

`C_verify = a + b × target_tokens + c × sum(KV_tokens)/1000`

FULL 路径按实际 capture size padding。系数对非负约束下的活跃子集
逐一做最小二乘选择；另加实测 wall residual 6.18 ms/step。
训练来源为 `cost_diag_default_269.json`；另一条运行轨迹
`cost_context2700_269.json` 用于误差验证，仍属于相同短 prompt 家族，
不应称为独立 workload 泛化。参数及来源保存在 `cost_fit_short.json`。

| 路径 | 原表验证轨迹 MAE | 拟合验证轨迹 MAE |
|---|---|---|
| FULL | 5.55 ms | 0.41 ms |
| non-FULL | 5.35 ms | 1.20 ms |

269 请求端到端对照，以下均不记录逐 step CUDA timing events：

| 配置 | wall mean ± std | 吞吐 tok/s | 相对 raw | batch steps | EL | verified/drafted |
|---|---|---|---|---|---|---|
| raw | 4.767 ± 0.006 s | 11285 | — | 82 | 3.642 | 64.2% |
| profile context=2700 | 4.755 ± 0.009 s | 11315 | +0.27% | 84 | 3.591 | 61.0% |
| 默认表 + 固定 6 ms 开销 | 4.809 ± 0.005 s | 11187 | −0.87% | 83 | 3.655 | 65.5% |
| token/KV 实测拟合 | 4.832 ± 0.004 s | 11133 | −1.34% | 83 | 3.689 | 68.1% |

初始化 profiling 本身有波动；每组内 3 次的 std 不覆盖模型重新初始化
带来的成本表变化。context=2700 的 +0.27% 不足以宣称稳定提速。
实验拟合 hook 为保留原预算对照，仍先算原预算再重选预算，存在额外
Python 工作；以上数字是当前实验实现的端到端结果。

其他 workload 的初步对照：

| workload | raw wall | 拟合 wall | 相对吞吐 | raw / 拟合 EL | raw / 拟合 verified |
|---|---|---|---|---|---|
| 64 短 prompt 请求 | 1.379 s | 1.368 s | +0.83% | 3.783 / 3.765 | 75.6% / 71.9% |
| 16 长 prompt 请求 | 1.475 s | 1.449 s | +1.78% | 3.357 / 3.454 | 93.4% / 78.6% |

长 prompt 两组都启用相同 CUDA timing hooks；拟合预测 forward 的 MAE
约 1.74 ms。上述小幅收益没有覆盖更广 workload，且默认 FP8 输出轨迹
存在差异，不能据此断言同一输出下的稳定性能收益。

### 12.4 受控 KV / 验证长度网格

已测 16/64/128/256 请求，query_len=1/2/4/6/8，
context=2700/8192/16384，共 60 个形状，每个 5 个计时样本。
每个形状先 warmup，保持请求数、query_len 和 context 不变，记录中位数。

合成 FULL graph 试验中，部分改变 KV context 的行耗时完全不变，
不能证明其捕获 attention metadata 代表期望形状。
`cost_grid.json` 已标记不可用于成本拟合；不从这些行推导生产成本。
最终可用网格为 `cost_grid_eager.json`，强制 eager target forward，
并断言每个样本的请求数/token 数与计划一致、full_cudagraph=False。

64 请求（以下形状无需复用 KV blocks）的受控结果：

| context | query_len=4 | query_len=8 | 增加 4 个 query token/request 的成本 |
|---|---|---|---|
| 2700 | 13.38 ms | 16.45 ms | 3.07 ms |
| 8192 | 22.03 ms | 24.99 ms | 2.96 ms |

固定 64 请求、query_len=4，context 2700→8192 增加约 8.65 ms；
但 query_len 4→8 的增量在这两种 context 下接近。
这说明需要区分 batch 的 KV 基础成本和额外验证 token 的边际成本，
不能简单按每个 draft 的 KV 长度线性收费或排序。

注意：eager 成本不等于生产 FULL graph 成本；小 batch 可被 host launch
开销主导。部分大 batch/长 context 的合成块表超过 cache pool，会复用
KV blocks，结果不能当作全唯一上下文 serving。记录包含 pool 大小与
每组需要的 blocks，后续应过滤复用组合，并测真实 FULL graph 请求。

### 12.5 输出与验证

- 默认 FP8、未启用 batch invariance 时，raw vs 拟合的输出差异请求数：
  269 请求为 9，64 请求为 12，16 长请求为 15。不能声称输出完全一致。
- 单独用 `VLLM_BATCH_INVARIANT=1` + BF16 KV（`--kv-cache-dtype auto`）
  复测相同 16 个长请求，raw / 拟合的全部 3200 个生成 token 完全一致。
  该验证不能替代 FP8 下的 LongBench-v2 答案准确率评测。
- 所有已完成结果满足 aggregate accepted ≤ verified ≤ drafted，
  并生成 num_reqs × max_tokens 个 token。
- `.venv/bin/python -m pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
  `26 passed in 30.49s`。
- `ruff check`、`ruff format` 和 `.venv/bin/python -m py_compile` 检查通过。

### 12.6 当前结论与后续方向

成本预测可以明显修准，但这不等于吞吐提升。269 请求仍不应替换 raw；
本轮不把实验拟合 hook 合入正式 vLLM。

下一步应先在真实请求/真实 FULL graph 上固定 KV、改变每请求 draft cap，
采集验证长度分布与 kernel/graph 桶切换，再联合验证 expected yield 和成本。
优先检查边际收益估计及 query packing，而不是直接对长 context 请求降权。
稳定输出的性能对照与 FP8 任务准确率评测仍待补齐。

本轮结果文件：
`cost_diag_default_269.json`、`cost_fit_short.json`、
`cost_raw_269.json`、`cost_context2700_269*.json`、`cost_overhead6_269.json`、
`cost_fitted_269*.json`、`cost_raw_64.json`、`cost_fitted_64.json`、
`cost_long_raw_16.json`、`cost_long_fitted_16.json`、
`cost_invariant_raw_16.json`、`cost_invariant_fitted_16.json`、
`cost_grid_eager.json`，以及对应 `cost_*.log`。

从 vLLM 工作目录复现实验示例：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py   --mode adaptive --num-reqs 269 --max-seqs 272 --max-tokens 200 --repeat 3   --cost-fit ../dspark_longbench/cost_fit_short.json --out /tmp/cost_fitted.json

CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py   --mode adaptive --num-reqs 64 --max-seqs 272 --max-model-len 40960   --max-tokens 32 --cost-grid-contexts 2700,8192,16384 --out /tmp/cost_grid_eager.json
~~~

## 13. Decode-only 五档并发对照（2026-11-18）

### 13.1 配置与计时范围

- 三组：baseline = DSpark 固定验证 7 个 draft，adaptive 关闭；
  raw = 当前原始 confidence + 原始成本表；
  fitted = token/KV 实测拟合，使用 `--fit-decode-only` 将 wall_overhead_ms 置 0。
- 并发/提交请求数 = max_num_seqs = 16/32/64/128/256。
  同一单卡 H100，所有组在空闲 GPU 6 上串行测试，greedy、fp8 KV，
  max_model_len=4096、max_num_batched_tokens=8192，每请求生成 200 token。
- 使用同一批 120 条短 prompt，取前 N 条，N>120 时循环；
  各并发输入长度平均约 2700 token。每组独立初始化，warm prefix cache
  后重复 3 次；共 15 组、45 次正式测量。
- `--decode-timing` 为 baseline/raw/fitted 安装相同 CUDA event hooks，
  只累加无 prefill 请求的 decode batch 中 target forward + draft forward。
  每次正式测量排除 1 个 prefill batch；另显式排除零 token 的空调用。
  支持无 draft 的尾步单独计入 target 时间，本轮正式测量没有此类尾步。
- 不使用端到端 wall time、wall/step 或 wall residual 评价性能；
  不计 sampling、预算选择、inter-step 调度及其他非 forward 阶段。
  CUDA event 区间在 eager 路径仍可能包含 host launch 造成的 GPU 空洞，
  不是 profiler 统计的纯 kernel duration 总和。

### 13.2 累计 decode GPU 成本

单位 ms，mean ± std；降低比例 = 1 − 该组累计成本 / baseline 累计成本，
不是端到端吞吐提升比例。

| 并发 | baseline | raw adaptive | raw 降低 | decode-only fitted | fitted 降低 |
|---|---|---|---|---|---|
| 16 | 743.47 ± 0.18 | 709.92 ± 0.04 | 4.51% | 738.46 ± 0.26 | 0.68% |
| 32 | 902.00 ± 0.36 | 820.63 ± 0.38 | 9.02% | 886.63 ± 0.82 | 1.70% |
| 64 | 1369.63 ± 1.19 | 1202.70 ± 0.97 | 12.19% | 1165.54 ± 2.63 | 14.90% |
| 128 | 2410.00 ± 1.00 | 2048.74 ± 5.09 | 14.99% | 2030.54 ± 4.75 | 15.75% |
| 256 | 4522.99 ± 4.29 | 3879.36 ± 2.22 | 14.23% | 3908.75 ± 8.07 | 13.58% |

### 13.3 每步成本与步数

以下均含 batch 收尾的较小活跃请求数步骤，不是始终满 batch。
每步 = target + draft，单位 ms；步数为真实纯 decode batch 数。

| 并发 | baseline 每步 | raw 每步 | fitted 每步 | baseline/raw/fitted 步数 |
|---|---|---|---|---|
| 16 | 9.783 | 9.725 | 9.979 | 76 / 73 / 74 |
| 32 | 11.714 | 11.723 | 11.367 | 77 / 70 / 78 |
| 64 | 17.787 | 16.939 | 16.416 | 77 / 71 / 71 |
| 128 | 29.753 | 25.609 | 25.068 | 81 / 80 / 81 |
| 256 | 55.158 | 47.893 | 48.256 | 82 / 81 / 81 |

target / draft 分解，单位 ms/step：

| 并发 | baseline target/draft | raw target/draft | fitted target/draft |
|---|---|---|---|
| 16 | 7.758 / 2.024 | 7.686 / 2.038 | 7.889 / 2.090 |
| 32 | 9.402 / 2.312 | 9.367 / 2.356 | 9.038 / 2.329 |
| 64 | 14.424 / 3.364 | 13.472 / 3.467 | 12.987 / 3.429 |
| 128 | 24.305 / 5.448 | 20.018 / 5.591 | 19.433 / 5.635 |
| 256 | 45.366 / 9.792 | 37.969 / 9.924 | 38.365 / 9.892 |

### 13.4 接受长度与局限

| 并发 | baseline EL | raw EL | fitted EL | raw verified/drafted | fitted verified/drafted |
|---|---|---|---|---|---|
| 16 | 3.761 | 3.639 | 3.651 | 98.9% | 74.8% |
| 32 | 3.770 | 3.761 | 3.576 | 80.1% | 68.6% |
| 64 | 3.728 | 3.785 | 3.684 | 75.5% | 64.7% |
| 128 | 3.835 | 3.575 | 3.473 | 58.8% | 52.8% |
| 256 | 3.812 | 3.640 | 3.690 | 64.0% | 66.9% |

- baseline verified/drafted 均为 100%；所有组 accepted ≤ verified ≤ drafted，
  输出长度为 N × 200；所有 forward 步都有计时记录，汇总与逐步累加一致。
- 未启用 batch-invariant。各并发 raw / fitted 相对 baseline 的输出差异
  请求数依次为：16→16/16，32→10/31，64→64/64，128→128/128，256→19/12。
  其中部分组首个差异较早，不能未经验证就一律归因于数值舍入。
  这些数字描述相同输入/输出 token 配额下的实际轨迹成本，不能宣称
  相同输出或任务质量下的性能提升；上一轮 BF16 确定性验证不覆盖
  本轮所有并发及零 wall 成本预算。准确率/差异原因不在本轮计时范围内。
- baseline 与 adaptive 的图执行路径会不同；这是当前配置的实际执行差异。
  每组内重复 std 不覆盖重新初始化 cost profiling、workload 与环境变化。

### 13.5 结论与验证

1. raw adaptive 在五档并发的累计 decode 成本均低于固定七 draft baseline，
   64–256 并发降低约 12–15%，主要来自 target verify 成本降低。
2. 零 wall 拟合相对 raw：16/32 并发分别更贵 4.02%/8.04%；
   64/128 并发分别降低 3.09%/0.89%；256 并发更贵 0.76%。
   因此不应把它作为所有并发的统一替代。
3. 32 并发 raw 的每步成本几乎没变，累计收益主要来自更少 batch steps；
   fitted 单步更便宜但步数变多，说明不能只看 ms/step。
4. 正式 vLLM 代码未修改。本轮脚本 lint/format/语法检查通过；
   `CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
   `26 passed in 28.68s`。

结果：`decode_sweep_summary.json` 为汇总；
`decode_sweep_{baseline,raw,fitted}_{16,32,64,128,256}.json` 含完整配置、
三次重复、逐步 GPU 时间、首轮输出 token IDs，另有对应 `.log`。

从 vLLM 目录复现单组示例（N 依次取 16/32/64/128/256）：

~~~bash
N=64
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode baseline --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --out /tmp/decode_baseline.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --out /tmp/decode_raw.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --out /tmp/decode_fitted.json
~~~

## 14. 在线 confidence 校准 × decode 成本拟合（2026-11-18）

### 14.1 实验配置与实现

重新测量五组，不直接拿 §13 的历史数值作为本轮参考：

| 组别 | Confidence | 验证成本预测 |
|---|---|---|
| baseline | 不做 adaptive | 固定验证 7 个 draft |
| raw | 原始 head | 原成本表 |
| calibrated | GPU 在线逐位置 bias 校准 | 原成本表 |
| fitted | 原始 head | token/KV 拟合，wall 项=0 |
| combined | GPU 在线逐位置 bias 校准 | token/KV 拟合，wall 项=0 |

沿用 §13 的五档并发 16/32/64/128/256，同一个空闲 H100 GPU 6 串行运行。
每请求 200 token，greedy、fp8 KV、max_model_len=4096、max_seqs=N，
同一组 120 条平均约 2700 token 的短 prompt，N>120 循环取样。
warm prefix cache 后每组测 3 次，共 25 组、75 次正式测量。
64 并发的两组校准试验先验证通过后纳入本轮，其余组按并发串行测量。

在线算法：`bias[j] += 0.05 * (累计 mean(raw[j]-y) - bias[j])`，
`cal = clip(raw - bias, 0, 1)`。不是直接对单步 label 做 EMA；
bias 和累计统计从 warmup 延续到三个正式重复，不在重复间清零。
预算读延迟的 CPU calibrated confidence 副本，admission 使用当前 GPU
calibrated confidence，沿用原来的 D2H 双缓冲流程。成本拟合系数不在线更新。

复用 `run_gpu_calib.py` 的状态和更新算法，提取 `update_calibration`；
标签只包含实际 verified cap 内的接受前缀及首个拒绝，未验证位置不标负，
cap=0 与 prefill 行无标签；未观测位置不更新 bias。
更新使用固定长度 mask 而非动态 boolean gather。
所有改变限于实验目录，正式 vLLM 代码未改。

### 14.2 计时范围

只看纯 decode GPU event 区间，总成本 = target forward + draft forward +
校准新增 capacity/update/publish 三段。prefill/mixed batch 和零 token 空调用
排除；sampling、CPU 预算选择、inter-step 调度与原有 confidence D2H 不计。

- capacity：记录每请求实际 admitted cap 的 GPU 状态维护。
- update：读取前一 proposal 的 raw/cal 与验证标签，更新累计误差和 bias。
- publish：新 proposal 的 confidence 减 bias/clip，并存储 raw/cal 状态。

三段与 target/draft 计时不重叠；所有 75 次测量验证逐步分段之和等于汇总。
校准误差在测量结束后取 GPU labels，计算 ECE/Brier，不计入 decode 时间。
CUDA event 时间仍可能含 eager kernel launch 造成的 GPU 空洞，
不等于纯 kernel duration 求和，也不使用 wall 或 wall/step 推导结果。
拟合预算目标分母仍为 target verify + draft；校准开销计入本轮实测总成本，
但尚未作为显式项加入预算成本模型。这是两条现有路径的直接组合，
不是对全部校准开销重新拟合后的最优预算。

### 14.3 累计 decode 成本

单位 ms，mean ± std，包含新增校准 GPU 开销：

| 并发 | baseline | raw | 仅校准 | 仅拟合 | 校准+拟合 |
|---|---|---|---|---|---|
| 16 | 743.37 ± 0.05 | 709.41 ± 0.06 | 729.33 ± 11.86 | 738.49 ± 0.23 | 802.79 ± 3.49 |
| 32 | 901.82 ± 0.69 | 820.25 ± 0.66 | 830.62 ± 0.40 | 886.03 ± 1.06 | 956.60 ± 3.48 |
| 64 | 1368.67 ± 0.56 | 1191.40 ± 1.86 | 1213.21 ± 2.97 | 1163.01 ± 4.12 | 1231.48 ± 4.25 |
| 128 | 2411.72 ± 2.76 | 2052.80 ± 3.02 | 2063.61 ± 0.88 | 2033.43 ± 2.79 | 2066.12 ± 8.62 |
| 256 | 4520.96 ± 8.24 | 3897.66 ± 4.67 | 3929.59 ± 8.79 | 3907.65 ± 6.79 | 3929.92 ± 1.88 |

| 并发 | 组合相对 raw 成本增加 | 组合相对 baseline 成本变化 |
|---|---|---|
| 16 | +13.16% | +7.99% |
| 32 | +16.62% | +6.07% |
| 64 | +3.36% | −10.02% |
| 128 | +0.65% | −14.33% |
| 256 | +0.83% | −13.07% |

累计纯 decode batch 步数（3 次平均，可能非整数）：

| 并发 | baseline | raw | 仅校准 | 仅拟合 | 组合 |
|---|---|---|---|---|---|
| 16 | 76 | 73 | 70 | 74 | 75.67 |
| 32 | 77 | 70 | 68 | 78 | 81.33 |
| 64 | 77 | 71 | 69.67 | 71 | 73 |
| 128 | 81 | 80 | 82 | 81 | 83 |
| 256 | 82 | 83 | 84 | 81 | 83 |

### 14.4 校准开销与误差

| 并发 | 仅校准开销 ms/step | 组合校准开销 ms/step | 组合原始→校准 ECE(10 bins) |
|---|---|---|---|
| 16 | 0.418 | 0.432 | 0.0584 → 0.0293 |
| 32 | 0.419 | 0.409 | 0.0579 → 0.0353 |
| 64 | 0.428 | 0.447 | 0.0666 → 0.0465 |
| 128 | 0.446 | 0.464 | 0.0556 → 0.0415 |
| 256 | 0.553 | 0.488 | 0.0626 → 0.0427 |

ECE 为每组 3 次平均，raw/cal 比较使用同一组已观测验证标签，
不是把 raw 组与组合组不同 trajectory 的标签混算。
这些标签受裁剪/reach 选择影响，不能当成全 block 的无偏校准评价。
Brier 同样改善，详见 `cal_decode_summary.json`。

校准新增开销主要在 update（约 0.39–0.51 ms/step），capacity/publish
状态维护较小。当前实现不能沿用此前“校准 <0.5%/step”的结论：
本轮组合新增校准约占总 decode 成本的 4.1%/3.5%/2.7%/1.9%/1.0%。
该数字含本轮状态记录、标签统计与多次 GPU kernel launch，非纯数学校准算子。

以 128 并发为例：raw target=1604.67 ms，组合 target=1501.59 ms，
省约 103 ms；但 draft 448.13→526.02 ms，加上校准 38.52 ms，
最终累计 2052.80→2066.12 ms。只看 verify 会得出错误结论。

### 14.5 结论与限制

1. 在线 confidence 校准与 decode-only 成本拟合可以正确接通，校准概率
   同时进入预算和 admission，且观察到 ECE/Brier 改善。
2. 目前组合在五档并发均未优于 raw；16/32 甚至高于固定七 draft baseline。
   64/128 的最低实测成本仍是仅拟合；16/32/256 则是 raw。
   不把组合方法作为默认性能优化合入正式 vLLM。
3. 仅校准也未优于 raw。其 target 时间有降低，但 draft、新增校准及
   decode 步数变化抵消收益。后续若继续，可先融合 update kernel，
   或让校准仅用于观测/损失估计；若目标是性能，需联合检查收益估计。
4. 默认 FP8 没有 batch invariance，组合相对 raw 的首轮输出不同请求数
   在五档并发分别为 16/29/11/7/6。本轮只证明相同输入/输出配额下的
   trajectory 成本与观测校准误差，不证明相同输出或任务质量下的效果。
5. GPU 原始验证标签与最终 request metrics 口径不同：scheduler 会忽略
   已结束/陈旧请求的异步输出，因此 GPU 正标签总量可大于请求 accepted
   总量。不能用二者必须相等来验证校准；本轮直接验证 cap/accept/reject
   标签结构、每位置累计计数增量和概率取值范围。
6. 每组三个重复共享演进的 bias；std 不代表独立重初始化或独立 workload
   下的稳定性。没有为获得更优结论调参、重设 lr 或更换 prompt。

验证：25 组/75 次全部通过计时与指标合约；真实 `InputBatch` GPU 小测试
验证 cap=0、首个拒绝、全接受、prefill 排除及未观测 bias 不变。
`pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
`26 passed in 31.63s`；两脚本 ruff check/format 和 py_compile 通过。

结果汇总：`cal_decode_summary.json`；
原始配置/三次统计/逐步计时/首轮输出/校准 ECE/Brier/bias：
`cal_decode_{baseline,raw,calibrated,fitted,combined}_{16,32,64,128,256}.json`，
各组有对应完成日志（64 校准组完成日志为 `_retry.log`）。

复现组合单组（从 vLLM 目录运行）：

~~~bash
N=64
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --online-calibration --calibration-lr 0.05 --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --out /tmp/cal_decode_combined.json
~~~

## 15. 融合校准与精简预算：已验证的 decode GPU 正收益（2026-11-23）

### 15.1 改动与正确性

本轮不改 lr（仍 0.05）、逐位置累计偏差更新公式或原拟合系数；
只优化本目录实验实现，并将实测校准 GPU 成本加入预算分母。

- `run_gpu_calib.py` 新增 Triton fused update：一个 kernel 同时完成
  raw/cal 标签读取、累计 bias 更新、ECE/Brier 的充分统计。
- fused publish：一个 kernel 完成 confidence 减 bias/clip 及 raw/cal 状态写入。
- 直接读取 input_batch.cu_num_logits 的差分作为实际 verified cap，
  去掉额外 capacity copy。保留未验证位置无标签、首个拒绝一个负标签的契约。
- 不保存逐步完整 GPU label tensors 再做 CPU 拼接；融合统计与参考
  ECE/Brier 一致，避免观测逻辑增加 kernel launch 与 GPU tensor 分配。
- 拟合预算不再先计算原预算然后重新计算；每步只计算一次
  confidence survival、排序、expected yield 与 fitted cost。
- update kernel 的 BLOCK 固定为配置最大请求数对应的 2 次幂，
  避免新的尾部 batch 大小在正式测量中触发 JIT。
- 最终验证使用 `--fit-calibration-ms 0.02`：这是 GPU 校准开销，
  不是 wall/调度开销；`--fit-decode-only` 仍将 wall 项置零。

真实 InputBatch 的 N=1/2/3/16/32/64/128/255/256 随机 mask/重映射
验证通过：fused bias、累计统计与参考差异 ≤1e-9，ECE/Brier 差异
≤1e-7，calibrated probability 发布与参考精确相等。包含 prefill、
cap=0、首个拒绝、全接受和未观测 bias 保持不变的情况。

### 15.2 隔离实现开销

同一 GPU、相同 64 并发、fp8、lr、拟合模型、0.02 ms 校准成本项，
参考实现 / fused 实现各测 5 次：

| 指标 | 参考 PyTorch 校准 | 融合校准 |
|---|---|---|
| 校准 GPU 开销/step | 0.42292 ms | 0.02125 ms |
| 累计 decode GPU 时间 | 1208.56 ms | 1190.23 ms |

校准实现开销下降 **94.98%（约 19.9 倍）**；该对照首轮所有
12,800 个输出 token IDs 与最终 bias 精确一致。说明融合收益不需要
更改校准数学或关闭校准。注意三个阶段的事件计时仍包含 CPU 发射
kernel 造成的 GPU 空洞，不是纯 kernel duration 之和。

### 15.3 相对 raw 的独立复核

计时包含纯 decode target forward + draft + 全部新增校准 GPU 时间；
排除 prefill/mixed、sampling、CPU 预算选择及 inter-step 调度。
不报告端到端吞吐，也不以 wall/step 推导 GPU 成本。
这里的有效吞吐提升定义为同一输出 token 配额下 `T_raw/T_fused - 1`，
成本降低定义为 `1 - T_fused/T_raw`，二者百分比不同。

所有最终配对使用同一卡、同一配置；保留全部正式重复，无剔除异常
运行以提高数字。每请求 200 token，greedy、fp8、max_model_len=4096。
初期 fused 在 gpu-util=0.9 扩容 KV cache 时 OOM，因此所有最终对照
统一使用 0.8；这只为预留显存，不把不同 gpu-util 组用于配对。

128 并发独立重新初始化按 raw→fused→fused→raw（ABBA）复核；
每个初始化测 7 次。64/256 额外使用 prompt-offset=60，各测 7 次。
offset 仅改变同一 120 条 prompt 的顺序，不是完全独立的 held-out 数据集。

| 并发/复核 | raw 累计 GPU ms ± std | fused 累计 GPU ms ± std | decode GPU 有效吞吐提升 |
|---|---|---|---|
| 64，offset=60 | 1235.64 ± 2.35 | 1209.31 ± 10.44 | **+2.18%** |
| 128，AB 第一次初始化 | 2030.72 ± 9.40 | 1997.09 ± 12.14 | **+1.68%** |
| 128，BA 第二次初始化 | 2060.49 ± 4.72 | 2011.23 ± 10.25 | **+2.45%** |
| 256，offset=60 | 3861.09 ± 3.43 | 3818.77 ± 11.32 | **+1.11%** |

初始短 prompt offset=0、5 次重复的收益分别为
64 +1.44%、128 +2.37%、256 +1.58%；最终确认采用修复 JIT 后且包含
GPU 校准成本项的上述系列，不用初始数据替代最终验证。
最终校准 GPU 开销约 **0.021 ms/step**，约占累计 decode 成本
的 0.05–0.14%；校准仍在更新，observed ECE 仍改善：
64 offset=60 约 0.0549→0.0408，128 约 0.0558→0.0420，
256 offset=60 约 0.0605→0.0425（各重复均使用同一 observed labels 对比）。

### 15.4 不适用场景与负结果

不能把以上结果说成所有并发/所有模型都提速：

- 修复 JIT 后，16 并发 raw/fused=726.79/755.92 ms，
  有效吞吐 −3.85%；32 并发=803.35/908.52 ms，−11.58%。
  校准开销已经仅约 0.018–0.019 ms/step，但小 batch 的预算仍过于保守，
  更多 decode steps 抵消裁剪收益。未新增小并发手工策略或改变 lr 掩盖退化。
- 独立长 prompt workload（10k–24k，16 请求）仍退化：
  raw/fused=1268.58/1397.47 ms。当前成本系数不适合所有上下文分布。
- `VLLM_BATCH_INVARIANT=1` 下，用同卡比较 raw/fused：
  BF16 KV 和 FP8 KV 两种配置首轮均 64×200 个输出 token 完全一致；
  但开启确定性模式后的执行成本不同，旧拟合模型不适配，性能仍退化。
  FP8 确定性组=1532.64/1827.74 ms。
- 默认非 batch-invariant 的高并发正收益组存在输出轨迹差异：
  raw vs fused 的首轮不同请求数为 64(offset60)=17、128=7、256(offset60)=10。
  因而只证明默认运行配置下同一输入/生成配额的 GPU 成本正收益，
  不证明任务准确率相等下的收益。确定性输出验证用于正确性，不把该模式
  的性能与默认模式混算。
- 初始 `optcal80_fused_32.json` 的 run2 在 N=2 尾步发生约 355.68 ms
  JIT launch；该原始文件保留，不用于 steady-state 结论。最终 fixed-BLOCK
  小并发全量重测，所有校准分段均 <0.1 ms，没有以删除该次重复修饰结果。
- ECE 来自自适应验证观察到的 label，仍有裁剪选择偏差；
  7 次重复共享演进中的 bias，不作为独立统计样本给出置信区间。

### 15.5 验证与复现

已验证所有 final-series 逐步覆盖、target/draft/calibration 分段总和、
accepted≤verified≤drafted、生成配额、计数一致性、ECE 改善及无运行中 JIT。
`pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
`26 passed in 29.40s`；两脚本 ruff/format/py_compile 通过。
正式 vLLM 代码未修改；保留参考实现用于校准数学对照。

汇总：`optcal_summary.json`；原始结果：`optcal_final_*.json` 和对应日志。
初始系列、长上下文与 BF16 确定性负结果为 `optcal80_*.json`、
`optcal_long_*.json`、`optcal_invariant_*.json`；首轮实现对照和 bias
完整保存在 `optcal_final_implementation_{reference,fused}_64.json`。

从 vLLM 目录复现优化组合（先确认所选 GPU 空闲）：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs 128 --max-seqs 128 --gpu-util 0.8 --max-tokens 200 --repeat 7 --decode-timing --online-calibration --fused-calibration --calibration-lr 0.05 --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --out /tmp/optcal128.json
~~~

