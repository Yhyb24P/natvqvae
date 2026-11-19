# 混合头固定背景生成比较

划分：44 个保留集 component 代表背景 + KVP40 应用背景（单列）。背景、掩码与残基均匀种子复用 `natv_generation_backgrounds/backgrounds.json` 的固定记录；保留集背景已有评价历史。本比较在六格与预测头结果之后设计，属探索性研究，不是预注册主要终点，也不声称酶学活性或设计优势。

## 问题与方法

预测头互补（原始统一 50:50 概率混合改善遮蔽残基 NLL）是否转化为相同背景与掩码下生成分布的改变。三臂因子化采样，温度 1：

- `esm`：冻结 ESM-2 掩码预测头概率；
- `task`：随机初始化确定性任务头（9201–9203 选定权重）概率；
- `mixture`：p = 0.5·p_ESM + 0.5·p_task，逐位点混合后采样；α 为预测目的在验证集拟合后冻结，不在生成背景上重新拟合。

每个 task seed s 的三臂共用 `uniform_seed = stable_seed(背景生成种子, s, 掩码组, 'residues')`，与既有六格确定性因子化生成完全相同；ESM 臂设三个 uniform 复制分别配对。每背景 6 个掩码（NMNAT 8/16/32 × 2）× 64 次尝试，共 155,520 候选（3 臂 × 3 seed × 17,280）。

概率导出：270 个上下文（45 背景 × 6 掩码）、5,040 个遮蔽位点；ESM 为 float32 log 概率，任务头为 raw float32 logits（bfloat16 前向），float64 残基采样。任务头导出 raw logits 而非 log_softmax，是为了逐位复现 `generate.py` 的 `sample_letters` 数值路径。

**一致性门**：task 臂 51,840 个候选逐 draw 序列 SHA256 与 `data/results/generation/natv_six_cell/deterministic_random_seed{s}_factorized` 完全一致，0 失配；三个 checkpoint SHA 与对应六格 run_identity 一致。导出与采样路径因此与冻结生成逐位绑定。

实现：`src/natvqvae/head_generation.py`（新模块，未改动 generate.py、head_mixture.py、generation_comparison.py 的冻结实现）；配置 `config/natv_head_generation.yaml`；命令见同目录 `commands.txt`。统计复用 `_site_pair_aggregate` 与 `_bootstrap`；44 component 等权、先对 seed 平均，bootstrap 2000 次、seed 8803。KVP40 不并入区间。

## 保留集结果（seed 平均，component 区间）

臂水平（44 背景均值）：

| 臂 | 平均 Hamming | 唯一序列/384 | 位点编辑率 | 位点熵 (nats) |
|---|---:|---:|---:|---:|
| esm | 11.9713 | 383.17 | 0.6413 | 1.5436 |
| task | 11.5759 | 382.73 | 0.6201 | 1.3791 |
| mixture | 11.7735 | 383.46 | 0.6307 | 1.5302 |

配对差值（左 − 右）：

| 对比 | 终点 | 均值 | 95% component 区间 |
|---|---|---:|---|
| mixture − task | 平均 Hamming | +0.19758 | [+0.12657, +0.26532] |
| mixture − task | 唯一序列数 | +0.72727 | [+0.46212, +1.01515] |
| mixture − task | 位点编辑率 | +0.01058 | [+0.00678, +0.01421] |
| mixture − task | 位点熵 | +0.15119 | [+0.14283, +0.15920] |
| mixture − task | 同样本率 | 0.02263 | [+0.01951, +0.02604] |
| mixture − task | 组成 TV | 0.05801 | [+0.05594, +0.06040] |
| mixture − esm | 平均 Hamming | −0.19776 | [−0.26750, −0.12771] |
| mixture − esm | 唯一序列数 | +0.29545 | [−0.00758, +0.68182] |
| mixture − esm | 位点编辑率 | −0.01059 | [−0.01433, −0.00684] |
| mixture − esm | 位点熵 | −0.01335 | [−0.02072, −0.00548] |
| mixture − esm | 同样本率 | 0.02111 | [+0.01809, +0.02435] |
| mixture − esm | 组成 TV | 0.05829 | [+0.05622, +0.06073] |
| task − esm | 平均 Hamming | −0.39534 | [−0.53238, −0.25542] |
| task − esm | 唯一序列数 | −0.43182 | [−0.85606, +0.03049] |
| task − esm | 位点编辑率 | −0.02118 | [−0.02852, −0.01368] |
| task − esm | 位点熵 | −0.16453 | [−0.17986, −0.14884] |
| task − esm | 同样本率 | 0.00253 | [+0.00178, +0.00337] |
| task − esm | 组成 TV | 0.11352 | [+0.10967, +0.11816] |

同样本率 = 同背景、同掩码、同 seed、同 uniform 的配对 draw 中序列完全相同的比例；组成 TV = 两臂采样残基组成的总变差距离。位点编辑协方差三臂均 ≈0（|均值| ≤ 4e-5，区间含 0），与因子化采样一致，作为 sanity check 通过。逐 seed 值见 `group_scores.csv` 与 `summary.json` 的 `per_seed_mean`；唯一序列数的 mixture−task 区间刚排除 0，且 seed 9201 近 0（+0.07），不作强结论。

概率层诊断（无需采样，导出概率直接计算，保留集均值）：TV(mixture, task) = TV(mixture, esm) = 0.1376；top-1 一致率 mixture–task 0.8161、mixture–esm 0.7407。逐背景×seed 见 `probability_diagnostics.csv`。

## KVP40 应用背景（单列，无区间）

mixture−task：Hamming +0.0148，位点熵 +0.1744，同样本率 0.0095，组成 TV 0.0790；mixture−esm：Hamming +0.0903，同样本率 0.0087；task−esm：Hamming +0.0755，位点熵 −0.1890，同样本率 0.0000，组成 TV 0.1571。相对 ESM 的两个替换数差值在 KVP40 上为正，在 44 个保留组中为负。KVP40 的 mixture−task 差值约为保留组差值的十三分之一。KVP40 单列，只有一个背景。

## 解释与边界

1. 成对样本相同率依共同随机数的配对方式而定。本次三组两两比较的相同率均不超过 2.3%。
2. 50:50 概率混合的预期替换数是两单头期望的平均值。在 44 个保留组中，混合头的平均经验位点熵比 task 高 0.15119 nats，比 ESM 低 0.01335 nats。熵是概率的非线性函数，表中数值来自有限抽样。
3. 以上为序列代理终点的描述性比较，不确立活性、净积累或设计优势；不据此排序候选。
4. 探索性、后设于六格与预测结果；保留集背景有评价历史；α 为预测拟合而非生成拟合；同 uniform 配对是方差缩减手段，不构成独立生物学重复；无多重性校正；本轮不做域距离终点（比对机制留在六格比较）。
5. 未新增训练；ESM 前向 270 上下文（与用户 StrainFM 任务短时共享 GPU，约 4.4 秒）；采样为 CPU float64。

## 复算

```bash
python -m natvqvae.cli head-generation-probabilities --config config/natv_head_generation.yaml --output <新空目录>/probabilities --device cuda
python -m natvqvae.cli head-generation --config config/natv_head_generation.yaml --output <新空目录>/runs
python -m natvqvae.cli head-generation-compare --config config/natv_head_generation.yaml --output <新空目录>
```

复算需将 config 的 `probabilities` 与 `generation_root` 指向新目录；CUDA/bfloat16 是正式导出条件，CPU 不保证逐位一致。输入、权重与实现哈希见 `summary.json`、`runs/batch_generation.json` 与 `probabilities/identity.json`。

交付哈希：summary.json `696eb0ccf93290b2f5c9472a8fbf215c72b4f2a359357dbc58c6cd1ecbc30365`；batch_generation.json `3bbaebf3aae0e2b323f11be1a1bdcd2407b2bec54eada0c9adf8a1e1abfe0de3`；probabilities/identity.json `ccd53e5853b3847ea8edece51432b05092a9c5189525a029cc05df819e6eb6fd`。执行基线 `d6fe043594f44b284a55e6ee665864eaee42069d`（工作区另有未提交的混合头分层交付）。
