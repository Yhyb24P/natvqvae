# ESM 与 NatV 任务头的概率互补诊断

划分：test。验证阶段仅对混合权重做留一component交叉验证；任务模型的既有checkpoint使用过验证集。
保留集已有评价历史。本实验是在查看六格结果后设计，不能称为独立确认，也不单独证明预测头替换导致信息丢失。
混合逐位点概率后取对数，不混合NLL；QVAE使用自身边缘，未改变共享潜变量。

各MC重复分别混合并计算NLL，再平均NLL；不是先跨重复平均概率。区域内等query平均，再等component平均；all_panels使用panel权重。单一global_mixture权重按all_panels目标拟合，不是五区域等权。旧产物只存目标标签概率，不能据此检查完整20AA归一化。

| 模型 | 对比 | 区域 | NLL差 | 95%组区间 |
|---|---|---|---:|---|
| QVAE | task_marginal_minus_esm | NMNAT | +0.072568 | [+0.028683, +0.114876] |
| QVAE | task_marginal_minus_esm | Nudix | -0.141494 | [-0.212594, -0.069520] |
| QVAE | task_marginal_minus_esm | all_panels | -0.062008 | [-0.111334, -0.009522] |
| QVAE | global_mixture_minus_esm | NMNAT | -0.050175 | [-0.071403, -0.030147] |
| QVAE | global_mixture_minus_esm | Nudix | -0.204221 | [-0.239698, -0.170461] |
| QVAE | global_mixture_minus_esm | all_panels | -0.138721 | [-0.162658, -0.114216] |
| QVAE | global_mixture_minus_task_marginal | NMNAT | -0.122743 | [-0.145555, -0.099565] |
| QVAE | global_mixture_minus_task_marginal | Nudix | -0.062727 | [-0.105397, -0.023179] |
| QVAE | global_mixture_minus_task_marginal | all_panels | -0.076712 | [-0.104716, -0.049874] |
| QVAE | region_mixture_minus_esm | NMNAT | -0.050622 | [-0.064830, -0.037173] |
| QVAE | region_mixture_minus_esm | Nudix | -0.213089 | [-0.253151, -0.174159] |
| QVAE | region_mixture_minus_esm | all_panels | -0.141394 | [-0.165088, -0.117388] |
| QVAE | region_mixture_minus_task_marginal | NMNAT | -0.123190 | [-0.152687, -0.093290] |
| QVAE | region_mixture_minus_task_marginal | Nudix | -0.071595 | [-0.109845, -0.036729] |
| QVAE | region_mixture_minus_task_marginal | all_panels | -0.079386 | [-0.107535, -0.052373] |
| QVAE | region_mixture_minus_global_mixture | NMNAT | -0.000447 | [-0.007254, +0.006619] |
| QVAE | region_mixture_minus_global_mixture | Nudix | -0.008868 | [-0.013937, -0.003680] |
| QVAE | region_mixture_minus_global_mixture | all_panels | -0.002673 | [-0.004405, -0.000972] |
| deterministic | task_marginal_minus_esm | NMNAT | +0.074308 | [+0.030315, +0.117087] |
| deterministic | task_marginal_minus_esm | Nudix | -0.140941 | [-0.212137, -0.068670] |
| deterministic | task_marginal_minus_esm | all_panels | -0.060937 | [-0.110352, -0.008635] |
| deterministic | global_mixture_minus_esm | NMNAT | -0.049884 | [-0.071311, -0.029649] |
| deterministic | global_mixture_minus_esm | Nudix | -0.204578 | [-0.239962, -0.170540] |
| deterministic | global_mixture_minus_esm | all_panels | -0.138808 | [-0.162711, -0.114240] |
| deterministic | global_mixture_minus_task_marginal | NMNAT | -0.124191 | [-0.147027, -0.100976] |
| deterministic | global_mixture_minus_task_marginal | Nudix | -0.063637 | [-0.106413, -0.023957] |
| deterministic | global_mixture_minus_task_marginal | all_panels | -0.077871 | [-0.106086, -0.051138] |
| deterministic | region_mixture_minus_esm | NMNAT | -0.050516 | [-0.064835, -0.036993] |
| deterministic | region_mixture_minus_esm | Nudix | -0.213398 | [-0.253402, -0.174121] |
| deterministic | region_mixture_minus_esm | all_panels | -0.141505 | [-0.165169, -0.117481] |
| deterministic | region_mixture_minus_task_marginal | NMNAT | -0.124824 | [-0.154367, -0.094804] |
| deterministic | region_mixture_minus_task_marginal | Nudix | -0.072457 | [-0.110657, -0.037340] |
| deterministic | region_mixture_minus_task_marginal | all_panels | -0.080568 | [-0.108936, -0.053482] |
| deterministic | region_mixture_minus_global_mixture | NMNAT | -0.000632 | [-0.007502, +0.006445] |
| deterministic | region_mixture_minus_global_mixture | Nudix | -0.008821 | [-0.013925, -0.003587] |
| deterministic | region_mixture_minus_global_mixture | all_panels | -0.002697 | [-0.004414, -0.000999] |
