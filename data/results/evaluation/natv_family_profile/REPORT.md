# NatV 可见上下文家族同源谱对照报告

严格零泄漏协议：训练集 1,644 条序列单独建 MSA 与 HMM；查询序列在进入 `hmmalign` 前先将所有遮蔽位点替换为中性通配符 `X`，未对齐至 match column 的位点回退至训练集组分加权背景分布，并完整报告覆盖率。

## 遮蔽位点匹配覆盖率（match column coverage）
| 划分 | 区域 | 查询数 | 遮蔽位点数 | 映射至 match 列 | 覆盖率 | 有合格局部近邻查询 | 可见近邻一致率中位数 |
|---|---|---:|---:|---:|---:|---:|---:|
| validation | full_length | 3405 | 79751 | 75496 | 0.9466 | 3405 | 0.6042 |
| validation | NMNAT | 1362 | 26132 | 24059 | 0.9207 | 1362 | 0.5352 |
| validation | Nudix | 1362 | 25374 | 24170 | 0.9525 | 1362 | 0.7129 |
| test | full_length | 3465 | 79291 | 76983 | 0.9709 | 3465 | 0.6635 |
| test | NMNAT | 1386 | 26378 | 24932 | 0.9452 | 1386 | 0.6025 |
| test | Nudix | 1386 | 25621 | 24457 | 0.9546 | 1386 | 0.7500 |

## 验证集拟合冻结参数（用于保留集）
```json
{
  "single": {
    "all_panels": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 5.0,
      "alpha_esm_profile_global": 0.5,
      "alpha_esm_profile_local": 0.55,
      "alpha_esm_task": 0.5
    },
    "gate_esm_profile_local": {
      "a": 5.0,
      "b": -3.0
    },
    "gate_esm_task": {
      "a": 5.0,
      "b": -3.0
    }
  },
  "region": {
    "NMNAT": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 5.0,
      "alpha_esm_profile_global": 0.3,
      "alpha_esm_profile_local": 0.35,
      "alpha_esm_task": 0.3
    },
    "Nudix": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 5.0,
      "alpha_esm_profile_global": 0.6,
      "alpha_esm_profile_local": 0.65,
      "alpha_esm_task": 0.6
    },
    "global": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 5.0,
      "alpha_esm_profile_global": 0.4,
      "alpha_esm_profile_local": 0.5,
      "alpha_esm_task": 0.4
    },
    "linker": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 15.0,
      "alpha_esm_profile_global": 0.65,
      "alpha_esm_profile_local": 0.65,
      "alpha_esm_task": 0.6
    },
    "random": {
      "profile_global_lambda": 50.0,
      "profile_local_tau": 10.0,
      "profile_local_lambda": 5.0,
      "alpha_esm_profile_global": 0.5,
      "alpha_esm_profile_local": 0.55,
      "alpha_esm_task": 0.45
    }
  }
}
```

## validation 绝对 NLL（nats/目标残基，44 组等权）
| 方法 | NMNAT | Nudix | all_panels |
|---|---:|---:|---:|
| esm | 1.72483 | 1.55690 | 1.72406 |
| profile_global | 1.97293 | 1.48365 | 1.79186 |
| profile_local | 1.88282 | 1.40086 | 1.70636 |
| task | 1.85759 | 1.49209 | 1.75565 |
| esm_plus_profile_global | 1.69449 | 1.35565 | 1.59463 |
| esm_plus_profile_local | 1.66838 | 1.31104 | 1.56163 |
| esm_plus_task | 1.69712 | 1.39446 | 1.62670 |
| region_esm_plus_profile_global | 1.67799 | 1.35310 | 1.59096 |
| region_esm_plus_profile_local | 1.65942 | 1.30760 | 1.56678 |
| region_esm_plus_task | 1.68855 | 1.39112 | 1.62331 |
| gated_esm_plus_profile_local | 1.64890 | 1.29711 | 1.55377 |
| gated_esm_plus_task | 1.69548 | 1.38642 | 1.62536 |

## validation 关键配对差值（负值表示前者更优，95% 组 bootstrap 区间）
| 对比 | NMNAT | Nudix | all_panels |
|---|---|---|---:|
| profile_global_minus_esm | +0.24811 [+0.18811, +0.30850] | -0.07325 [-0.15415, +0.00509] | +0.06780 [+0.00240, +0.13474] |
| profile_local_minus_esm | +0.15800 [+0.09510, +0.21866] | -0.15604 [-0.23878, -0.07809] | -0.01770 [-0.08266, +0.04885] |
| task_minus_profile_local | -0.02523 [-0.06784, +0.02068] | +0.09123 [+0.04872, +0.13337] | +0.04929 [+0.01526, +0.08128] |
| esm_plus_profile_global_minus_esm | -0.03034 [-0.05039, -0.01251] | -0.20125 [-0.23244, -0.17066] | -0.12943 [-0.14852, -0.11138] |
| esm_plus_profile_local_minus_esm | -0.05645 [-0.08541, -0.03058] | -0.24586 [-0.28613, -0.20835] | -0.16243 [-0.18938, -0.13644] |
| esm_plus_task_minus_esm | -0.02771 [-0.04326, -0.01279] | -0.16244 [-0.19943, -0.12886] | -0.09737 [-0.11791, -0.07766] |
| esm_plus_task_minus_esm_plus_profile_global | +0.00263 [-0.00984, +0.01780] | +0.03881 [+0.02054, +0.05702] | +0.03207 [+0.02059, +0.04441] |
| esm_plus_task_minus_esm_plus_profile_local | +0.02874 [+0.00771, +0.05405] | +0.08342 [+0.06233, +0.10442] | +0.06507 [+0.05012, +0.07986] |
| region_esm_plus_task_minus_region_esm_plus_profile_local | +0.02913 [+0.01561, +0.04730] | +0.08352 [+0.05890, +0.10812] | +0.05653 [+0.04324, +0.06993] |
| gated_esm_plus_profile_local_minus_esm_plus_profile_local | -0.01948 [-0.02774, -0.01156] | -0.01394 [-0.02093, -0.00781] | -0.00786 [-0.01342, -0.00287] |
| gated_esm_plus_task_minus_esm_plus_task | -0.00163 [-0.00574, +0.00200] | -0.00804 [-0.01699, -0.00030] | -0.00134 [-0.00473, +0.00200] |
| gated_esm_plus_task_minus_gated_esm_plus_profile_local | +0.04658 [+0.02899, +0.06824] | +0.08931 [+0.06821, +0.11131] | +0.07159 [+0.05782, +0.08522] |

## test 绝对 NLL（nats/目标残基，44 组等权）
| 方法 | NMNAT | Nudix | all_panels |
|---|---:|---:|---:|
| esm | 1.70620 | 1.52062 | 1.66152 |
| profile_global | 1.87887 | 1.37665 | 1.62369 |
| profile_local | 1.79296 | 1.28636 | 1.53621 |
| task | 1.78051 | 1.37968 | 1.60058 |
| esm_plus_profile_global | 1.65237 | 1.28598 | 1.49553 |
| esm_plus_profile_local | 1.62181 | 1.23090 | 1.45116 |
| esm_plus_task | 1.65632 | 1.31605 | 1.52271 |
| region_esm_plus_profile_global | 1.64510 | 1.27589 | 1.48862 |
| region_esm_plus_profile_local | 1.61661 | 1.22037 | 1.45421 |
| region_esm_plus_task | 1.65569 | 1.30723 | 1.52001 |
| gated_esm_plus_profile_local | 1.60875 | 1.21283 | 1.44741 |
| gated_esm_plus_task | 1.65093 | 1.29759 | 1.51564 |

## test 关键配对差值（负值表示前者更优，95% 组 bootstrap 区间）
| 对比 | NMNAT | Nudix | all_panels |
|---|---|---|---:|
| profile_global_minus_esm | +0.17266 [+0.12939, +0.21907] | -0.14397 [-0.22058, -0.05877] | -0.03783 [-0.09448, +0.02904] |
| profile_local_minus_esm | +0.08676 [+0.03211, +0.14529] | -0.23427 [-0.31356, -0.14934] | -0.12530 [-0.18635, -0.05600] |
| task_minus_profile_local | -0.01245 [-0.05778, +0.03121] | +0.09333 [+0.05768, +0.13056] | +0.06437 [+0.03074, +0.09539] |
| esm_plus_profile_global_minus_esm | -0.05383 [-0.07254, -0.03566] | -0.23464 [-0.26839, -0.20084] | -0.16599 [-0.18639, -0.14364] |
| esm_plus_profile_local_minus_esm | -0.08439 [-0.11386, -0.05532] | -0.28972 [-0.33124, -0.24683] | -0.21036 [-0.23881, -0.17918] |
| esm_plus_task_minus_esm | -0.04988 [-0.07064, -0.03030] | -0.20458 [-0.23855, -0.16991] | -0.13881 [-0.16224, -0.11525] |
| esm_plus_task_minus_esm_plus_profile_global | +0.00395 [-0.01348, +0.02098] | +0.03007 [+0.01309, +0.04734] | +0.02718 [+0.01316, +0.04093] |
| esm_plus_task_minus_esm_plus_profile_local | +0.03451 [+0.01279, +0.05665] | +0.08514 [+0.06624, +0.10655] | +0.07155 [+0.05608, +0.08653] |
| region_esm_plus_task_minus_region_esm_plus_profile_local | +0.03908 [+0.02354, +0.05470] | +0.08685 [+0.06600, +0.11068] | +0.06581 [+0.05117, +0.08049] |
| gated_esm_plus_profile_local_minus_esm_plus_profile_local | -0.01306 [-0.01980, -0.00755] | -0.01808 [-0.02532, -0.01165] | -0.00375 [-0.01007, +0.00126] |
| gated_esm_plus_task_minus_esm_plus_task | -0.00538 [-0.00940, -0.00149] | -0.01845 [-0.02593, -0.01185] | -0.00707 [-0.01072, -0.00363] |
| gated_esm_plus_task_minus_gated_esm_plus_profile_local | +0.04218 [+0.02427, +0.06192] | +0.08477 [+0.06469, +0.10861] | +0.06823 [+0.05472, +0.08272] |

## test 加权 Top-1 准确率
| 方法 | NMNAT | Nudix | all_panels |
|---|---:|---:|---:|
| esm | 46.37% | 53.48% | 48.50% |
| profile_global | 44.02% | 61.40% | 52.98% |
| profile_local | 46.80% | 63.27% | 55.41% |
| task | 46.14% | 59.80% | 52.39% |
| esm_plus_profile_global | 49.07% | 62.53% | 55.18% |
| esm_plus_profile_local | 51.25% | 64.53% | 57.45% |
| esm_plus_task | 48.43% | 60.70% | 53.86% |
