# 公开实测深度突变扫描（MTHFR + NUDT15）验证报告

严格仅保留实际实验测定错义变异（MTHFR 使用 `exp.score` 并排除所有 `NA`/插补行），MTHFR 按催化域与调控域分域报告、采用残基位点级 bootstrap 95% 区间。

## MTHFR（UniProt `P42898`，656 aa）
- 天然家族训练集：1218 条 / 327 组（排除与 WT ≥90% 序列 194 条）
- WT 各域到训练集最近邻一致率：`{"full_length": 0.887, "Catalytic_1_356": 0.89, "Regulatory_357_656": 0.945}`；HMM match 列映射率 `0.9192`

### WT_25ug_folate 【主终点】（`urn:mavedb:00000049-a-6`，有效实测单突变 11737 条，剔除 NA/插补 727 条）

**区域：Catalytic_1_356**（6360 变异 / 355 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.4620 | [+0.4205, +0.5006] |
| profile_global | +0.4497 | [+0.4083, +0.4875] |
| profile_local | +0.3299 | [+0.2927, +0.3646] |
| esm_plus_profile_global | +0.4517 | [+0.4111, +0.4884] |
| esm_plus_profile_local | +0.4016 | [+0.3624, +0.4377] |
| gated_esm_plus_profile_local | +0.3731 | [+0.3349, +0.4090] |
| deterministic | +0.4296 | [+0.3863, +0.4678] |
| esm_plus_deterministic | +0.4372 | [+0.3963, +0.4750] |
| residual | +0.4534 | [+0.4103, +0.4933] |


**区域：Regulatory_357_656**（5377 变异 / 300 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.1442 | [+0.0973, +0.1883] |
| profile_global | +0.0968 | [+0.0547, +0.1400] |
| profile_local | +0.0127 | [-0.0238, +0.0494] |
| esm_plus_profile_global | +0.1083 | [+0.0664, +0.1501] |
| esm_plus_profile_local | +0.0710 | [+0.0300, +0.1113] |
| gated_esm_plus_profile_local | +0.0390 | [+0.0014, +0.0772] |
| deterministic | +0.1261 | [+0.0801, +0.1731] |
| esm_plus_deterministic | +0.1294 | [+0.0833, +0.1749] |
| residual | +0.1414 | [+0.0936, +0.1878] |

### WT_100ug_folate 【补充条件】（`urn:mavedb:00000049-a-1`，有效实测单突变 11737 条，剔除 NA/插补 727 条）

**区域：Catalytic_1_356**（6360 变异 / 355 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.4404 | [+0.3956, +0.4814] |
| profile_global | +0.4237 | [+0.3808, +0.4635] |
| profile_local | +0.3065 | [+0.2692, +0.3425] |
| esm_plus_profile_global | +0.4240 | [+0.3818, +0.4630] |
| esm_plus_profile_local | +0.3730 | [+0.3323, +0.4112] |
| gated_esm_plus_profile_local | +0.3465 | [+0.3083, +0.3842] |
| deterministic | +0.4100 | [+0.3650, +0.4504] |
| esm_plus_deterministic | +0.4173 | [+0.3734, +0.4576] |
| residual | +0.4324 | [+0.3869, +0.4744] |


**区域：Regulatory_357_656**（5377 变异 / 300 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.1487 | [+0.1031, +0.1903] |
| profile_global | +0.1094 | [+0.0688, +0.1512] |
| profile_local | +0.0272 | [-0.0091, +0.0650] |
| esm_plus_profile_global | +0.1180 | [+0.0766, +0.1585] |
| esm_plus_profile_local | +0.0816 | [+0.0405, +0.1221] |
| gated_esm_plus_profile_local | +0.0518 | [+0.0139, +0.0893] |
| deterministic | +0.1323 | [+0.0871, +0.1760] |
| esm_plus_deterministic | +0.1357 | [+0.0908, +0.1786] |
| residual | +0.1443 | [+0.0989, +0.1880] |

### WT_12ug_folate 【补充条件】（`urn:mavedb:00000049-a-4`，有效实测单突变 11737 条，剔除 NA/插补 727 条）

**区域：Catalytic_1_356**（6360 变异 / 355 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.4569 | [+0.4175, +0.4954] |
| profile_global | +0.4615 | [+0.4197, +0.4991] |
| profile_local | +0.3402 | [+0.3035, +0.3744] |
| esm_plus_profile_global | +0.4577 | [+0.4189, +0.4933] |
| esm_plus_profile_local | +0.4064 | [+0.3679, +0.4416] |
| gated_esm_plus_profile_local | +0.3821 | [+0.3438, +0.4167] |
| deterministic | +0.4250 | [+0.3819, +0.4632] |
| esm_plus_deterministic | +0.4329 | [+0.3920, +0.4704] |
| residual | +0.4506 | [+0.4096, +0.4909] |


**区域：Regulatory_357_656**（5377 变异 / 300 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.1344 | [+0.0862, +0.1789] |
| profile_global | +0.1023 | [+0.0607, +0.1451] |
| profile_local | +0.0255 | [-0.0111, +0.0628] |
| esm_plus_profile_global | +0.1079 | [+0.0652, +0.1496] |
| esm_plus_profile_local | +0.0746 | [+0.0336, +0.1158] |
| gated_esm_plus_profile_local | +0.0476 | [+0.0105, +0.0864] |
| deterministic | +0.1209 | [+0.0748, +0.1650] |
| esm_plus_deterministic | +0.1236 | [+0.0779, +0.1673] |
| residual | +0.1309 | [+0.0823, +0.1770] |

## NUDT15（UniProt `Q9NV35`，164 aa）
- 天然家族训练集：277 条 / 123 组（排除与 WT ≥90% 序列 82 条）
- WT 各域到训练集最近邻一致率：`{"full_length": 0.89, "Full_Nudix_1_164": 0.89}`；HMM match 列映射率 `0.9390`

### NUDT15_activity 【主终点】（`urn:mavedb:00000055-b-1`，有效实测单突变 2934 条，剔除 NA/插补 142 条）

**区域：Full_Nudix_1_164**（2934 变异 / 163 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.5249 | [+0.4377, +0.6018] |
| profile_global | +0.4329 | [+0.3645, +0.4940] |
| profile_local | +0.2004 | [+0.1391, +0.2601] |
| esm_plus_profile_global | +0.5088 | [+0.4342, +0.5762] |
| esm_plus_profile_local | +0.5184 | [+0.4433, +0.5853] |
| gated_esm_plus_profile_local | +0.4317 | [+0.3655, +0.4913] |
| deterministic | +0.5172 | [+0.4379, +0.5855] |
| esm_plus_deterministic | +0.5392 | [+0.4596, +0.6081] |
| residual | +0.5249 | [+0.4377, +0.6018] |

### NUDT15_stability 【补充条件】（`urn:mavedb:00000055-a-1`，有效实测单突变 2922 条，剔除 NA/插补 154 条）

**区域：Full_Nudix_1_164**（2922 变异 / 163 位点）
| 方法 | Spearman ρ | 95% 位点 bootstrap 区间 |
|---|---:|---|
| esm | +0.3776 | [+0.2737, +0.4826] |
| profile_global | +0.3582 | [+0.2661, +0.4434] |
| profile_local | +0.2193 | [+0.1415, +0.2957] |
| esm_plus_profile_global | +0.3795 | [+0.2763, +0.4793] |
| esm_plus_profile_local | +0.3693 | [+0.2727, +0.4726] |
| gated_esm_plus_profile_local | +0.3316 | [+0.2397, +0.4237] |
| deterministic | +0.3479 | [+0.2398, +0.4532] |
| esm_plus_deterministic | +0.3685 | [+0.2624, +0.4730] |
| residual | +0.3776 | [+0.2737, +0.4826] |

