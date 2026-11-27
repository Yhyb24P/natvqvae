# 三家族 MSA-Pairformer 检索对比与 ESMC-6B 主干扩展报告

在 NatV、RibD、TrpCF 按全长 70/80 同源组划分、检索前遮蔽目标位点的测试集（583 条蛋白 / 212 组）上，将无训练局部家族 profile（`profile_local` / 2 参数门控）与专用检索式蛋白语言模型 `yakiyama/MSA-Pairformer`（111M，revision `7563e77a87536b5572f91683c39073ef348639a4`，输入训练集检索的 top-64 可见同源序列）及更强单序列主干 `biohub/ESMC-6B`（revision `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`）做同协议比较。
- `domain_panels` 为 `domain_a` 与 `domain_b` 的等权均值（所有方法完全同分母）；`all_panels` 仅对覆盖全部掩码面板的方法计算，避免错位做差。

## NatV（NMNAT / Nudix，231 条 / 44 组）
- 验证集拟合混合权重：`ESM2+MSA-PF α=0.80`，`ESMC6B+Local α=0.05`，`ESMC6B+MSA-PF α=0.20`

| 方法 | NMNAT NLL | Nudix NLL | domain_panels NLL | all_panels NLL | NMNAT Top-1 | Nudix Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| esm2 | 1.70620 | 1.52062 | 1.61341 | 1.66152 | 46.37% | 53.48% |
| gated_esm2_plus_profile_local | 1.60875 | 1.21283 | 1.41079 | 1.44741 | 51.11% | 65.18% |
| msa_pairformer | 1.52234 | 1.06281 | 1.29257 | — | 53.96% | 68.40% |
| esm2_plus_msa_pairformer | 1.48137 | 1.04655 | 1.26396 | — | 54.78% | 68.76% |
| esmc6b | 1.35883 | 0.93849 | 1.14866 | 1.18088 | 56.87% | 70.22% |
| gated_esmc6b_zero_refit | 1.41157 | 1.02359 | 1.21758 | 1.23092 | 57.37% | 69.85% |
| esmc6b_plus_profile_local_refit | 1.35787 | 0.93491 | 1.14639 | 1.17696 | 56.77% | 70.32% |
| esmc6b_plus_msa_pairformer_refit | 1.32874 | 0.90573 | 1.11723 | — | 58.21% | 71.12% |

## RibD（Deaminase / Reductase，235 条 / 66 组）
- 验证集拟合混合权重：`ESM2+MSA-PF α=0.40`，`ESMC6B+Local α=0.00`，`ESMC6B+MSA-PF α=0.00`

| 方法 | Deaminase NLL | Reductase NLL | domain_panels NLL | all_panels NLL | Deaminase Top-1 | Reductase Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| esm2 | 1.00918 | 1.42097 | 1.21508 | 1.24429 | 68.57% | 54.80% |
| gated_esm2_plus_profile_local | 0.98507 | 1.38245 | 1.18376 | 1.21207 | 69.21% | 56.19% |
| msa_pairformer | 1.11241 | 1.50809 | 1.31025 | — | 67.94% | 54.46% |
| esm2_plus_msa_pairformer | 0.95625 | 1.34513 | 1.15069 | — | 71.22% | 58.62% |
| esmc6b | 0.70666 | 1.03545 | 0.87106 | 0.89677 | 77.55% | 67.18% |
| gated_esmc6b_zero_refit | 0.73907 | 1.04727 | 0.89317 | 0.91550 | 77.25% | 67.04% |
| esmc6b_plus_profile_local_refit | 0.70666 | 1.03545 | 0.87106 | 0.89677 | 77.55% | 67.18% |
| esmc6b_plus_msa_pairformer_refit | 0.70666 | 1.03545 | 0.87106 | — | 77.55% | 67.18% |

## TrpCF（IGPS_TrpC / PRAI_TrpF，117 条 / 102 组）
- 验证集拟合混合权重：`ESM2+MSA-PF α=0.60`，`ESMC6B+Local α=0.00`，`ESMC6B+MSA-PF α=0.05`

| 方法 | IGPS_TrpC NLL | PRAI_TrpF NLL | domain_panels NLL | all_panels NLL | IGPS_TrpC Top-1 | PRAI_TrpF Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| esm2 | 1.43966 | 1.57379 | 1.50672 | 1.52063 | 54.73% | 49.20% |
| gated_esm2_plus_profile_local | 1.25835 | 1.49402 | 1.37618 | 1.37991 | 62.84% | 51.99% |
| msa_pairformer | 1.24200 | 1.59476 | 1.41838 | — | 63.25% | 50.66% |
| esm2_plus_msa_pairformer | 1.15965 | 1.45638 | 1.30802 | — | 65.34% | 54.07% |
| esmc6b | 0.93534 | 1.20646 | 1.07090 | 1.07756 | 70.54% | 60.39% |
| gated_esmc6b_zero_refit | 1.04971 | 1.25970 | 1.15471 | 1.15408 | 69.32% | 60.66% |
| esmc6b_plus_profile_local_refit | 0.93534 | 1.20646 | 1.07090 | 1.07756 | 70.54% | 60.39% |
| esmc6b_plus_msa_pairformer_refit | 0.92698 | 1.20433 | 1.06565 | — | 70.83% | 60.46% |

