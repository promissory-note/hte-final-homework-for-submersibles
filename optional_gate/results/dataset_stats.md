# 门框数据集统计

| split | 图片数 | 标注框数 | 负样本(无门框) | 多门框同框 | 来源数 |
|---|---:|---:|---:|---:|---:|
| train | 2920 | 5789 | 120 | 1952 | 40 |
| val | 223 | 488 | 0 | 173 | 4 |
| test | 268 | 490 | 40 | 152 | 5 |
| 合计 | 3411 | 6767 | 160 | 2277 | 49 |

- 标签错误：0；MD5 完全相同重复图：0
- 门框光轴深度范围（由 3D 真值计算）：1.48–11.17 m
- 近似正对（frontal_deg ≤ 8°）标注框数量：1980（用于深度/角度误差评估）
- 标注框定义：门框四根红色横/竖管轴线交点（局部坐标 x=±0.75 m，y=0.6/1.8 m，z=0），与 1.5 m×1.2 m 的门框净尺寸一致。

## 来源明细

| 来源 | split | 轨迹 | 门 | 水况 | 图片 | 框 | 多门框 | 负样本 |
|---|---|---|---:|---|---:|---:|---:|---:|
| train_01 | train | A | 0 | training | 80 | 240 | 80 | 0 |
| train_02 | train | A | 1 | clear | 80 | 230 | 80 | 0 |
| train_03 | train | A | 2 | overcast | 80 | 80 | 0 | 0 |
| train_04 | train | A | 0 | green | 80 | 240 | 80 | 0 |
| train_05 | train | A | 1 | training | 80 | 160 | 53 | 0 |
| train_06 | train | A | 2 | clear | 80 | 93 | 13 | 0 |
| train_07 | train | A | 0 | overcast | 80 | 240 | 80 | 0 |
| train_08 | train | A | 1 | green | 80 | 230 | 80 | 0 |
| train_09 | train | B | None | training | 59 | 114 | 29 | 0 |
| train_10 | train | B | None | clear | 54 | 86 | 31 | 0 |
| train_11 | train | B | None | overcast | 59 | 130 | 56 | 0 |
| train_12 | train | B | None | green | 57 | 105 | 34 | 0 |
| train_13 | train | C | 0 | training | 80 | 160 | 80 | 0 |
| train_14 | train | C | 1 | clear | 80 | 226 | 80 | 0 |
| train_15 | train | C | 2 | overcast | 80 | 80 | 0 | 0 |
| train_16 | train | D | None | green | 40 | 0 | 0 | 40 |
| train_17 | train | D | None | training | 40 | 0 | 0 | 40 |
| train_18 | train | D | None | clear | 40 | 0 | 0 | 40 |
| val_01 | val | A | 0 | clear | 60 | 180 | 60 | 0 |
| val_02 | val | A | 2 | training | 60 | 81 | 21 | 0 |
| val_03 | val | B | None | overcast | 43 | 90 | 32 | 0 |
| val_04 | val | C | 1 | green | 60 | 137 | 60 | 0 |
| test_01 | test | A | 0 | clear | 60 | 180 | 60 | 0 |
| test_02 | test | A | 1 | training | 60 | 165 | 60 | 0 |
| test_03 | test | B | None | overcast | 48 | 85 | 32 | 0 |
| test_04 | test | C | 2 | green | 60 | 60 | 0 | 0 |
| test_05 | test | D | None | overcast | 40 | 0 | 0 | 40 |
| train_19 | train | A | 0 | green | 80 | 240 | 80 | 0 |
| train_20 | train | A | 1 | green | 80 | 221 | 80 | 0 |
| train_21 | train | A | 2 | green | 80 | 80 | 0 | 0 |
| train_22 | train | B | None | green | 57 | 93 | 32 | 0 |
| train_23 | train | B | None | green | 55 | 107 | 27 | 0 |
| train_24 | train | B | None | green | 59 | 116 | 43 | 0 |
| train_25 | train | C | 0 | green | 80 | 160 | 80 | 0 |
| train_26 | train | C | 1 | green | 80 | 160 | 80 | 0 |
| train_27 | train | C | 2 | green | 80 | 80 | 0 | 0 |
| train_28 | train | C | 0 | green | 80 | 240 | 80 | 0 |
| train_29 | train | C | 1 | green | 80 | 130 | 50 | 0 |
| train_30 | train | C | 2 | green | 80 | 80 | 0 | 0 |
| train_31 | train | C | 1 | green | 80 | 188 | 80 | 0 |
| train_32 | train | C | 1 | green | 80 | 160 | 80 | 0 |
| train_33 | train | C | 1 | green | 80 | 189 | 80 | 0 |
| train_34 | train | C | 1 | green | 80 | 186 | 80 | 0 |
| train_35 | train | C | 1 | green | 80 | 214 | 80 | 0 |
| train_36 | train | C | 1 | green | 80 | 187 | 80 | 0 |
| train_37 | train | C | 0 | green | 80 | 240 | 80 | 0 |
| train_38 | train | C | 0 | green | 80 | 144 | 64 | 0 |
| train_39 | train | C | 2 | green | 80 | 80 | 0 | 0 |
| train_40 | train | C | 2 | green | 80 | 80 | 0 | 0 |
