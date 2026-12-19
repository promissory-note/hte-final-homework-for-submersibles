# 数据集统计

## 划分总览

| split | 图片数 | 标注框数 | 平均框/图 | 素材来源数 |
|---|---:|---:|---:|---:|
| train | 5430 | 7565 | 1.393 | 38 |
| val | 632 | 992 | 1.57 | 6 |
| test | 718 | 1092 | 1.521 | 6 |
| 合计 | 6780 | 9649 | | 50 |

## 各数字统计（图片数 / 标注框数）

| 数字 | train 图片 | train 框 | val 图片 | val 框 | test 图片 | test 框 | 合计框 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 759 | 759 | 96 | 96 | 105 | 105 | 960 |
| 1 | 718 | 718 | 111 | 111 | 125 | 125 | 954 |
| 2 | 845 | 845 | 119 | 119 | 130 | 130 | 1094 |
| 3 | 703 | 703 | 130 | 130 | 103 | 103 | 936 |
| 4 | 775 | 775 | 106 | 106 | 105 | 105 | 986 |
| 5 | 791 | 791 | 63 | 63 | 95 | 95 | 949 |
| 6 | 786 | 786 | 95 | 95 | 114 | 114 | 995 |
| 7 | 748 | 748 | 82 | 82 | 107 | 107 | 937 |
| 8 | 766 | 766 | 77 | 77 | 110 | 110 | 953 |
| 9 | 674 | 674 | 113 | 113 | 98 | 98 | 885 |

说明：同一画面内 10 个数字不会重复出现，因此每类的图片数与标注框数相同。

## 数据检查
- 标签格式错误：0 条
- 完全相同图片（MD5）：0 组
- 图片尺寸异常：0 张（均为 1280×720）
- 自动标注过滤：出画/截断 `partial_card` 2556 帧，无有效数字 `no_card` 1344 帧
- 框宽（像素）：最小 29.8，P10 39.2，中位数 57.4，P90 145.1，最大 269.9
- 每图目标数分布：1 个目标 4146 张，2 个目标 2399 张，3 个目标 235 张
- dHash 近重复检查（跨集合最近距离，0 为最相似）：test_vs_train: min=1, ≤2 有 33 对；test_vs_val: min=0, ≤2 有 7 对；val_vs_train: min=1, ≤2 有 45 对。人工抽查最相近对，均为不同号牌顺序/水况/位姿的独立画面，无重复素材。

## 素材来源

| 来源 ID | split | 轨迹类型 | 水况 | 帧数 | 框数 | 号牌顺序（沿绳） |
|---|---|---|---|---:|---:|---|
| train_01 | train | A | training | 150 | 240 | 2307614859 |
| train_02 | train | A | clear | 150 | 200 | 8964203157 |
| train_03 | train | B | overcast | 150 | 286 | 9307281645 |
| train_04 | train | C | green | 102 | 102 | 1597268340 |
| train_05 | train | A | training | 150 | 232 | 9265031478 |
| train_06 | train | A | overcast | 150 | 232 | 0163958247 |
| train_07 | train | B | clear | 150 | 299 | 0431872569 |
| train_08 | train | C | green | 136 | 136 | 2145038697 |
| train_09 | train | A | training | 148 | 227 | 5139748602 |
| train_10 | train | B | overcast | 150 | 294 | 2740658931 |
| train_11 | train | A | training | 138 | 220 | 3756218490 |
| train_12 | train | C | green | 100 | 100 | 0725189436 |
| train_13 | train | A | clear | 132 | 190 | 8519467032 |
| train_14 | train | A | overcast | 131 | 210 | 7123068459 |
| train_15 | train | B | training | 150 | 302 | 3078519246 |
| train_16 | train | C | clear | 138 | 138 | 8104539627 |
| train_17 | train | A | green | 150 | 196 | 7590362841 |
| train_18 | train | B | overcast | 150 | 301 | 2938640157 |
| train_19 | train | A | training | 147 | 226 | 1740958623 |
| train_20 | train | C | clear | 141 | 141 | 1428693705 |
| train_21 | train | A | overcast | 150 | 218 | 6587230491 |
| train_22 | train | A | green | 147 | 231 | 6874152930 |
| train_23 | train | B | training | 150 | 273 | 4219873650 |
| train_24 | train | C | clear | 135 | 135 | 1645780293 |
| train_25 | train | A | training | 148 | 222 | 3189456207 |
| train_26 | train | B | overcast | 150 | 281 | 4297305861 |
| train_27 | train | A | green | 150 | 206 | 7520918346 |
| train_28 | train | C | clear | 114 | 114 | 3975408126 |
| train_29 | train | A | training | 150 | 218 | 6012973485 |
| train_30 | train | A | green | 150 | 222 | 0674253981 |
| val_01 | val | A | clear | 110 | 159 | 4021976583 |
| val_02 | val | B | training | 120 | 248 | 0965137428 |
| val_03 | val | A | overcast | 97 | 167 | 5809362147 |
| val_04 | val | C | green | 102 | 102 | 7849310526 |
| val_05 | val | B | training | 120 | 233 | 0942381756 |
| val_06 | val | C | overcast | 83 | 83 | 8701492563 |
| test_01 | test | A | clear | 130 | 201 | 9738405126 |
| test_02 | test | B | training | 130 | 251 | 4625178903 |
| test_03 | test | A | overcast | 130 | 175 | 8350672941 |
| test_04 | test | C | green | 96 | 96 | 2480769531 |
| test_05 | test | B | training | 130 | 267 | 5261304987 |
| test_06 | test | C | overcast | 102 | 102 | 4271360895 |
| train_31 | train | C | clear | 150 | 150 | 9640587132 |
| train_32 | train | C | clear | 150 | 150 | 3128504697 |
| train_33 | train | C | clear | 150 | 150 | 6281409537 |
| train_34 | train | C | training | 123 | 123 | 7180693452 |
| train_35 | train | C | training | 150 | 150 | 3467908125 |
| train_36 | train | C | overcast | 150 | 150 | 2730168459 |
| train_37 | train | C | green | 150 | 150 | 0219563478 |
| train_38 | train | C | clear | 150 | 150 | 5381246790 |
