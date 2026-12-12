# EDFM 压力场 GNN

使用图神经网络预测嵌入式裂缝介质中 0–20 s 的单相压力场。仓库提供最终预测代码、一个可复现的盲测样例、完整盲测指标和已冻结的模型权重。

![盲测中位工况的 EDFM、GNN 与局部误差](reports/median_pressure.png)

## 最终盲测

在 1 m × 1 m 合成域的 30 个未见裂缝几何上评估了 48 个工况，覆盖不同井位、井控、基质渗透率和网格。模型权重和路由规则在评分前冻结。同一几何的参数配对计为同一个几何家庭。

| 指标 | 最终结果 |
|---|---:|
| 低于 10% NRMSE | 29 / 48 |
| 低于 5% NRMSE | 2 / 48 |
| 工况 NRMSE 算术平均 | 10.71% |
| 工况 NRMSE 中位数 | 8.61% |
| 符合专项路由且低于 10% NRMSE | 18 / 20 |

- [48 个工况的逐例指标](reports/blind48_metrics.csv)
- [同几何参数配对](reports/paired_response_summary.csv)
- [最差工况压力场](reports/worst_pressure.png)
- [模型、评分口径和适用范围](docs/model_and_evaluation.md)

## 运行单例

使用 Python 3.10。在项目根目录安装依赖，并将 [v0.1.0 Release](https://github.com/AKlrane/edfm-pressure-gnn/releases/tag/v0.1.0) 中的 `epoch_98.pt` 和 `dense_pass_06.pt` 下载到 `weights/`。小样例随仓库提供，运行所需的图和参考压力已经导出。

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.0
python -m pip install -e .
python -m edfm_gnn.cli predict --case examples/wfinal_f02_moved02_anchor_g61/case.json --output outputs/prediction.npz
python -m edfm_gnn.cli evaluate --case examples/wfinal_f02_moved02_anchor_g61/case.json --output outputs/metrics.json
~~~

样例预期 RMSE 为 **0.38335 MPa**，NRMSE 为 **7.667%**。把 Release 的 `blind48_graphs_and_labels.zip` 解压后，可以用同一个评价入口重算整批盲测。详见[复现步骤](docs/reproduce.md)。

## 来源

数据由基于 GEOS 的 EDFM 数值实验生成。模型的图网络和循环状态设计借鉴 Ju 等人的 MGN-LSTM，独立井位与工况评估参考 Tang 与 Durlofsky。第三方来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
