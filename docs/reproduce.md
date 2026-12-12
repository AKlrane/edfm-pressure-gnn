# 复现步骤

## 1. 准备 Python 环境

建议使用 Python 3.10 和独立虚拟环境。参考运行环境使用 NumPy 1.24.3、SciPy 1.13.1 和 PyTorch 2.2.0。快速检查建议安装 PyTorch 的 CPU 构建。在项目根目录执行：

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.0
python -m pip install -e .
~~~

从 [v0.1.0 Release](https://github.com/AKlrane/edfm-pressure-gnn/releases/tag/v0.1.0) 下载两份权重到 `weights/`，用 Release 中的 `SHA256SUMS` 或 `configs/model.json` 核对权重字节。

## 2. 跑仓库里的单例

~~~bash
python -m edfm_gnn.cli predict --case examples/wfinal_f02_moved02_anchor_g61/case.json --output outputs/prediction.npz
python -m edfm_gnn.cli evaluate --case examples/wfinal_f02_moved02_anchor_g61/case.json --output outputs/metrics.json
~~~

`predict` 从静态图产生预测场。`evaluate` 在预测结束后对齐 EDFM 标签并计算指标。结果中记录实际调用了哪一份模型。已使用同一个算例复核 46 帧预测，参考 NRMSE 为 7.667%。

## 3. 复核 48 个工况

下载并解压 Release 中的 `blind48_graphs_and_labels.zip`，保持压缩包内相对路径。将 `--manifest` 指向解压后的 `manifest.json`。如果已装好匹配的 CUDA PyTorch，也可使用 `--device cuda`。

~~~bash
python -m edfm_gnn.cli evaluate --manifest benchmark/manifest.json --output outputs/benchmark_metrics.json
~~~

该步骤从已导出的图和 EDFM 标签重做 GNN 预测与评分。仓库 `reports/` 保存发布时的逐例指标及参数配对结果。

## 4. 查看数值正演输入

样例目录保留原始 XML 和裂缝几何。全量数据包中的合成算例按几何家庭组织。重跑 EDFM 时需要带相应离散算子导出能力的 GEOS 构建。发布版 Quickstart 使用已经导出的图、算子和压力参考，可用于核对同一套模型和评分口径。
