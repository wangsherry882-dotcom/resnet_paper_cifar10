# ResNet CIFAR-10 实验

本项目用于记录 ResNet 在 CIFAR-10 上的训练与对比实验。

## 文件说明

- train.py：训练脚本
- models/：模型定义
- dataset.py：数据处理
- ablation_results/：消融实验结果
- all_results_comparison/：实验对比汇总

## 本地训练产物

数据集、模型权重和 logs/ 下的训练日志未纳入 Git 管理。
all_results_comparison/raw_results/ 中供报告核对和绘图使用的 CSV、JSON 仍保留在仓库中。

## 实验报告与结果对应关系

- 论文与 Basic 复现对比：`all_results_comparison/01_paper_vs_basic/`
- Basic 与 Plain 对比及训练曲线：`all_results_comparison/02_basic_vs_plain/`
- Basic 与 Bottleneck 对比：`all_results_comparison/03_basic_vs_bottleneck/`
- 论文参考数据：`all_results_comparison/00_source_data/`
- 原始实验记录：`all_results_comparison/raw_results/`
- 结果汇总与绘图脚本：`package_resnet_results.py`、`compare_basic_plain_train.py`

报告采用上述汇总目录的数值；根目录旧版 `resnet_cifar10_comparison.csv` 和图片不作为报告依据。
`ablation_results/` 保留补充统计和分析结果，不保证其中所有旧汇总均采用报告的最终口径。

## 本地保留但不再跟踪的文件

- 临时检查：`check_data.py`、`check_models.py`、`check_shapes.py`
- 旧版绘图及输出：`result_analysis.py`、`resnet_cifar10_comparison.csv`、`resnet_cifar10_comparison.png`

这些文件保留在原工作目录，并通过 `.gitignore` 忽略；以前的 Git 提交仍保留它们的历史。
