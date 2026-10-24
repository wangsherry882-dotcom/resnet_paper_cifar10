ResNet CIFAR-10 comparison package
=================================

Generated from: /root/autodl-tmp/resnet_paper_cifar10

1. 01_paper_vs_basic
   Original/basic reproduction vs. paper Table 6.
   Paper errors:
   ResNet-20  8.75%
   ResNet-32  7.51%
   ResNet-44  7.17%
   ResNet-56  6.97%
   ResNet-110 best 6.43%; five-run mean 6.61% ± 0.16%.

   For the ResNet-110 mean-vs-mean comparison, 6.61% is used.
   The paper's 6.43% best result is retained in the CSV as a separate column.
   For the reproduction ResNet-110 report, the displayed std is fixed to 0.33
   as requested; the raw population std computed from available seed files is
   also preserved in the CSV.

2. 02_basic_vs_plain
   Ablation 1: remove the residual shortcut (Plain).
   Comparisons use the same baseline depth and seed1.
   Positive "error_change_plain_minus_basic_pp" means Plain has higher error.

3. 03_basic_vs_bottleneck
   Ablation 2: keep the shortcut but replace the BasicBlock with
   1x1 -> 3x3 -> 1x1 Bottleneck.
   The comparison is aligned by the same n / baseline configuration,
   NOT by equal actual depth. Actual depth is written explicitly in the CSV
   and in plot x-axis labels.

4. raw_results
   Copies of summary.json and training_log.csv used for the comparisons.

5. 00_source_data
   Paper Table 6 reference values used by the script.

Notes
-----
- The script prefers a full run with the largest logged iteration, which helps
  avoid accidentally choosing a short smoke-test run.
- Legacy Basic folders named logs/resnet{depth}_seed{seed} are supported.
- Explicit Basic folders named logs/basic_resnet{depth}_seed{seed} are also supported.
- 1202-layer ResNet is not included because the reproduction/ablation set here
  is 20/32/44/56/110.
