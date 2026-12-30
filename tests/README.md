# 测试

Python功能测试：`python -m unittest discover -s tests -v`。

R计算对照：在仓库根目录执行 `Rscript tests/test_mixed_models.R`，比较完整平衡配对面板的优化计算与标准KR及Tukey计算。测试数据由固定种子在测试函数中创建。
