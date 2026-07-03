# Reproducibility

## Public Repository

公开仓库包含研究代码、测试、方法文档和脱敏汇总结果表。它可以用于理解项目结构、运行单元测试、复用因子和回测框架，但不包含授权市场数据和清洗后的真实研究面板。

## Private Data Archive

完整复现需要私有数据归档。归档应包含原始数据或清洗后数据、GTJA 因子落盘结果、月度信号快照、统一建模面板、策略分数、正式回测净值、结果表、质量摘要和元数据 JSON。

归档可以存放在本地硬盘或个人云盘中，但不应进入公开 git 历史。

## Expected Directory Layout

推荐在仓库外准备如下结构：

```text
private_archive/
  data_raw/
  data_processed/
    daily_returns_parts/
    income_statement.parquet
    balance_sheet.parquet
    cashflow_direct.parquet
    report_announcement.parquet
    adjust_factor.parquet
    index_daily.parquet
  outputs/
    gtja/
    ml_strategy/
    report_assets/
```

公开代码通过命令行参数接收这些路径，不应把绝对路径写死在代码或文档中。

## Environment Setup

使用 `uv` 安装依赖：

```powershell
uv sync
uv run pytest -q
```

如果在 Linux 远端运行，可以使用同样的 `pyproject.toml` 和 `uv.lock` 创建环境；也可以在已有 conda 环境中安装等价依赖。

## Rebuild Order

真实数据复现建议按以下顺序执行：

1. 清洗日行情、财务报表、公告表、复权因子和指数行情。
2. 计算 GTJA190 日频因子长表。
3. 从日频因子生成月度信号截面。
4. 构建统一月度建模面板和未来持有期收益标签。
5. 运行纯财务 Lasso/Ridge 策略。
6. 运行 GTJA190 + LightGBM 增强策略。
7. 运行固定成本和流动性约束交易执行回测。
8. 生成图表、绩效表和质量检查摘要。

## Validation Checks

复现时至少检查：财务可见日不晚于信号日、收益标签区间正确、Alpha030 不在特征集中、GTJA 特征数为 190、训练窗口只使用历史月份、买入股数满足 100 股整数倍、ADV 约束无违规、现金不显著为负、策略和基准区间一致。

## Known Non-Reproducible Parts

公开仓库不包含授权数据、远端机器状态、私有报告 Word/PDF、生成式插图和个人路径。因此，没有私有归档时无法重建真实净值曲线和完整结果表。

如果使用不同数据供应商或不同字段口径，结果可能发生变化，尤其是财报公告日、含分红收益率、停复牌状态、成交额单位和复权因子口径。
