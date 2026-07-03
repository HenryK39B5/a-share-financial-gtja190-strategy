# Data Pipeline

## Data Categories

数据管线围绕四类信息组织：日频行情、财务报表、财报公告日期和基准指数行情。日频行情提供 OHLCV、成交额、市值、交易状态和含分红收益；财务报表提供利润表、资产负债表和现金流量表字段；公告日期用于 point-in-time 财务可见性；基准指数用于沪深 300 对比和少数 GTJA 指数条件因子。

The public repository does not redistribute licensed raw data or cleaned panels. Full reproduction requires a private archive that follows the directory contract described in `docs/reproducibility_public.md`.

## Point-In-Time Financial Data

财务数据以公告日为可见时点。每个 `symbol x signal_date` 只允许使用 `visible_at <= signal_date` 的最新财报记录。如果公告日缺失或异常，应回退到保守滞后规则，而不是使用自然期末报表日期直接匹配。

同一股票在同一信号日可能存在多条可见财报记录，排序规则是：可见日越晚越优先，报告期越晚越优先，同一报告期保留合并后的最后一条记录。这一规则的目标是模拟投资者在信号日能够真实获得的信息集合。

## Return Label Construction

持有期收益标签使用含分红日收益率复利计算，而不是用价格差分重构。月度标签定义为从调仓日之后到下一调仓日之间的累计总收益：

```text
next_period_return_total = prod(1 + return_with_dividend) - 1
```

这种口径与组合回测的收益推进一致，能够纳入现金分红带来的总收益影响。

## Comparable Price Handling

因子计算使用可比价格，交易执行使用原始交易价格。可比价格基于价格调整因子，在每个信号日附近构造窗口内一致的前复权价格序列，从而降低拆股、送转和除权对技术指标的机械冲击。

这一设计区分了两个问题：量价信号需要可比价格来识别真实价格行为，交易执行需要原始收盘价来估算成交金额、股数和整手约束。

## Monthly Signal Dates

主信号规则使用月末倒数第二个交易日生成信号，并在之后的可交易日调仓。这样可以避免“月末当天新披露信息立即用于月末收盘成交”的不现实假设。

信号日、调仓日和下一调仓日都保存在建模面板中，后续模型、收益标签和执行回测均围绕这些日期衔接。

## Stock Pool Filters

默认股票池过滤关注可交易性和样本质量，包括：信号日有行情、正常交易、调仓日和下一调仓日存在、未来持有期收益非空、市值达到最低阈值、过去 20 个交易日成交额均值达到最低阈值、有效交易日数量充足。

这些过滤不是为了追求更高回测收益，而是为了减少停牌、极低流动性、严重缺失和不可交易股票对研究结果的污染。

## Private Data Archive

私有归档应保存原始数据、清洗后 parquet、GTJA 长表、月度特征快照、建模面板、策略分数、回测净值、绩效摘要和质量检查。公开仓库只描述这些文件的目录契约，不包含实际数据。

## Public Repository Limitation

没有授权数据时，公开仓库只能运行单元测试和合成数据示例，不能完整复现真实回测数字。真实结果依赖数据供应商字段口径、公告日质量、复权因子质量和日收益字段定义。
