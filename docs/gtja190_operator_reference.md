# GTJA190 Operator Reference

## Field Inputs

GTJA190 因子主要使用 `open`、`high`、`low`、`close`、`volume`、`amount`、`vwap`、`returns` 和基准指数开收盘字段。信号计算采用可比价格字段，成交和组合会计仍使用原始价格。

`vwap` 通常由成交额除以成交量派生。`adv` 表示过去一段时间平均成交额或平均成交量，本项目在交易执行中使用 ADV20 成交额约束，在部分量价因子中使用 rolling mean volume 表示成交活跃度。

## Cross-Sectional Operators

- `rank`: 在同一交易日截面对股票排序，通常返回百分位排序。它让不同量纲的价量表达式变成可比较的相对信号。
- `scale`: 将截面信号缩放到稳定尺度。当前实现更多使用 rank 和后续模型处理，scale 主要作为公式语义说明。
- `signedpower`: 保留原值符号并对绝对值做幂变换，用于放大强信号同时保留方向。

## Time-Series Operators

- `delay(x, n)`: 取同一股票 n 个交易日前的值。
- `delta(x, n)`: 当前值减去 n 日前值。
- `returns`: 通常表示收益率，可来自含分红或不含分红字段；GTJA 信号中更偏向价格变化，策略标签中使用含分红收益。
- `sum(x, n)`: n 日滚动求和。
- `mean(x, n)`: n 日滚动均值。
- `stddev(x, n)`: n 日滚动标准差。

## Rolling Statistics

- `correlation(x, y, n)`: 同一股票两个序列的 n 日滚动相关系数，是价量联动因子的核心。
- `covariance(x, y, n)`: n 日滚动协方差，保留量纲信息，通常比相关系数对波动尺度更敏感。
- `ts_min(x, n)` / `ts_max(x, n)`: n 日滚动最小值和最大值。
- `ts_rank(x, n)`: 当前值在自身过去 n 日窗口中的排序，用于识别相对历史位置。
- `ts_argmin(x, n)` / `ts_argmax(x, n)`: 最近 n 日窗口中最小值或最大值所在位置，GTJA 原文中常见为 `LOWDAY` 和 `HIGHDAY`。

## Decay And Weighted Operators

- `decay_linear(x, n)`: 对最近 n 日按线性权重加权，越近日期权重越高。
- `sma(x, n, m)`: 中国技术指标常见的递推平滑移动平均，不等同于简单移动平均。
- `wma(x, n)`: 加权移动平均。
- `prod(x, n)`: n 日滚动乘积，适合处理复利或连续比例项。

## Price-Volume Derived Inputs

- `adv`: rolling average daily volume or amount。本项目交易执行中的 ADV20 使用成交额，因子中的 `MEAN(VOLUME,n)` 使用成交量。
- `vwap`: 成交额与成交量推导的成交均价近似，常用于衡量收盘价相对日内成交重心的偏离。
- `HD` / `LD` / `TR`: 高低价方向和真实波幅类派生量，用于 DMI/ADX 风格因子。
- `DTM` / `DBM`: 开盘价相对前一日开盘价的上行和下行力量，用于趋势强弱类指标。

## Implementation Caveats

GTJA 公式来自表格化研究资料，部分表达式存在排版紧凑、括号省略或 OCR 易错的问题。本项目在实现前对公式做了人工复核，并对少数有歧义的公式采用可运行且可解释的近似版本。

`Alpha030` 未实现，因为它需要 MKT、SMB、HML 等外部风格因子收益，不属于本项目统一数据管线。
