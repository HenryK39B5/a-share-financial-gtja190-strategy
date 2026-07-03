# GTJA190 Factor Handbook

## Scope

This handbook summarizes the 190 GTJA price-volume factors implemented in this repository. The original GTJA factor system contains 191 numbered alphas; this project implements 190 comparable-price factors and excludes Alpha030 because it requires external style factor returns.

The table is intentionally compact. It is a public implementation guide, not a redistribution of the original research report. For exact implementation details, read `research/factors/gtja_calculator.py` and the unit tests under `tests/`.

## Formula Families

The implemented factors mainly fall into these families:

- Price reversal and momentum based on lagged close, open, high, and low values.
- Volume and liquidity pressure using volume, amount, ADV-style rolling averages, and VWAP.
- Price-volume correlation and covariance signals.
- Moving-average, volatility, and oscillator-style indicators.
- Benchmark-conditional factors using CSI 300 index open/close fields where required.

## Factor Table

| Factor | Family | Main Fields | Main Operators | Implementation Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Alpha001 | Volume and liquidity | CLOSE, OPEN, VOLUME | CORR, DELTA, RANK | implemented | Comparable-price implementation. |
| Alpha002 | Price action | CLOSE, HIGH, LOW | DELTA | implemented | Comparable-price implementation. |
| Alpha003 | Price action | CLOSE, HIGH, LOW | SUM | implemented | Comparable-price implementation. |
| Alpha004 | Volume and liquidity | CLOSE, VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha005 | Volume and liquidity | HIGH, VOLUME | CORR, TSMAX, TSRANK | implemented | Comparable-price implementation. |
| Alpha006 | Cross-sectional rank | HIGH, OPEN | DELTA, RANK | implemented | Comparable-price implementation. |
| Alpha007 | Volume and liquidity | CLOSE, VOLUME, VWAP | DELTA, RANK, TSMAX, TSMIN | implemented | Comparable-price implementation. |
| Alpha008 | VWAP and price deviation | HIGH, LOW, VWAP | DELTA, RANK | implemented | Comparable-price implementation. |
| Alpha009 | Volume and liquidity | HIGH, LOW, VOLUME | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha010 | Cross-sectional rank | CLOSE, RET | RANK, STD, TSMAX | implemented | Comparable-price implementation. |
| Alpha011 | Volume and liquidity | CLOSE, HIGH, LOW, VOLUME | SUM | implemented | Comparable-price implementation. |
| Alpha012 | VWAP and price deviation | CLOSE, OPEN, VWAP | RANK, SUM | implemented | Comparable-price implementation. |
| Alpha013 | VWAP and price deviation | HIGH, LOW, VWAP | derived | implemented | Comparable-price implementation. |
| Alpha014 | Momentum or reversal | CLOSE | DELAY | implemented | Comparable-price implementation. |
| Alpha015 | Momentum or reversal | CLOSE, OPEN | DELAY | implemented | Comparable-price implementation. |
| Alpha016 | Volume and liquidity | VOLUME, VWAP | CORR, RANK, TSMAX | implemented | Comparable-price implementation. |
| Alpha017 | VWAP and price deviation | CLOSE, VWAP | DELTA, MAX, RANK | implemented | Comparable-price implementation. |
| Alpha018 | Momentum or reversal | CLOSE | DELAY | implemented | Comparable-price implementation. |
| Alpha019 | Return reversal or momentum | CLOSE | derived | implemented | Comparable-price implementation. |
| Alpha020 | Momentum or reversal | CLOSE | DELAY | implemented | Comparable-price implementation. |
| Alpha021 | Moving-average trend | CLOSE | MEAN, REGBETA | implemented | Comparable-price implementation. |
| Alpha022 | Momentum or reversal | derived | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha023 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha024 | Momentum or reversal | CLOSE | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha025 | Volume and liquidity | VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha026 | VWAP and price deviation | CLOSE, VWAP | CORR, DELAY, SUM | implemented | Comparable-price implementation. |
| Alpha027 | Return reversal or momentum | CLOSE | WMA | implemented | Comparable-price implementation. |
| Alpha028 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha029 | Volume and liquidity | CLOSE, VOLUME | DELAY | implemented | Comparable-price implementation. |
| Alpha031 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha032 | Volume and liquidity | HIGH, VOLUME | CORR, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha033 | Volume and liquidity | LOW, VOLUME | RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha034 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha035 | Volume and liquidity | OPEN, VOLUME | CORR, DECAYLINEAR, DELTA, MIN, RANK | implemented | Comparable-price implementation. |
| Alpha036 | Volume and liquidity | VOLUME, VWAP | CORR, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha037 | Cross-sectional rank | OPEN, RET | DELAY, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha038 | Moving-average trend | HIGH | DELTA, MEAN | implemented | Comparable-price implementation. |
| Alpha039 | Volume and liquidity | CLOSE, OPEN, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MEAN, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha040 | Volume and liquidity | VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha041 | VWAP and price deviation | VWAP | DELTA, MAX, RANK | implemented | Comparable-price implementation. |
| Alpha042 | Volume and liquidity | HIGH, VOLUME | CORR, RANK, STD | implemented | Comparable-price implementation. |
| Alpha043 | Volume and liquidity | VOLUME | SUM | implemented | Comparable-price implementation. |
| Alpha044 | Volume and liquidity | LOW, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MEAN, TSRANK | implemented | Comparable-price implementation. |
| Alpha045 | Volume and liquidity | CLOSE, OPEN, VOLUME, VWAP | CORR, DELTA, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha046 | Price action | CLOSE | derived | implemented | Comparable-price implementation. |
| Alpha047 | Price action | CLOSE | SMA | implemented | Comparable-price implementation. |
| Alpha048 | Volume and liquidity | VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha049 | Price action | HIGH, LOW | derived | implemented | Comparable-price implementation. |
| Alpha050 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha051 | Price action | HIGH, LOW | derived | implemented | Comparable-price implementation. |
| Alpha052 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha053 | Momentum or reversal | CLOSE | COUNT, DELAY | implemented | Comparable-price implementation. |
| Alpha054 | Price-volume correlation | CLOSE, OPEN | CORR, RANK, STD | implemented | The original table omits the STD window; this implementation uses a 10-day window consistent with the companion correlation term. |
| Alpha055 | Price action | derived | SUM | implemented | Comparable-price implementation. |
| Alpha056 | Volume and liquidity | OPEN, VOLUME | CORR, MEAN, RANK, SUM, TSMIN | implemented | Comparable-price implementation. |
| Alpha057 | Price action | CLOSE, HIGH, LOW | SMA, TSMAX, TSMIN | implemented | Comparable-price implementation. |
| Alpha058 | Momentum or reversal | CLOSE | COUNT, DELAY | implemented | Comparable-price implementation. |
| Alpha059 | Price action | CLOSE, HIGH, LOW | SUM | implemented | Comparable-price implementation. |
| Alpha060 | Volume and liquidity | CLOSE, HIGH, LOW, VOLUME | SUM | implemented | Comparable-price implementation. |
| Alpha061 | Volume and liquidity | LOW, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MAX, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha062 | Volume and liquidity | HIGH, VOLUME | CORR, RANK | implemented | Comparable-price implementation. |
| Alpha063 | Momentum or reversal | CLOSE | DELAY, MAX, SMA | implemented | Comparable-price implementation. |
| Alpha064 | Volume and liquidity | CLOSE, VOLUME, VWAP | CORR, DECAYLINEAR, MAX, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha065 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha066 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha067 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha068 | Volume and liquidity | HIGH, LOW, VOLUME | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha069 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha070 | Volume and liquidity | AMOUNT | STD | implemented | Comparable-price implementation. |
| Alpha071 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha072 | Price action | CLOSE | SMA | implemented | Comparable-price implementation. |
| Alpha073 | Volume and liquidity | CLOSE, VOLUME, VWAP | CORR, DECAYLINEAR, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha074 | Volume and liquidity | LOW, VOLUME, VWAP | CORR, MEAN, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha075 | Price action | BENCHMARKINDEXCLOSE, BENCHMARKINDEXOPEN, CLOSE, OPEN | COUNT | implemented | Uses benchmark index open/close fields. |
| Alpha076 | Volume and liquidity | VOLUME | MEAN, STD | implemented | Comparable-price implementation. |
| Alpha077 | Volume and liquidity | HIGH, LOW, VOLUME, VWAP | CORR, DECAYLINEAR, MEAN, MIN, RANK | implemented | Comparable-price implementation. |
| Alpha078 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha079 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha080 | Volume and liquidity | VOLUME | DELAY | implemented | Comparable-price implementation. |
| Alpha081 | Volume and liquidity | VOLUME | SMA | implemented | Comparable-price implementation. |
| Alpha082 | Price action | CLOSE | SMA | implemented | Comparable-price implementation. |
| Alpha083 | Volume and liquidity | HIGH, VOLUME | COVARIANCE, RANK | implemented | Comparable-price implementation. |
| Alpha084 | Volume and liquidity | VOLUME | SUM | implemented | Comparable-price implementation. |
| Alpha085 | Volume and liquidity | CLOSE, VOLUME | DELTA, MEAN, TSRANK | implemented | Comparable-price implementation. |
| Alpha086 | Price action | CLOSE | derived | implemented | Comparable-price implementation. |
| Alpha087 | VWAP and price deviation | HIGH, LOW, OPEN, VWAP | DECAYLINEAR, DELTA, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha088 | Momentum or reversal | CLOSE | DELAY | implemented | Comparable-price implementation. |
| Alpha089 | Price action | derived | SMA | implemented | Comparable-price implementation. |
| Alpha090 | Volume and liquidity | VOLUME, VWAP | CORR, RANK | implemented | Comparable-price implementation. |
| Alpha091 | Volume and liquidity | CLOSE, LOW, VOLUME | CORR, MAX, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha092 | Volume and liquidity | CLOSE, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MAX, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha093 | Price action | OPEN | SUM | implemented | Comparable-price implementation. |
| Alpha094 | Volume and liquidity | VOLUME | SUM | implemented | Comparable-price implementation. |
| Alpha095 | Volume and liquidity | AMOUNT | STD | implemented | Comparable-price implementation. |
| Alpha096 | Price action | derived | SMA | implemented | Comparable-price implementation. |
| Alpha097 | Volume and liquidity | VOLUME | STD | implemented | Comparable-price implementation. |
| Alpha098 | Price action | CLOSE | DELTA | implemented | Comparable-price implementation. |
| Alpha099 | Volume and liquidity | CLOSE, VOLUME | COVARIANCE, RANK | implemented | Comparable-price implementation. |
| Alpha100 | Volume and liquidity | VOLUME | STD | implemented | Comparable-price implementation. |
| Alpha101 | Volume and liquidity | CLOSE, HIGH, VOLUME, VWAP | CORR, MEAN, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha102 | Volume and liquidity | VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha103 | Price action | LOW | LOWDAY | implemented | Comparable-price implementation. |
| Alpha104 | Volume and liquidity | CLOSE, HIGH, VOLUME | CORR, DELTA, RANK, STD | implemented | Comparable-price implementation. |
| Alpha105 | Volume and liquidity | OPEN, VOLUME | CORR, RANK | implemented | Comparable-price implementation. |
| Alpha106 | Momentum or reversal | CLOSE | DELAY | implemented | Comparable-price implementation. |
| Alpha107 | Cross-sectional rank | CLOSE, HIGH, LOW, OPEN | DELAY, RANK | implemented | Comparable-price implementation. |
| Alpha108 | Volume and liquidity | HIGH, VOLUME, VWAP | CORR, MEAN, MIN, RANK | implemented | Comparable-price implementation. |
| Alpha109 | Price action | HIGH, LOW | SMA | implemented | Comparable-price implementation. |
| Alpha110 | Momentum or reversal | CLOSE, HIGH, LOW | DELAY, MAX, SUM | implemented | Comparable-price implementation. |
| Alpha111 | Volume and liquidity | VOLUME | SMA | implemented | Comparable-price implementation. |
| Alpha112 | Price action | CLOSE | DELTA | implemented | Comparable-price implementation. |
| Alpha113 | Volume and liquidity | CLOSE, VOLUME | CORR, DELAY, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha114 | Volume and liquidity | VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha115 | Volume and liquidity | CLOSE, HIGH, LOW, VOLUME | CORR, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha116 | Price action | CLOSE | REGBETA | implemented | Comparable-price implementation. |
| Alpha117 | Volume and liquidity | CLOSE, HIGH, LOW, RET, VOLUME | TSRANK | implemented | Comparable-price implementation. |
| Alpha118 | Price action | HIGH, LOW, OPEN | SUM | implemented | Comparable-price implementation. |
| Alpha119 | Volume and liquidity | OPEN, VOLUME, VWAP | CORR, DECAYLINEAR, MEAN, MIN, RANK, SUM, TSRANK | implemented | Comparable-price implementation. |
| Alpha120 | VWAP and price deviation | CLOSE, VWAP | RANK | implemented | Comparable-price implementation. |
| Alpha121 | Volume and liquidity | VOLUME, VWAP | CORR, MEAN, MIN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha122 | Price action | CLOSE | SMA | implemented | Comparable-price implementation. |
| Alpha123 | Volume and liquidity | HIGH, LOW, VOLUME | CORR, MEAN, RANK, SUM | implemented | Comparable-price implementation. |
| Alpha124 | VWAP and price deviation | CLOSE, VWAP | DECAYLINEAR, RANK, TSMAX | implemented | Comparable-price implementation. |
| Alpha125 | Volume and liquidity | CLOSE, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha126 | Price action | CLOSE, HIGH, LOW | derived | implemented | Comparable-price implementation. |
| Alpha127 | Moving-average trend | CLOSE | MAX, MEAN | implemented | Comparable-price implementation. |
| Alpha128 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha129 | Price action | CLOSE | SUM | implemented | Comparable-price implementation. |
| Alpha130 | Volume and liquidity | HIGH, LOW, VOLUME, VWAP | CORR, DECAYLINEAR, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha131 | Volume and liquidity | CLOSE, VOLUME, VWAP | CORR, DELTA, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha132 | Volume and liquidity | AMOUNT | MEAN | implemented | Comparable-price implementation. |
| Alpha133 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha134 | Volume and liquidity | CLOSE, VOLUME | DELAY | implemented | Comparable-price implementation. |
| Alpha135 | Momentum or reversal | CLOSE | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha136 | Volume and liquidity | OPEN, RET, VOLUME | CORR, DELTA, RANK | implemented | Comparable-price implementation. |
| Alpha137 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha138 | Volume and liquidity | LOW, VOLUME, VWAP | CORR, DECAYLINEAR, DELTA, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha139 | Volume and liquidity | OPEN, VOLUME | CORR | implemented | Comparable-price implementation. |
| Alpha140 | Volume and liquidity | CLOSE, VOLUME | CORR, DECAYLINEAR, MEAN, MIN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha141 | Volume and liquidity | HIGH, VOLUME | CORR, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha142 | Volume and liquidity | CLOSE, VOLUME | DELTA, MEAN, RANK, TSRANK | implemented | Comparable-price implementation. |
| Alpha143 | Return reversal or momentum | CLOSE | derived | implemented | Comparable-price implementation. |
| Alpha144 | Volume and liquidity | AMOUNT, CLOSE | COUNT, SUMIF | implemented | Comparable-price implementation. |
| Alpha145 | Volume and liquidity | VOLUME | MEAN | implemented | Comparable-price implementation. |
| Alpha146 | Price-volume correlation | derived | COVARIANCE | implemented | Comparable-price implementation. |
| Alpha147 | Moving-average trend | CLOSE | MEAN, REGBETA | implemented | Comparable-price implementation. |
| Alpha148 | Volume and liquidity | OPEN, VOLUME | CORR, MEAN, RANK, SUM, TSMIN | implemented | Comparable-price implementation. |
| Alpha149 | Return reversal or momentum | derived | REGBETA | implemented | Uses benchmark down-market filtering and regression beta. |
| Alpha150 | Volume and liquidity | CLOSE, HIGH, LOW, VOLUME | derived | implemented | Comparable-price implementation. |
| Alpha151 | Momentum or reversal | CLOSE | DELAY, SMA | implemented | Comparable-price implementation. |
| Alpha152 | Momentum or reversal | CLOSE | DELAY, MEAN, SMA | implemented | Comparable-price implementation. |
| Alpha153 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha154 | Volume and liquidity | VOLUME, VWAP | CORR, MEAN, MIN | implemented | Comparable-price implementation. |
| Alpha155 | Volume and liquidity | VOLUME | SMA | implemented | Comparable-price implementation. |
| Alpha156 | VWAP and price deviation | LOW, OPEN, VWAP | DECAYLINEAR, DELTA, MAX, RANK | implemented | Comparable-price implementation. |
| Alpha157 | Cross-sectional rank | RET | DELAY, MIN, PROD, RANK, SUM, TSMIN, TSRANK | implemented | Implemented as a runnable approximation of a compact nested expression; monitor coverage and outliers. |
| Alpha158 | Price action | CLOSE, HIGH, LOW | SMA | implemented | Comparable-price implementation. |
| Alpha159 | Price action | CLOSE | derived | implemented | Comparable-price implementation. |
| Alpha160 | Momentum or reversal | CLOSE | DELAY, SMA, STD | implemented | Comparable-price implementation. |
| Alpha161 | Moving-average trend | derived | MEAN | implemented | Comparable-price implementation. |
| Alpha162 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha163 | Volume and liquidity | CLOSE, HIGH, RET, VOLUME, VWAP | MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha164 | Price action | CLOSE, HIGH, LOW | MIN, SMA | implemented | Comparable-price implementation. |
| Alpha165 | Moving-average trend | CLOSE | MAX, MEAN, MIN, STD, SUMAC | implemented | SUMAC expression follows an oscillator-style interpretation. |
| Alpha166 | Return reversal or momentum | derived | derived | implemented | Comparable-price implementation. |
| Alpha167 | Momentum or reversal | CLOSE | DELAY, MAX, SUM | implemented | Comparable-price implementation. |
| Alpha168 | Volume and liquidity | VOLUME | MEAN | implemented | Comparable-price implementation. |
| Alpha169 | Momentum or reversal | CLOSE | DELTA, SMA | implemented | Comparable-price implementation. |
| Alpha170 | Volume and liquidity | CLOSE, HIGH, VOLUME, VWAP | DELTA, RANK | implemented | Comparable-price implementation. |
| Alpha171 | Price action | CLOSE, HIGH, LOW, OPEN | derived | implemented | Comparable-price implementation. |
| Alpha172 | Price action | derived | derived | implemented | Comparable-price implementation. |
| Alpha173 | Price action | CLOSE | SMA | implemented | Comparable-price implementation. |
| Alpha174 | Momentum or reversal | CLOSE | DELAY, SMA, STD | implemented | Comparable-price implementation. |
| Alpha175 | Moving-average trend | derived | MEAN | implemented | Comparable-price implementation. |
| Alpha176 | Volume and liquidity | CLOSE, VOLUME | CORR, RANK | implemented | Comparable-price implementation. |
| Alpha177 | Price action | HIGH | HIGHDAY | implemented | Comparable-price implementation. |
| Alpha178 | Volume and liquidity | CLOSE, VOLUME | DELAY | implemented | Comparable-price implementation. |
| Alpha179 | Volume and liquidity | LOW, VOLUME, VWAP | CORR, MEAN, RANK | implemented | Comparable-price implementation. |
| Alpha180 | Volume and liquidity | CLOSE, HIGH, VOLUME | DELTA, TSRANK | implemented | Comparable-price implementation. |
| Alpha181 | Return reversal or momentum | derived | derived | implemented | Uses benchmark mean-adjusted index terms. |
| Alpha182 | Price action | derived | COUNT | implemented | Uses benchmark open/close direction agreement. |
| Alpha183 | Moving-average trend | CLOSE | MAX, MEAN, MIN, STD, SUMAC | implemented | SUMAC expression follows an oscillator-style interpretation. |
| Alpha184 | Price-volume correlation | CLOSE, OPEN | CORR, DELAY, RANK | implemented | Comparable-price implementation. |
| Alpha185 | Cross-sectional rank | CLOSE, OPEN | RANK | implemented | Comparable-price implementation. |
| Alpha186 | Momentum or reversal | derived | derived | implemented | Comparable-price implementation. |
| Alpha187 | Price action | OPEN | SUM | implemented | Comparable-price implementation. |
| Alpha188 | Price action | HIGH, LOW | SMA | implemented | Comparable-price implementation. |
| Alpha189 | Moving-average trend | CLOSE | MEAN | implemented | Comparable-price implementation. |
| Alpha190 | Return reversal or momentum | derived | derived | implemented | Comparable-price implementation. |
| Alpha191 | Volume and liquidity | CLOSE, HIGH, LOW, VOLUME | CORR, MEAN | implemented | Comparable-price implementation. |

## Excluded Factor

Alpha030 is excluded because it requires external style factor returns such as MKT, SMB, and HML, which are outside the unified data pipeline used in this project.

## Reading The Formulas

The code computes factors on comparable prices for signal generation. Raw prices remain relevant for trading execution, while factor windows are adjusted with price-adjustment factors to reduce distortions from splits and corporate actions.

Most GTJA formulas combine cross-sectional ranking with rolling time-series operators. This means a factor value should be read as a relative signal within the investable universe at a specific signal date, not as an absolute valuation metric.
