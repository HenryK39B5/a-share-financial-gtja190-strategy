from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.factors.gtja_operators import (
    correlation,
    count_true,
    covariance,
    decay_linear,
    delay,
    delta,
    highday,
    lowday,
    regbeta,
    regbeta_xy,
    sma,
    sum_if,
    ts_cumsum,
    ts_max,
    ts_mean,
    ts_min,
    ts_prod,
    ts_rank,
    ts_std,
    ts_sum,
    wma,
    xrank,
)
from research.factors.gtja_price_basis import use_price_columns


FactorFunction = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class FactorSpec:
    factor_id: str
    formula: str
    compute: FactorFunction


def prepare_gtja_daily_inputs(
    daily: pd.DataFrame,
    index_daily: pd.DataFrame | None = None,
    *,
    benchmark_index_id: str = "000300",
    price_columns: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    frame = daily.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    for column in ["open", "high", "low", "close", "volume", "amount"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ["open", "high", "low", "close"]:
        frame[f"raw_{column}"] = frame[column]
    frame["raw_vwap"] = frame["amount"] / frame["volume"].replace(0, pd.NA)
    frame["vwap"] = frame["raw_vwap"]
    if price_columns is not None:
        frame = use_price_columns(frame, price_columns)
    if "return_without_dividend" in frame.columns:
        frame["ret"] = pd.to_numeric(frame["return_without_dividend"], errors="coerce")
    elif "ret" not in frame.columns:
        frame["ret"] = frame.groupby("symbol", sort=False)["close"].pct_change()

    frame["_prev_open"] = delay(frame, "open", 1)
    frame["_prev_high"] = delay(frame, "high", 1)
    frame["_prev_low"] = delay(frame, "low", 1)
    frame["_prev_close"] = delay(frame, "close", 1)
    frame["dtm"] = (
        (frame["open"] > frame["_prev_open"])
        .map({True: 1.0, False: 0.0})
        * pd.concat(
            [frame["high"] - frame["open"], frame["open"] - frame["_prev_open"]],
            axis=1,
        ).max(axis=1)
    )
    frame["dbm"] = (
        (frame["open"] < frame["_prev_open"])
        .map({True: 1.0, False: 0.0})
        * pd.concat(
            [frame["open"] - frame["low"], frame["_prev_open"] - frame["open"]],
            axis=1,
        ).max(axis=1)
    )
    frame["hd"] = frame["high"] - frame["_prev_high"]
    frame["ld"] = frame["_prev_low"] - frame["low"]
    frame["tr"] = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - frame["_prev_close"]).abs(),
            (frame["low"] - frame["_prev_close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame = frame.drop(columns=["_prev_open", "_prev_high", "_prev_low", "_prev_close"])

    if index_daily is not None and not index_daily.empty:
        index_frame = index_daily.copy()
        index_frame["trade_date"] = pd.to_datetime(index_frame["trade_date"], errors="coerce")
        index_frame = index_frame[index_frame["index_id"].astype(str).eq(benchmark_index_id)].copy()
        index_frame = index_frame.rename(
            columns={
                "open": "benchmark_index_open",
                "close": "benchmark_index_close",
            }
        )
        frame = frame.merge(
            index_frame[["trade_date", "benchmark_index_open", "benchmark_index_close"]],
            on="trade_date",
            how="left",
        )
    else:
        frame["benchmark_index_open"] = pd.NA
        frame["benchmark_index_close"] = pd.NA
    return frame.sort_values(["symbol", "trade_date"], ignore_index=True)


def build_smoke_factor_registry() -> dict[str, FactorSpec]:
    return {
        "Alpha001": FactorSpec(
            factor_id="Alpha001",
            formula="(-1 * CORR(RANK(DELTA(LOG(VOLUME),1)), RANK((CLOSE-OPEN)/OPEN), 6))",
            compute=_alpha001,
        ),
        "Alpha002": FactorSpec(
            factor_id="Alpha002",
            formula="(-1 * DELTA(((CLOSE - LOW) - (HIGH - CLOSE)) / (HIGH - LOW), 1))",
            compute=_alpha002,
        ),
        "Alpha014": FactorSpec(
            factor_id="Alpha014",
            formula="CLOSE - DELAY(CLOSE,5)",
            compute=lambda frame: delta(frame, "close", 5),
        ),
        "Alpha020": FactorSpec(
            factor_id="Alpha020",
            formula="(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*100",
            compute=_alpha020,
        ),
        "Alpha031": FactorSpec(
            factor_id="Alpha031",
            formula="(CLOSE-MEAN(CLOSE,12))/MEAN(CLOSE,12)*100",
            compute=_alpha031,
        ),
        "Alpha053": FactorSpec(
            factor_id="Alpha053",
            formula="COUNT(CLOSE>DELAY(CLOSE,1),12)/12*100",
            compute=_alpha053,
        ),
        "Alpha057": FactorSpec(
            factor_id="Alpha057",
            formula="SMA((CLOSE-TSMIN(LOW,9))/(TSMAX(HIGH,9)-TSMIN(LOW,9))*100,3,1)",
            compute=_alpha057,
        ),
        "Alpha063": FactorSpec(
            factor_id="Alpha063",
            formula="SMA(MAX(CLOSE-DELAY(CLOSE,1),0),6,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),6,1)*100",
            compute=_alpha063,
        ),
        "Alpha069": FactorSpec(
            factor_id="Alpha069",
            formula="DTM/DBM ratio over 20 days",
            compute=_alpha069,
        ),
        "Alpha075": FactorSpec(
            factor_id="Alpha075",
            formula="COUNT(CLOSE>OPEN & BENCHMARKINDEXCLOSE<BENCHMARKINDEXOPEN,50)/COUNT(BENCHMARKINDEXCLOSE<BENCHMARKINDEXOPEN,50)",
            compute=_alpha075,
        ),
        "Alpha083": FactorSpec(
            factor_id="Alpha083",
            formula="(-1 * RANK(COVARIANCE(RANK(HIGH), RANK(VOLUME), 5)))",
            compute=_alpha083,
        ),
        "Alpha103": FactorSpec(
            factor_id="Alpha103",
            formula="((20-LOWDAY(LOW,20))/20)*100",
            compute=lambda frame: (20.0 - lowday(frame, "low", 20)) / 20.0 * 100.0,
        ),
        "Alpha132": FactorSpec(
            factor_id="Alpha132",
            formula="MEAN(AMOUNT,20)",
            compute=lambda frame: ts_mean(frame, "amount", 20),
        ),
        "Alpha168": FactorSpec(
            factor_id="Alpha168",
            formula="(-1*VOLUME/MEAN(VOLUME,20))",
            compute=lambda frame: -frame["volume"] / ts_mean(frame, "volume", 20),
        ),
        "Alpha177": FactorSpec(
            factor_id="Alpha177",
            formula="((20-HIGHDAY(HIGH,20))/20)*100",
            compute=lambda frame: (20.0 - highday(frame, "high", 20)) / 20.0 * 100.0,
        ),
    }


def build_research_factor_registry() -> dict[str, FactorSpec]:
    registry = build_smoke_factor_registry()

    def add(number: int, formula: str, compute: FactorFunction) -> None:
        factor_id = f"Alpha{number:03d}"
        registry[factor_id] = FactorSpec(factor_id=factor_id, formula=formula, compute=compute)

    add(3, "SUM(close change against prior high/low, 6)", _alpha003)
    add(4, "GTJA conditional close/volume state over 2/8/20 days", _alpha004)
    add(5, "-TSMAX(CORR(TSRANK(VOLUME,5),TSRANK(HIGH,5),5),3)", _alpha005)
    add(6, "-RANK(SIGN(DELTA(OPEN*0.85+HIGH*0.15,4)))", _alpha006)
    add(7, "(RANK(TSMAX(VWAP-CLOSE,3))+RANK(TSMIN(VWAP-CLOSE,3)))*RANK(DELTA(VOLUME,3))", _alpha007)
    add(8, "RANK(DELTA((HIGH+LOW)/2*0.2+VWAP*0.8,4)*-1)", _alpha008)
    add(9, "SMA(((HIGH+LOW)/2-DELAY((HIGH+LOW)/2,1))*(HIGH-LOW)/VOLUME,7,2)", _alpha009)
    add(10, "RANK(TSMAX((RET<0?STD(RET,20):CLOSE)^2,5))", _alpha010)
    add(11, "SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,6)", _alpha011)
    add(12, "RANK(OPEN-SUM(VWAP,10)/10)*-RANK(ABS(CLOSE-VWAP))", _alpha012)
    add(13, "sqrt(HIGH*LOW)-VWAP", _alpha013)
    add(15, "OPEN/DELAY(CLOSE,1)-1", lambda frame: _safe_div(frame["open"], delay(frame, "close", 1)) - 1.0)
    add(16, "-TSMAX(RANK(CORR(RANK(VOLUME),RANK(VWAP),5)),5)", _alpha016)
    add(17, "RANK(VWAP-MAX(VWAP,15))^DELTA(CLOSE,5)", _alpha017)
    add(18, "CLOSE/DELAY(CLOSE,5)", lambda frame: _safe_div(frame["close"], delay(frame, "close", 5)))
    add(19, "conditional 5-day close return", _alpha019)
    add(21, "REGBETA(MEAN(CLOSE,6),SEQUENCE(6))", _alpha021)
    add(22, "SMA(BIAS6-DELAY(BIAS6,3),12,1)", _alpha022)
    add(23, "upside volatility share, 20 days", _alpha023)
    add(24, "SMA(CLOSE-DELAY(CLOSE,5),5,1)", lambda frame: _sma_series(frame, delta(frame, "close", 5), 5, 1))
    add(25, "GTJA momentum-volume-decay composite", _alpha025)
    add(26, "SUM(CLOSE,7)/7-CLOSE+CORR(VWAP,DELAY(CLOSE,5),230)", _alpha026)
    add(27, "WMA(3-day and 6-day close returns,12)", _alpha027)
    add(28, "KDJ J style oscillator over 9 days", _alpha028)
    add(29, "(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*VOLUME", lambda frame: _safe_div(delta(frame, "close", 6), delay(frame, "close", 6)) * frame["volume"])
    add(32, "-SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3)", _alpha032)
    add(33, "low reversal * long return rank * volume tsrank", _alpha033)
    add(34, "MEAN(CLOSE,12)/CLOSE", lambda frame: _safe_div(ts_mean(frame, "close", 12), frame["close"]))
    add(35, "-MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR(VOLUME,OPEN,17),7)))", _alpha035)
    add(36, "RANK(SUM(CORR(RANK(VOLUME),RANK(VWAP),6),2))", _alpha036)
    add(37, "-RANK(SUM(OPEN,5)*SUM(RET,5)-DELAY(...,10))", _alpha037)
    add(38, "if MEAN(HIGH,20)<HIGH then -DELTA(HIGH,2) else 0", _alpha038)
    add(39, "-(RANK(DECAYLINEAR(DELTA(CLOSE,2),8))-RANK(DECAYLINEAR(CORR(VWAP*0.3+OPEN*0.7,SUM(MEAN(VOLUME,180),37),14),12)))", _alpha039)
    add(40, "up-volume/down-volume ratio, 26 days", _alpha040)
    add(41, "-RANK(MAX(DELTA(VWAP,3),5))", _alpha041)
    add(42, "-RANK(STD(HIGH,10))*CORR(HIGH,VOLUME,10)", _alpha042)
    add(43, "OBV-like signed volume sum, 6 days", _alpha043)
    add(44, "TSRANK(DECAYLINEAR(CORR(LOW,MEAN(VOLUME,10),7),6),4)+TSRANK(DECAYLINEAR(DELTA(VWAP,3),10),15)", _alpha044)
    add(45, "RANK(DELTA(CLOSE*0.6+OPEN*0.4,1))*RANK(CORR(VWAP,MEAN(VOLUME,150),15))", _alpha045)
    add(46, "(MA3+MA6+MA12+MA24)/(4*CLOSE)", _alpha046)
    add(47, "SMA((HHV6-CLOSE)/(HHV6-LLV6)*100,9,1)", _alpha047)
    add(48, "ranked 3-day sign reversal weighted by volume share", _alpha048)
    add(49, "up/down high-low path ratio, 12 days", _alpha049)
    add(50, "path pressure spread, 12 days", _alpha050)
    add(51, "positive high-low path ratio, 12 days", _alpha051)
    add(52, "A/D style pressure ratio, 26 days", _alpha052)
    add(54, "-RANK(STD(ABS(CLOSE-OPEN),10)+(CLOSE-OPEN)+CORR(CLOSE,OPEN,10))", _alpha054)
    add(55, "SUM(Alpha137 raw value,20)", _alpha055)
    add(56, "RANK(OPEN-TSMIN(OPEN,12)) < RANK(RANK(CORR(SUM(MID,19),SUM(MEAN(VOLUME,40),19),13))^5)", _alpha056)
    add(58, "COUNT(CLOSE>DELAY(CLOSE,1),20)/20*100", lambda frame: _count_close_up(frame, 20))
    add(59, "SUM(close change against prior high/low, 20)", _alpha059)
    add(60, "SUM(((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)*VOLUME,20)", _alpha060)
    add(61, "-MAX(RANK(DECAYLINEAR(DELTA(VWAP,1),12)),RANK(DECAYLINEAR(RANK(CORR(LOW,MEAN(VOLUME,80),8)),17)))", _alpha061)
    add(62, "-CORR(HIGH,RANK(VOLUME),5)", _alpha062)
    add(64, "-MAX(RANK(DECAYLINEAR(CORR(RANK(VWAP),RANK(VOLUME),4),4)),RANK(DECAYLINEAR(MAX(CORR(RANK(CLOSE),RANK(MEAN(VOLUME,60)),4),13),14)))", _alpha064)
    add(65, "MEAN(CLOSE,6)/CLOSE", lambda frame: _safe_div(ts_mean(frame, "close", 6), frame["close"]))
    add(66, "(CLOSE-MEAN(CLOSE,6))/MEAN(CLOSE,6)*100", lambda frame: _bias(frame, 6))
    add(67, "RSI24", lambda frame: _rsi(frame, 24))
    add(68, "SMA(((HIGH+LOW)/2-DELAY((HIGH+LOW)/2,1))*(HIGH-LOW)/VOLUME,15,2)", _alpha068)
    add(70, "STD(AMOUNT,6)", lambda frame: ts_std(frame, "amount", 6))
    add(71, "(CLOSE-MEAN(CLOSE,24))/MEAN(CLOSE,24)*100", lambda frame: _bias(frame, 24))
    add(72, "SMA((HHV6-CLOSE)/(HHV6-LLV6)*100,15,1)", lambda frame: _stoch_down(frame, 6, 15, 1))
    add(73, "-(TSRANK(DECAYLINEAR(DECAYLINEAR(CORR(CLOSE,VOLUME,10),16),4),5)-RANK(DECAYLINEAR(CORR(VWAP,MEAN(VOLUME,30),4),3)))", _alpha073)
    add(74, "RANK(CORR(SUM(LOW*0.35+VWAP*0.65,20),SUM(MEAN(VOLUME,40),20),7))+RANK(CORR(RANK(VWAP),RANK(VOLUME),6))", _alpha074)
    add(76, "STD(abs(return)/volume,20)/MEAN(abs(return)/volume,20)", _alpha076)
    add(77, "MIN(RANK(DECAYLINEAR((HIGH+LOW)/2-VWAP,20)),RANK(DECAYLINEAR(CORR((HIGH+LOW)/2,MEAN(VOLUME,40),3),6)))", _alpha077)
    add(78, "CCI-style typical price oscillator, 12 days", _alpha078)
    add(79, "RSI12", lambda frame: _rsi(frame, 12))
    add(80, "(VOLUME-DELAY(VOLUME,5))/DELAY(VOLUME,5)*100", lambda frame: _safe_div(delta(frame, "volume", 5), delay(frame, "volume", 5)) * 100.0)
    add(81, "SMA(VOLUME,21,2)", lambda frame: sma(frame, "volume", 21, 2))
    add(82, "SMA((HHV6-CLOSE)/(HHV6-LLV6)*100,20,1)", lambda frame: _stoch_down(frame, 6, 20, 1))
    add(84, "signed volume sum, 20 days", lambda frame: _signed_volume_sum(frame, 20))
    add(85, "TSRANK(VOLUME/MEAN(VOLUME,20),20)*TSRANK(-DELTA(CLOSE,7),8)", _alpha085)
    add(86, "GTJA 20/10-day close acceleration condition", _alpha086)
    add(87, "-(RANK(DECAYLINEAR(DELTA(VWAP,4),7))+TSRANK(DECAYLINEAR((LOW-VWAP)/(OPEN-(HIGH+LOW)/2),11),7))", _alpha087)
    add(88, "(CLOSE-DELAY(CLOSE,20))/DELAY(CLOSE,20)*100", lambda frame: _safe_div(delta(frame, "close", 20), delay(frame, "close", 20)) * 100.0)
    add(89, "2*(SMA13-SMA27-SMA(SMA13-SMA27,10,2))", _alpha089)
    add(90, "-RANK(CORR(RANK(VWAP),RANK(VOLUME),5))", _alpha090)
    add(91, "-RANK(CLOSE-MAX(CLOSE,5))*RANK(CORR(MEAN(VOLUME,40),LOW,5))", _alpha091)
    add(92, "-MAX(RANK(DECAYLINEAR(DELTA(CLOSE*0.35+VWAP*0.65,2),3)),TSRANK(DECAYLINEAR(ABS(CORR(MEAN(VOLUME,180),CLOSE,13)),5),15))", _alpha092)
    add(93, "SUM(open downside impulse,20)", _alpha093)
    add(94, "signed volume sum, 30 days", lambda frame: _signed_volume_sum(frame, 30))
    add(95, "STD(AMOUNT,20)", lambda frame: ts_std(frame, "amount", 20))
    add(96, "SMA(SMA(KDJ RSV,3,1),3,1)", _alpha096)
    add(97, "STD(VOLUME,10)", lambda frame: ts_std(frame, "volume", 10))
    add(98, "conditional close drawdown or 3-day delta", _alpha098)
    add(99, "-RANK(COVARIANCE(RANK(CLOSE),RANK(VOLUME),5))", _alpha099)
    add(100, "STD(VOLUME,20)", lambda frame: ts_std(frame, "volume", 20))
    add(101, "-(RANK(CORR(CLOSE,SUM(MEAN(VOLUME,30),37),15)) < RANK(CORR(RANK(HIGH*0.1+VWAP*0.9),RANK(VOLUME),11)))", _alpha101)
    add(102, "volume RSI6", _alpha102)
    add(104, "-DELTA(CORR(HIGH,VOLUME,5),5)*RANK(STD(CLOSE,20))", _alpha104)
    add(105, "-CORR(RANK(OPEN),RANK(VOLUME),10)", _alpha105)
    add(106, "CLOSE-DELAY(CLOSE,20)", lambda frame: delta(frame, "close", 20))
    add(107, "-RANK(OPEN-DELAY(HIGH,1))*RANK(OPEN-DELAY(CLOSE,1))*RANK(OPEN-DELAY(LOW,1))", _alpha107)
    add(108, "-RANK(HIGH-MIN(HIGH,2))^RANK(CORR(VWAP,MEAN(VOLUME,120),6))", _alpha108)
    add(109, "SMA(HIGH-LOW,10,2)/SMA(SMA(HIGH-LOW,10,2),10,2)", _alpha109)
    add(110, "SUM(MAX(0,HIGH-DELAY(CLOSE,1)),20)/SUM(MAX(0,DELAY(CLOSE,1)-LOW),20)*100", _alpha110)
    add(111, "SMA(A/D volume pressure,11,2)-SMA(A/D volume pressure,4,2)", _alpha111)
    add(112, "positive/negative close delta spread, 12 days", _alpha112)
    add(113, "-RANK(SUM(DELAY(CLOSE,5),20)/20)*CORR(CLOSE,VOLUME,2)*RANK(CORR(SUM(CLOSE,5),SUM(CLOSE,20),2))", _alpha113)
    add(114, "ranked delayed price range ratio weighted by ranked volume", _alpha114)
    add(115, "RANK(CORR(HIGH*0.9+CLOSE*0.1,MEAN(VOLUME,30),10))^RANK(CORR(TSRANK((HIGH+LOW)/2,4),TSRANK(VOLUME,10),7))", _alpha115)
    add(116, "REGBETA(CLOSE,SEQUENCE(20))", lambda frame: regbeta(frame, "close", 20))
    add(117, "TSRANK(VOLUME,32)*(1-TSRANK(CLOSE+HIGH-LOW,16))*(1-TSRANK(RET,32))", _alpha117)
    add(118, "SUM(HIGH-OPEN,20)/SUM(OPEN-LOW,20)*100", _alpha118)
    add(119, "RANK(DECAYLINEAR(CORR(VWAP,SUM(MEAN(VOLUME,5),26),5),7))-RANK(DECAYLINEAR(TSRANK(MIN(CORR(RANK(OPEN),RANK(MEAN(VOLUME,15)),21),9),7),8))", _alpha119)
    add(120, "RANK(VWAP-CLOSE)/RANK(VWAP+CLOSE)", _alpha120)
    add(121, "-RANK(VWAP-MIN(VWAP,12))^TSRANK(CORR(TSRANK(VWAP,20),TSRANK(MEAN(VOLUME,60),2),18),3)", _alpha121)
    add(122, "triple-SMA log-close momentum", _alpha122)
    add(123, "-(RANK(CORR(SUM((HIGH+LOW)/2,20),SUM(MEAN(VOLUME,60),20),9)) < RANK(CORR(LOW,VOLUME,6)))", _alpha123)
    add(124, "(CLOSE-VWAP)/DECAYLINEAR(RANK(TSMAX(CLOSE,30)),2)", _alpha124)
    add(125, "RANK(DECAYLINEAR(CORR(VWAP,MEAN(VOLUME,80),17),20))/RANK(DECAYLINEAR(DELTA(CLOSE*0.5+VWAP*0.5,3),16))", _alpha125)
    add(126, "(CLOSE+HIGH+LOW)/3", lambda frame: (frame["close"] + frame["high"] + frame["low"]) / 3.0)
    add(127, "sqrt(MEAN((100*(CLOSE-MAX(CLOSE,12))/(MAX(CLOSE,12)^2)),12))", _alpha127)
    add(128, "money-flow RSI over typical price, 14 days", _alpha128)
    add(129, "SUM(negative close deltas,12)", _alpha129)
    add(130, "RANK(DECAYLINEAR(CORR((HIGH+LOW)/2,MEAN(VOLUME,40),9),10))/RANK(DECAYLINEAR(CORR(RANK(VWAP),RANK(VOLUME),7),3))", _alpha130)
    add(131, "RANK(DELTA(VWAP,1))^TSRANK(CORR(CLOSE,MEAN(VOLUME,50),18),18)", _alpha131)
    add(132, "MEAN(AMOUNT,20)", lambda frame: ts_mean(frame, "amount", 20))
    add(133, "HIGHDAY20 minus LOWDAY20 oscillator", _alpha133)
    add(134, "(CLOSE-DELAY(CLOSE,12))/DELAY(CLOSE,12)*VOLUME", lambda frame: _safe_div(delta(frame, "close", 12), delay(frame, "close", 12)) * frame["volume"])
    add(135, "SMA(DELAY(CLOSE/DELAY(CLOSE,20),1),20,1)", _alpha135)
    add(136, "-RANK(DELTA(RET,3))*CORR(OPEN,VOLUME,10)", _alpha136)
    add(137, "GTJA price swing ratio raw value", _alpha137)
    add(138, "-(RANK(DECAYLINEAR(DELTA(LOW*0.7+VWAP*0.3,3),20))-TSRANK(DECAYLINEAR(TSRANK(CORR(TSRANK(LOW,8),TSRANK(MEAN(VOLUME,60),17),5),19),16),7))", _alpha138)
    add(139, "-CORR(OPEN,VOLUME,10)", lambda frame: -correlation(frame, "open", "volume", 10))
    add(140, "MIN(RANK(DECAYLINEAR(rank spread,8)),TSRANK(DECAYLINEAR(CORR(TSRANK(CLOSE,8),TSRANK(MEAN(VOLUME,60),20),8),7),3))", _alpha140)
    add(141, "-RANK(CORR(RANK(HIGH),RANK(MEAN(VOLUME,15)),9))", _alpha141)
    add(142, "-RANK(TSRANK(CLOSE,10))*RANK(DELTA(DELTA(CLOSE,1),1))*RANK(TSRANK(VOLUME/MEAN(VOLUME,20),5))", _alpha142)
    add(143, "recursive SELF compounded on positive close-return days", _alpha143)
    add(144, "SUMIF(abs(close return)/amount, close down, 20)/COUNT(close down,20)", _alpha144)
    add(145, "(MEAN(VOLUME,9)-MEAN(VOLUME,26))/MEAN(VOLUME,12)*100", _alpha145)
    add(146, "normalized residual return covariance ratio", _alpha146)
    add(147, "REGBETA(MEAN(CLOSE,12),SEQUENCE(12))", _alpha147)
    add(148, "-(RANK(CORR(OPEN,SUM(MEAN(VOLUME,60),9),6)) < RANK(OPEN-TSMIN(OPEN,14)))", _alpha148)
    add(149, "REGBETA(stock return, benchmark return, 252) on benchmark down days", _alpha149)
    add(150, "(CLOSE+HIGH+LOW)/3*VOLUME", lambda frame: ((frame["close"] + frame["high"] + frame["low"]) / 3.0) * frame["volume"])
    add(151, "SMA(CLOSE-DELAY(CLOSE,20),20,1)", lambda frame: _sma_series(frame, delta(frame, "close", 20), 20, 1))
    add(152, "SMA(MEAN(DELAY(SMA(DELAY(CLOSE/DELAY(CLOSE,9),1),9,1),1),12)-MEAN(...,26),9,1)", _alpha152)
    add(153, "(MA3+MA6+MA12+MA24)/4", _alpha153)
    add(154, "VWAP-MIN(VWAP,16) < CORR(VWAP,MEAN(VOLUME,180),18)", _alpha154)
    add(155, "SMA(VOLUME,13,2)-SMA(VOLUME,27,2)-SMA(diff,10,2)", _alpha155)
    add(156, "-MAX(RANK(DECAYLINEAR(DELTA(VWAP,5),3)),RANK(DECAYLINEAR(-DELTA(OPEN*0.15+LOW*0.85,2)/(OPEN*0.15+LOW*0.85),3)))", _alpha156)
    add(157, "MIN(PROD(RANK(RANK(LOG(SUM(TSMIN(...),1)))),1),5)+TSRANK(DELAY(-RET,6),5)", _alpha157)
    add(158, "((HIGH-SMA(CLOSE,15,2))-(LOW-SMA(CLOSE,15,2)))/CLOSE", _alpha158)
    add(159, "multi-window close location value over 6/12/24 days", _alpha159)
    add(160, "SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)", _alpha160)
    add(161, "MEAN(TR,12)", lambda frame: ts_mean(frame, "tr", 12))
    add(162, "stochastic RSI12", _alpha162)
    add(163, "RANK(-RET*MEAN(VOLUME,20)*VWAP*(HIGH-CLOSE))", _alpha163)
    add(164, "SMA(((close-up inverse impulse)-rolling min)/(HIGH-LOW)*100,13,2)", _alpha164)
    add(165, "(MAX(SUMAC(CLOSE-MEAN(CLOSE,48)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,48))))/STD(CLOSE,48)", _alpha165)
    add(166, "GTJA return skewness-like statistic, 20 days", _alpha166)
    add(167, "SUM(MAX(CLOSE-DELAY(CLOSE,1),0),12)", _alpha167)
    add(169, "SMA(MA delayed close delta signal spread,10,1)", _alpha169)
    add(170, "ranked reciprocal close-volume-high composite minus rank VWAP delta", _alpha170)
    add(171, "-((LOW-CLOSE)*OPEN^5)/((CLOSE-HIGH)*CLOSE^5)", _alpha171)
    add(172, "ADX-style directional movement, 14/6 days", _alpha172)
    add(173, "3*SMA(CLOSE,13,2)-2*SMA(SMA(CLOSE,13,2),13,2)+triple log SMA", _alpha173)
    add(174, "SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)", _alpha174)
    add(175, "MEAN(TR,6)", lambda frame: ts_mean(frame, "tr", 6))
    add(176, "CORR(RANK((CLOSE-LLV12)/(HHV12-LLV12)),RANK(VOLUME),6)", _alpha176)
    add(178, "(CLOSE-DELAY(CLOSE,1))/DELAY(CLOSE,1)*VOLUME", lambda frame: _safe_div(delta(frame, "close", 1), delay(frame, "close", 1)) * frame["volume"])
    add(179, "RANK(CORR(VWAP,VOLUME,4))*RANK(CORR(RANK(LOW),RANK(MEAN(VOLUME,50)),12))", _alpha179)
    add(180, "conditional high-volume close delta tsrank signal", _alpha180)
    add(181, "benchmark-adjusted return moment ratio, 20 days", _alpha181)
    add(182, "index/stock same intraday direction count, 20 days", _alpha182)
    add(183, "(MAX(SUMAC(CLOSE-MEAN(CLOSE,24)))-MIN(SUMAC(CLOSE-MEAN(CLOSE,24))))/STD(CLOSE,24)", _alpha183)
    add(184, "RANK(CORR(DELAY(OPEN-CLOSE,1),CLOSE,200))+RANK(OPEN-CLOSE)", _alpha184)
    add(185, "RANK(-(1-OPEN/CLOSE)^2)", _alpha185)
    add(186, "ADXR-style average of ADX and delayed ADX", _alpha186)
    add(187, "SUM(open upside impulse,20)", _alpha187)
    add(188, "(HIGH-LOW-SMA(HIGH-LOW,11,2))/SMA(HIGH-LOW,11,2)*100", _alpha188)
    add(189, "MEAN(ABS(CLOSE-MEAN(CLOSE,6)),6)", _alpha189)
    add(190, "log ratio of upside/downside return deviations around 20-day geometric return", _alpha190)
    add(191, "CORR(MEAN(VOLUME,20),LOW,5)+(HIGH+LOW)/2-CLOSE", _alpha191)
    return dict(sorted(registry.items()))


def build_gtja190_candidate_registry() -> dict[str, FactorSpec]:
    """Return the current GTJA190 candidate registry, excluding Alpha030.

    The candidate registry is allowed to contain reviewed-but-deferred factor
    specs so coverage can be audited against the full target set. Production
    computation should use the review-gated registry in gtja_registry.py.
    """

    registry = build_research_factor_registry()
    for number in range(1, 192):
        factor_id = f"Alpha{number:03d}"
        if factor_id == "Alpha030" or factor_id in registry:
            continue
        registry[factor_id] = FactorSpec(
            factor_id=factor_id,
            formula="reviewed formula pending implementation",
            compute=_not_implemented_factor(factor_id),
        )
    return dict(sorted(registry.items()))


def compute_factors_long(
    frame: pd.DataFrame,
    *,
    registry: Mapping[str, FactorSpec],
    formula_version: str,
    source_dataset_id: str,
) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    base = frame[["trade_date", "symbol"]].copy()
    for factor_id, spec in registry.items():
        values = spec.compute(frame)
        part = base.copy()
        part["factor_id"] = factor_id
        part["factor_value"] = pd.to_numeric(values, errors="coerce")
        part["formula_version"] = formula_version
        part["source_dataset_id"] = source_dataset_id
        outputs.append(part)
    if not outputs:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "symbol",
                "factor_id",
                "factor_value",
                "formula_version",
                "source_dataset_id",
            ]
        )
    result = pd.concat(outputs, ignore_index=True)
    return result[
        ["trade_date", "symbol", "factor_id", "factor_value", "formula_version", "source_dataset_id"]
    ].sort_values(["factor_id", "trade_date", "symbol"], ignore_index=True)


def _not_implemented_factor(factor_id: str) -> FactorFunction:
    def compute(_frame: pd.DataFrame) -> pd.Series:
        raise NotImplementedError(f"{factor_id} is reviewed but not implemented yet")

    return compute


def _alpha002(frame: pd.DataFrame) -> pd.Series:
    intraday_position = ((frame["close"] - frame["low"]) - (frame["high"] - frame["close"])) / (
        frame["high"] - frame["low"]
    ).replace(0, pd.NA)
    temp = frame.copy()
    temp["_alpha002_base"] = intraday_position
    return -delta(temp, "_alpha002_base", 1)


def _alpha020(frame: pd.DataFrame) -> pd.Series:
    delayed = delay(frame, "close", 6)
    return (frame["close"] - delayed) / delayed.replace(0, pd.NA) * 100.0


def _alpha001(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    temp["_log_volume"] = np.log(temp["volume"].clip(lower=1))
    temp["_log_volume_delta"] = delta(temp, "_log_volume", 1)
    temp["_price_spread"] = (frame["close"] - frame["open"]) / frame["open"].replace(0, pd.NA)
    temp["_rank_log_volume_delta"] = xrank(temp, "_log_volume_delta")
    temp["_rank_price_spread"] = xrank(temp, "_price_spread")
    return -correlation(temp, "_rank_log_volume_delta", "_rank_price_spread", 6)


def _alpha031(frame: pd.DataFrame) -> pd.Series:
    mean_close = ts_mean(frame, "close", 12)
    return (frame["close"] - mean_close) / mean_close.replace(0, pd.NA) * 100.0


def _alpha053(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    temp["_close_up"] = frame["close"] > delay(frame, "close", 1)
    return count_true(temp, "_close_up", 12) / 12.0 * 100.0


def _alpha057(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    low_min = frame.groupby("symbol", sort=False)["low"].transform(
        lambda values: values.rolling(9, min_periods=9).min()
    )
    high_max = frame.groupby("symbol", sort=False)["high"].transform(
        lambda values: values.rolling(9, min_periods=9).max()
    )
    temp["_alpha057_base"] = (frame["close"] - low_min) / (high_max - low_min).replace(0, pd.NA) * 100.0
    return sma(temp, "_alpha057_base", 3, 1)


def _alpha063(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    close_delta = frame["close"] - delay(frame, "close", 1)
    temp["_gain"] = close_delta.where(close_delta > 0, 0.0)
    temp["_abs_delta"] = close_delta.abs()
    denominator = sma(temp, "_abs_delta", 6, 1)
    return sma(temp, "_gain", 6, 1) / denominator.replace(0, pd.NA) * 100.0


def _alpha069(frame: pd.DataFrame) -> pd.Series:
    sum_dtm = ts_sum(frame, "dtm", 20)
    sum_dbm = ts_sum(frame, "dbm", 20)
    spread = sum_dtm - sum_dbm
    return spread.where(
        sum_dtm <= sum_dbm,
        spread / sum_dtm.replace(0, pd.NA),
    ).where(
        sum_dtm != sum_dbm,
        0.0,
    ).where(
        sum_dtm >= sum_dbm,
        spread / sum_dbm.replace(0, pd.NA),
    )


def _alpha075(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    temp["_alpha075_num"] = (frame["close"] > frame["open"]) & (
        frame["benchmark_index_close"] < frame["benchmark_index_open"]
    )
    temp["_alpha075_den"] = frame["benchmark_index_close"] < frame["benchmark_index_open"]
    denominator = count_true(temp, "_alpha075_den", 50)
    return count_true(temp, "_alpha075_num", 50) / denominator.replace(0, pd.NA)


def _alpha083(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    temp["_rank_high"] = xrank(temp, "high")
    temp["_rank_volume"] = xrank(temp, "volume")
    temp["_cov"] = covariance(temp, "_rank_high", "_rank_volume", 5)
    return -xrank(temp, "_cov")


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)


def _one_col(frame: pd.DataFrame, column: str, values: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "symbol": frame["symbol"],
            column: pd.to_numeric(values, errors="coerce"),
        },
        index=frame.index,
    )


def _two_cols(
    frame: pd.DataFrame,
    left_name: str,
    left: pd.Series,
    right_name: str,
    right: pd.Series,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "symbol": frame["symbol"],
            left_name: pd.to_numeric(left, errors="coerce"),
            right_name: pd.to_numeric(right, errors="coerce"),
        },
        index=frame.index,
    )


def _ts_sum_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_sum(temp, "_value", window)


def _ts_mean_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_mean(temp, "_value", window)


def _ts_std_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_std(temp, "_value", window)


def _ts_min_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_min(temp, "_value", window)


def _ts_max_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_max(temp, "_value", window)


def _ts_rank_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_rank(temp, "_value", window)


def _rank_series(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return xrank(temp, "_value")


def _delay_series(frame: pd.DataFrame, values: pd.Series, periods: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return delay(temp, "_value", periods)


def _delta_series(frame: pd.DataFrame, values: pd.Series, periods: int) -> pd.Series:
    return values - _delay_series(frame, values, periods)


def _sma_series(frame: pd.DataFrame, values: pd.Series, window: int, weight: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return sma(temp, "_value", window, weight)


def _wma_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return wma(temp, "_value", window)


def _decay_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return decay_linear(temp, "_value", window)


def _corr_series(
    frame: pd.DataFrame,
    left: pd.Series,
    right: pd.Series,
    window: int,
) -> pd.Series:
    temp = _two_cols(frame, "_left", left, "_right", right)
    return correlation(temp, "_left", "_right", window)


def _cov_series(
    frame: pd.DataFrame,
    left: pd.Series,
    right: pd.Series,
    window: int,
) -> pd.Series:
    temp = _two_cols(frame, "_left", left, "_right", right)
    return covariance(temp, "_left", "_right", window)


def _regbeta_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return regbeta(temp, "_value", window)


def _regbeta_xy_series(frame: pd.DataFrame, y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    temp = _two_cols(frame, "_y", y, "_x", x)
    return regbeta_xy(temp, "_y", "_x", window)


def _filtered_regbeta_xy_series(
    frame: pd.DataFrame,
    y: pd.Series,
    x: pd.Series,
    condition: pd.Series,
    window: int,
) -> pd.Series:
    temp = pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "symbol": frame["symbol"],
            "_y": pd.to_numeric(y, errors="coerce"),
            "_x": pd.to_numeric(x, errors="coerce"),
            "_condition": condition.fillna(False),
        },
        index=frame.index,
    ).sort_values(["symbol", "trade_date"], kind="mergesort")
    output = pd.Series(index=temp.index, dtype="float64")
    for _, group in temp.groupby("symbol", sort=False):
        y_values = group["_y"].to_numpy(dtype="float64")
        x_values = group["_x"].to_numpy(dtype="float64")
        cond_values = group["_condition"].to_numpy(dtype=bool)
        slopes: list[float] = []
        for end in range(len(group)):
            start = max(0, end - window + 1)
            mask = cond_values[start : end + 1]
            window_y = y_values[start : end + 1][mask]
            window_x = x_values[start : end + 1][mask]
            valid = np.isfinite(window_y) & np.isfinite(window_x)
            window_y = window_y[valid]
            window_x = window_x[valid]
            if len(window_y) < 2:
                slopes.append(np.nan)
                continue
            x_mean = window_x.mean()
            denominator = float(((window_x - x_mean) ** 2).sum())
            if denominator == 0.0:
                slopes.append(np.nan)
                continue
            y_mean = window_y.mean()
            slopes.append(float(((window_x - x_mean) * (window_y - y_mean)).sum() / denominator))
        output.loc[group.index] = slopes
    return output.reindex(frame.index)


def _ts_prod_series(frame: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_prod(temp, "_value", window)


def _ts_cumsum_series(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    return ts_cumsum(temp, "_value")


def _sum_if_series(frame: pd.DataFrame, values: pd.Series, condition: pd.Series, window: int) -> pd.Series:
    temp = _one_col(frame, "_value", values)
    temp["_condition"] = condition.fillna(False)
    return sum_if(temp, "_value", "_condition", window)


def _count_true_series(frame: pd.DataFrame, condition: pd.Series, window: int) -> pd.Series:
    temp = pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "symbol": frame["symbol"],
            "_condition": condition.fillna(False),
        },
        index=frame.index,
    )
    return count_true(temp, "_condition", window)


def _series_min(left: pd.Series, right: pd.Series) -> pd.Series:
    return pd.concat([left, right], axis=1).min(axis=1)


def _series_max(left: pd.Series, right: pd.Series) -> pd.Series:
    return pd.concat([left, right], axis=1).max(axis=1)


def _bias(frame: pd.DataFrame, window: int) -> pd.Series:
    mean_close = ts_mean(frame, "close", window)
    return _safe_div(frame["close"] - mean_close, mean_close) * 100.0


def _rsi(frame: pd.DataFrame, window: int) -> pd.Series:
    close_delta = frame["close"] - delay(frame, "close", 1)
    gain = close_delta.where(close_delta > 0, 0.0)
    return _safe_div(_sma_series(frame, gain, window, 1), _sma_series(frame, close_delta.abs(), window, 1)) * 100.0


def _count_close_up(frame: pd.DataFrame, window: int) -> pd.Series:
    temp = frame.copy()
    temp["_close_up"] = frame["close"] > delay(frame, "close", 1)
    return count_true(temp, "_close_up", window) / float(window) * 100.0


def _stoch_rsv(frame: pd.DataFrame, window: int) -> pd.Series:
    low_min = ts_min(frame, "low", window)
    high_max = ts_max(frame, "high", window)
    return _safe_div(frame["close"] - low_min, high_max - low_min) * 100.0


def _stoch_down(frame: pd.DataFrame, price_window: int, sma_window: int, weight: int) -> pd.Series:
    high_max = ts_max(frame, "high", price_window)
    low_min = ts_min(frame, "low", price_window)
    base = _safe_div(high_max - frame["close"], high_max - low_min) * 100.0
    return _sma_series(frame, base, sma_window, weight)


def _signed_volume_sum(frame: pd.DataFrame, window: int) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    signed_volume = pd.Series(0.0, index=frame.index)
    signed_volume = signed_volume.where(
        frame["close"].eq(previous_close),
        frame["volume"].where(frame["close"].gt(previous_close), -frame["volume"]),
    )
    return _ts_sum_series(frame, signed_volume, window)


def _alpha137_base(frame: pd.DataFrame) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    previous_open = delay(frame, "open", 1)
    previous_low = delay(frame, "low", 1)
    high_close = (frame["high"] - previous_close).abs()
    low_close = (frame["low"] - previous_close).abs()
    high_low_delay = (frame["high"] - previous_low).abs()
    previous_oc = (previous_close - previous_open).abs()
    denominator = pd.Series(np.nan, index=frame.index, dtype="float64")
    condition_high = (high_close > low_close) & (high_close > high_low_delay)
    condition_low = (low_close > high_low_delay) & (low_close > high_close)
    denominator = denominator.where(~condition_high, high_close + low_close / 2.0 + previous_oc / 4.0)
    denominator = denominator.where(~condition_low, low_close + high_close / 2.0 + previous_oc / 4.0)
    denominator = denominator.fillna(high_low_delay + previous_oc / 4.0)
    numerator = frame["close"] - previous_close + (frame["close"] - frame["open"]) / 2.0 + previous_close - previous_open
    scale = _series_max(high_close, low_close)
    return 16.0 * _safe_div(numerator, denominator) * scale


def _close_path_change(frame: pd.DataFrame, window: int) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    up_value = frame["close"] - pd.concat([frame["low"], previous_close], axis=1).min(axis=1)
    down_value = frame["close"] - pd.concat([frame["high"], previous_close], axis=1).max(axis=1)
    value = pd.Series(0.0, index=frame.index)
    value = value.where(frame["close"].eq(previous_close), up_value.where(frame["close"].gt(previous_close), down_value))
    return _ts_sum_series(frame, value, window)


def _money_flow(frame: pd.DataFrame, window: int) -> pd.Series:
    numerator = ((frame["close"] - frame["low"]) - (frame["high"] - frame["close"])) * frame["volume"]
    denominator = (frame["high"] - frame["low"]).replace(0, pd.NA)
    return _ts_sum_series(frame, numerator / denominator, window)


def _path_distance(frame: pd.DataFrame) -> pd.Series:
    return pd.concat(
        [
            (frame["high"] - delay(frame, "high", 1)).abs(),
            (frame["low"] - delay(frame, "low", 1)).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _positive_dm(frame: pd.DataFrame, window: int) -> pd.Series:
    condition = (frame["high"] + frame["low"]) <= (delay(frame, "high", 1) + delay(frame, "low", 1))
    return _ts_sum_series(frame, _path_distance(frame).where(~condition, 0.0), window)


def _negative_dm(frame: pd.DataFrame, window: int) -> pd.Series:
    condition = (frame["high"] + frame["low"]) >= (delay(frame, "high", 1) + delay(frame, "low", 1))
    return _ts_sum_series(frame, _path_distance(frame).where(~condition, 0.0), window)


def _alpha003(frame: pd.DataFrame) -> pd.Series:
    return _close_path_change(frame, 6)


def _alpha004(frame: pd.DataFrame) -> pd.Series:
    mean8 = ts_mean(frame, "close", 8)
    mean2 = ts_mean(frame, "close", 2)
    std8 = ts_std(frame, "close", 8)
    volume_ratio = _safe_div(frame["volume"], ts_mean(frame, "volume", 20))
    return pd.Series(
        np.select(
            [mean8 + std8 < mean2, mean2 < mean8 - std8, volume_ratio >= 1.0],
            [-1.0, 1.0, 1.0],
            default=-1.0,
        ),
        index=frame.index,
    )


def _alpha005(frame: pd.DataFrame) -> pd.Series:
    volume_rank = _ts_rank_series(frame, frame["volume"], 5)
    high_rank = _ts_rank_series(frame, frame["high"], 5)
    corr = _corr_series(frame, volume_rank, high_rank, 5)
    return -_ts_max_series(frame, corr, 3)


def _alpha006(frame: pd.DataFrame) -> pd.Series:
    value = frame["open"] * 0.85 + frame["high"] * 0.15
    return -_rank_series(frame, np.sign(_delta_series(frame, value, 4)))


def _alpha007(frame: pd.DataFrame) -> pd.Series:
    spread = frame["vwap"] - frame["close"]
    return (_rank_series(frame, _ts_max_series(frame, spread, 3)) + _rank_series(frame, _ts_min_series(frame, spread, 3))) * _rank_series(frame, delta(frame, "volume", 3))


def _alpha008(frame: pd.DataFrame) -> pd.Series:
    value = ((frame["high"] + frame["low"]) / 2.0) * 0.2 + frame["vwap"] * 0.8
    return _rank_series(frame, -_delta_series(frame, value, 4))


def _alpha009(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    base = (midpoint - _delay_series(frame, midpoint, 1)) * (frame["high"] - frame["low"]) / frame["volume"].replace(0, pd.NA)
    return _sma_series(frame, base, 7, 2)


def _alpha010(frame: pd.DataFrame) -> pd.Series:
    value = ts_std(frame, "ret", 20).where(frame["ret"] < 0, frame["close"]) ** 2
    return _rank_series(frame, _ts_max_series(frame, value, 5))


def _alpha011(frame: pd.DataFrame) -> pd.Series:
    return _money_flow(frame, 6)


def _alpha012(frame: pd.DataFrame) -> pd.Series:
    return _rank_series(frame, frame["open"] - ts_mean(frame, "vwap", 10)) * -_rank_series(
        frame,
        (frame["close"] - frame["vwap"]).abs(),
    )


def _alpha013(frame: pd.DataFrame) -> pd.Series:
    return np.sqrt((frame["high"] * frame["low"]).clip(lower=0)) - frame["vwap"]


def _alpha016(frame: pd.DataFrame) -> pd.Series:
    corr = _corr_series(frame, _rank_series(frame, frame["volume"]), _rank_series(frame, frame["vwap"]), 5)
    return -_ts_max_series(frame, _rank_series(frame, corr), 5)


def _alpha017(frame: pd.DataFrame) -> pd.Series:
    base = _rank_series(frame, frame["vwap"] - ts_max(frame, "vwap", 15))
    exponent = delta(frame, "close", 5)
    return base.clip(lower=1e-12) ** exponent


def _alpha019(frame: pd.DataFrame) -> pd.Series:
    delayed = delay(frame, "close", 5)
    change = frame["close"] - delayed
    return pd.Series(
        np.select(
            [frame["close"] < delayed, frame["close"] == delayed],
            [_safe_div(change, delayed), 0.0],
            default=np.nan,
        ),
        index=frame.index,
    ).fillna(_safe_div(change, frame["close"]))


def _alpha021(frame: pd.DataFrame) -> pd.Series:
    return _regbeta_series(frame, ts_mean(frame, "close", 6), 6)


def _alpha022(frame: pd.DataFrame) -> pd.Series:
    bias6 = _safe_div(frame["close"] - ts_mean(frame, "close", 6), ts_mean(frame, "close", 6))
    return _sma_series(frame, bias6 - _delay_series(frame, bias6, 3), 12, 1)


def _alpha023(frame: pd.DataFrame) -> pd.Series:
    volatility = ts_std(frame, "close", 20)
    up_vol = volatility.where(frame["close"] > delay(frame, "close", 1), 0.0)
    down_vol = volatility.where(frame["close"] <= delay(frame, "close", 1), 0.0)
    up_sma = _sma_series(frame, up_vol, 20, 1)
    down_sma = _sma_series(frame, down_vol, 20, 1)
    return _safe_div(up_sma, up_sma + down_sma) * 100.0


def _alpha025(frame: pd.DataFrame) -> pd.Series:
    volume_ratio = _safe_div(frame["volume"], ts_mean(frame, "volume", 20))
    left = delta(frame, "close", 7) * (1.0 - _rank_series(frame, _decay_series(frame, volume_ratio, 9)))
    return -_rank_series(frame, left) * (1.0 + _rank_series(frame, ts_sum(frame, "ret", 250)))


def _alpha026(frame: pd.DataFrame) -> pd.Series:
    return ts_mean(frame, "close", 7) - frame["close"] + _corr_series(
        frame,
        frame["vwap"],
        delay(frame, "close", 5),
        230,
    )


def _alpha027(frame: pd.DataFrame) -> pd.Series:
    ret3 = _safe_div(delta(frame, "close", 3), delay(frame, "close", 3)) * 100.0
    ret6 = _safe_div(delta(frame, "close", 6), delay(frame, "close", 6)) * 100.0
    return _wma_series(frame, ret3 + ret6, 12)


def _alpha028(frame: pd.DataFrame) -> pd.Series:
    rsv = _stoch_rsv(frame, 9)
    k = _sma_series(frame, rsv, 3, 1)
    d = _sma_series(frame, k, 3, 1)
    return 3.0 * k - 2.0 * d


def _alpha032(frame: pd.DataFrame) -> pd.Series:
    corr = _corr_series(frame, _rank_series(frame, frame["high"]), _rank_series(frame, frame["volume"]), 3)
    return -_ts_sum_series(frame, _rank_series(frame, corr), 3)


def _alpha033(frame: pd.DataFrame) -> pd.Series:
    low_min = ts_min(frame, "low", 5)
    delayed_low_min = delay(_one_col(frame, "value", low_min), "value", 5)
    ret_rank = _rank_series(frame, _safe_div(ts_sum(frame, "ret", 240) - ts_sum(frame, "ret", 20), pd.Series(220.0, index=frame.index)))
    return ((-low_min + delayed_low_min) * ret_rank) * ts_rank(frame, "volume", 5)


def _alpha035(frame: pd.DataFrame) -> pd.Series:
    open_decay_rank = _rank_series(frame, _decay_series(frame, delta(frame, "open", 1), 15))
    corr_decay_rank = _rank_series(
        frame,
        _decay_series(frame, correlation(frame, "volume", "open", 17), 7),
    )
    return -_series_min(open_decay_rank, corr_decay_rank)


def _alpha036(frame: pd.DataFrame) -> pd.Series:
    corr = _corr_series(frame, _rank_series(frame, frame["volume"]), _rank_series(frame, frame["vwap"]), 6)
    return _rank_series(frame, _ts_sum_series(frame, corr, 2))


def _alpha037(frame: pd.DataFrame) -> pd.Series:
    product = ts_sum(frame, "open", 5) * ts_sum(frame, "ret", 5)
    return -_rank_series(frame, product - _delay_series(frame, product, 10))


def _alpha038(frame: pd.DataFrame) -> pd.Series:
    return (-delta(frame, "high", 2)).where(ts_mean(frame, "high", 20) < frame["high"], 0.0)


def _alpha039(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _decay_series(frame, delta(frame, "close", 2), 8))
    price_mix = frame["vwap"] * 0.3 + frame["open"] * 0.7
    right = _rank_series(frame, _decay_series(frame, _corr_series(frame, price_mix, _ts_sum_series(frame, ts_mean(frame, "volume", 180), 37), 14), 12))
    return -(left - right)


def _alpha040(frame: pd.DataFrame) -> pd.Series:
    close_delta = frame["close"] - delay(frame, "close", 1)
    up_volume = frame["volume"].where(close_delta > 0, 0.0)
    down_volume = frame["volume"].where(close_delta <= 0, 0.0)
    return _safe_div(_ts_sum_series(frame, up_volume, 26), _ts_sum_series(frame, down_volume, 26)) * 100.0


def _alpha041(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(frame, _ts_max_series(frame, delta(frame, "vwap", 3), 5))


def _alpha042(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(frame, ts_std(frame, "high", 10)) * correlation(frame, "high", "volume", 10)


def _alpha043(frame: pd.DataFrame) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    signed_volume = pd.Series(0.0, index=frame.index)
    signed_volume = signed_volume.where(frame["close"].eq(previous_close), frame["volume"].where(frame["close"].gt(previous_close), -frame["volume"]))
    return _ts_sum_series(frame, signed_volume, 6)


def _alpha044(frame: pd.DataFrame) -> pd.Series:
    left = _ts_rank_series(
        frame,
        _decay_series(frame, _corr_series(frame, frame["low"], ts_mean(frame, "volume", 10), 7), 6),
        4,
    )
    right = _ts_rank_series(frame, _decay_series(frame, delta(frame, "vwap", 3), 10), 15)
    return left + right


def _alpha045(frame: pd.DataFrame) -> pd.Series:
    price_mix = frame["close"] * 0.6 + frame["open"] * 0.4
    return _rank_series(frame, _delta_series(frame, price_mix, 1)) * _rank_series(
        frame,
        _corr_series(frame, frame["vwap"], ts_mean(frame, "volume", 150), 15),
    )


def _alpha046(frame: pd.DataFrame) -> pd.Series:
    return (ts_mean(frame, "close", 3) + ts_mean(frame, "close", 6) + ts_mean(frame, "close", 12) + ts_mean(frame, "close", 24)) / (4.0 * frame["close"])


def _alpha047(frame: pd.DataFrame) -> pd.Series:
    return _stoch_down(frame, 6, 9, 1)


def _alpha048(frame: pd.DataFrame) -> pd.Series:
    signs = np.sign(frame["close"] - delay(frame, "close", 1)) + np.sign(delay(frame, "close", 1) - delay(frame, "close", 2)) + np.sign(delay(frame, "close", 2) - delay(frame, "close", 3))
    return -_rank_series(frame, signs) * _safe_div(ts_sum(frame, "volume", 5), ts_sum(frame, "volume", 20))


def _alpha049(frame: pd.DataFrame) -> pd.Series:
    positive = _positive_dm(frame, 12)
    negative = _negative_dm(frame, 12)
    return _safe_div(positive, positive + negative)


def _alpha050(frame: pd.DataFrame) -> pd.Series:
    positive = _positive_dm(frame, 12)
    negative = _negative_dm(frame, 12)
    return _safe_div(negative, positive + negative) - _safe_div(positive, positive + negative)


def _alpha051(frame: pd.DataFrame) -> pd.Series:
    positive = _positive_dm(frame, 12)
    negative = _negative_dm(frame, 12)
    return _safe_div(positive, positive + negative)


def _alpha052(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    delayed_typical = _delay_series(frame, typical, 1)
    up = (frame["high"] - delayed_typical).clip(lower=0)
    down = (delayed_typical - frame["low"]).clip(lower=0)
    return _safe_div(_ts_sum_series(frame, up, 26), _ts_sum_series(frame, down, 26)) * 100.0


def _alpha054(frame: pd.DataFrame) -> pd.Series:
    value = _ts_std_series(frame, (frame["close"] - frame["open"]).abs(), 10)
    value = value + (frame["close"] - frame["open"]) + correlation(frame, "close", "open", 10)
    return -_rank_series(frame, value)


def _alpha055(frame: pd.DataFrame) -> pd.Series:
    return _ts_sum_series(frame, _alpha137_base(frame), 20)


def _alpha056(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    left = _rank_series(frame, frame["open"] - ts_min(frame, "open", 12))
    corr = _corr_series(frame, _ts_sum_series(frame, midpoint, 19), _ts_sum_series(frame, ts_mean(frame, "volume", 40), 19), 13)
    right = _rank_series(frame, _rank_series(frame, corr) ** 5)
    return (left < right).astype(float)


def _alpha059(frame: pd.DataFrame) -> pd.Series:
    return _close_path_change(frame, 20)


def _alpha060(frame: pd.DataFrame) -> pd.Series:
    return _money_flow(frame, 20)


def _alpha062(frame: pd.DataFrame) -> pd.Series:
    return -_corr_series(frame, frame["high"], _rank_series(frame, frame["volume"]), 5)


def _alpha061(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _decay_series(frame, delta(frame, "vwap", 1), 12))
    right = _rank_series(
        frame,
        _decay_series(
            frame,
            _rank_series(frame, _corr_series(frame, frame["low"], ts_mean(frame, "volume", 80), 8)),
            17,
        ),
    )
    return -_series_max(left, right)


def _alpha064(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(
        frame,
        _decay_series(
            frame,
            _corr_series(frame, _rank_series(frame, frame["vwap"]), _rank_series(frame, frame["volume"]), 4),
            4,
        ),
    )
    corr = _corr_series(frame, _rank_series(frame, frame["close"]), _rank_series(frame, ts_mean(frame, "volume", 60)), 4)
    right = _rank_series(frame, _decay_series(frame, _ts_max_series(frame, corr, 13), 14))
    return -_series_max(left, right)


def _alpha068(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    base = (midpoint - _delay_series(frame, midpoint, 1)) * (frame["high"] - frame["low"]) / frame["volume"].replace(0, pd.NA)
    return _sma_series(frame, base, 15, 2)


def _alpha073(frame: pd.DataFrame) -> pd.Series:
    left_corr = correlation(frame, "close", "volume", 10)
    left = _ts_rank_series(frame, _decay_series(frame, _decay_series(frame, left_corr, 16), 4), 5)
    right = _rank_series(frame, _decay_series(frame, _corr_series(frame, frame["vwap"], ts_mean(frame, "volume", 30), 4), 3))
    return -(left - right)


def _alpha074(frame: pd.DataFrame) -> pd.Series:
    low_vwap_mix = frame["low"] * 0.35 + frame["vwap"] * 0.65
    left = _rank_series(
        frame,
        _corr_series(frame, _ts_sum_series(frame, low_vwap_mix, 20), _ts_sum_series(frame, ts_mean(frame, "volume", 40), 20), 7),
    )
    right = _rank_series(frame, _corr_series(frame, _rank_series(frame, frame["vwap"]), _rank_series(frame, frame["volume"]), 6))
    return left + right


def _alpha076(frame: pd.DataFrame) -> pd.Series:
    value = (frame["close"] / delay(frame, "close", 1) - 1.0).abs() / frame["volume"].replace(0, pd.NA)
    return _safe_div(_ts_std_series(frame, value, 20), _ts_mean_series(frame, value, 20))


def _alpha077(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    left = _rank_series(frame, _decay_series(frame, midpoint - frame["vwap"], 20))
    right = _rank_series(frame, _decay_series(frame, _corr_series(frame, midpoint, ts_mean(frame, "volume", 40), 3), 6))
    return _series_min(left, right)


def _alpha078(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    typical_mean = _ts_mean_series(frame, typical, 12)
    denominator = 0.015 * _ts_mean_series(frame, (frame["close"] - typical_mean).abs(), 12)
    return _safe_div(typical - typical_mean, denominator)


def _alpha085(frame: pd.DataFrame) -> pd.Series:
    volume_ratio = _safe_div(frame["volume"], ts_mean(frame, "volume", 20))
    return _ts_rank_series(frame, volume_ratio, 20) * _ts_rank_series(frame, -delta(frame, "close", 7), 8)


def _alpha086(frame: pd.DataFrame) -> pd.Series:
    acceleration = ((delay(frame, "close", 20) - delay(frame, "close", 10)) / 10.0) - (
        (delay(frame, "close", 10) - frame["close"]) / 10.0
    )
    fallback = -(frame["close"] - delay(frame, "close", 1))
    return pd.Series(
        np.select([acceleration > 0.25, acceleration < 0.0], [-1.0, 1.0], default=np.nan),
        index=frame.index,
    ).fillna(fallback)


def _alpha087(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _decay_series(frame, delta(frame, "vwap", 4), 7))
    denominator = frame["open"] - (frame["high"] + frame["low"]) / 2.0
    right_base = _safe_div(frame["low"] - frame["vwap"], denominator)
    right = _ts_rank_series(frame, _decay_series(frame, right_base, 11), 7)
    return -(left + right)


def _alpha089(frame: pd.DataFrame) -> pd.Series:
    fast = sma(frame, "close", 13, 2)
    slow = sma(frame, "close", 27, 2)
    diff = fast - slow
    return 2.0 * (diff - _sma_series(frame, diff, 10, 2))


def _alpha090(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(frame, _corr_series(frame, _rank_series(frame, frame["vwap"]), _rank_series(frame, frame["volume"]), 5))


def _alpha091(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, frame["close"] - ts_max(frame, "close", 5))
    right = _rank_series(frame, _corr_series(frame, ts_mean(frame, "volume", 40), frame["low"], 5))
    return -(left * right)


def _alpha092(frame: pd.DataFrame) -> pd.Series:
    price_mix = frame["close"] * 0.35 + frame["vwap"] * 0.65
    left = _rank_series(frame, _decay_series(frame, _delta_series(frame, price_mix, 2), 3))
    right = _ts_rank_series(
        frame,
        _decay_series(frame, _corr_series(frame, ts_mean(frame, "volume", 180), frame["close"], 13).abs(), 5),
        15,
    )
    return -_series_max(left, right)


def _alpha093(frame: pd.DataFrame) -> pd.Series:
    downside = pd.concat([frame["open"] - frame["low"], frame["open"] - delay(frame, "open", 1)], axis=1).max(axis=1)
    return _ts_sum_series(frame, downside.where(frame["open"] < delay(frame, "open", 1), 0.0), 20)


def _alpha098(frame: pd.DataFrame) -> pd.Series:
    mean100 = ts_mean(frame, "close", 100)
    signal = _safe_div(_delta_series(frame, mean100, 100), delay(frame, "close", 100))
    drawdown = -(frame["close"] - ts_min(frame, "close", 100))
    short_delta = -delta(frame, "close", 3)
    return drawdown.where(signal <= 0.05, short_delta)


def _alpha099(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(frame, _cov_series(frame, _rank_series(frame, frame["close"]), _rank_series(frame, frame["volume"]), 5))


def _alpha096(frame: pd.DataFrame) -> pd.Series:
    return _sma_series(frame, _sma_series(frame, _stoch_rsv(frame, 9), 3, 1), 3, 1)


def _alpha102(frame: pd.DataFrame) -> pd.Series:
    volume_delta = frame["volume"] - delay(frame, "volume", 1)
    gain = volume_delta.where(volume_delta > 0, 0.0)
    return _safe_div(_sma_series(frame, gain, 6, 1), _sma_series(frame, volume_delta.abs(), 6, 1)) * 100.0


def _alpha101(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _corr_series(frame, frame["close"], _ts_sum_series(frame, ts_mean(frame, "volume", 30), 37), 15))
    right = _rank_series(
        frame,
        _corr_series(frame, _rank_series(frame, frame["high"] * 0.1 + frame["vwap"] * 0.9), _rank_series(frame, frame["volume"]), 11),
    )
    return -(left < right).astype(float)


def _alpha105(frame: pd.DataFrame) -> pd.Series:
    return -_corr_series(frame, _rank_series(frame, frame["open"]), _rank_series(frame, frame["volume"]), 10)


def _alpha107(frame: pd.DataFrame) -> pd.Series:
    return (
        -_rank_series(frame, frame["open"] - delay(frame, "high", 1))
        * _rank_series(frame, frame["open"] - delay(frame, "close", 1))
        * _rank_series(frame, frame["open"] - delay(frame, "low", 1))
    )


def _alpha108(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, frame["high"] - ts_min(frame, "high", 2))
    right = _rank_series(frame, _corr_series(frame, frame["vwap"], ts_mean(frame, "volume", 120), 6))
    return -(left.clip(lower=1e-12) ** right)


def _alpha104(frame: pd.DataFrame) -> pd.Series:
    corr = correlation(frame, "high", "volume", 5)
    return -_delta_series(frame, corr, 5) * _rank_series(frame, ts_std(frame, "close", 20))


def _alpha109(frame: pd.DataFrame) -> pd.Series:
    spread = frame["high"] - frame["low"]
    first = _sma_series(frame, spread, 10, 2)
    return _safe_div(first, _sma_series(frame, first, 10, 2))


def _alpha110(frame: pd.DataFrame) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    up = (frame["high"] - previous_close).clip(lower=0)
    down = (previous_close - frame["low"]).clip(lower=0)
    return _safe_div(_ts_sum_series(frame, up, 20), _ts_sum_series(frame, down, 20)) * 100.0


def _alpha111(frame: pd.DataFrame) -> pd.Series:
    pressure = _safe_div(
        frame["volume"] * ((frame["close"] - frame["low"]) - (frame["high"] - frame["close"])),
        frame["high"] - frame["low"],
    )
    return _sma_series(frame, pressure, 11, 2) - _sma_series(frame, pressure, 4, 2)


def _alpha112(frame: pd.DataFrame) -> pd.Series:
    close_delta = frame["close"] - delay(frame, "close", 1)
    gain = close_delta.where(close_delta > 0, 0.0)
    loss = close_delta.abs().where(close_delta < 0, 0.0)
    sum_gain = _ts_sum_series(frame, gain, 12)
    sum_loss = _ts_sum_series(frame, loss, 12)
    return _safe_div(sum_gain - sum_loss, sum_gain + sum_loss) * 100.0


def _alpha113(frame: pd.DataFrame) -> pd.Series:
    delayed_close_mean = _ts_mean_series(frame, delay(frame, "close", 5), 20)
    sum5 = ts_sum(frame, "close", 5)
    sum20 = ts_sum(frame, "close", 20)
    return -(
        _rank_series(frame, delayed_close_mean)
        * correlation(frame, "close", "volume", 2)
        * _rank_series(frame, _corr_series(frame, sum5, sum20, 2))
    )


def _alpha115(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _corr_series(frame, frame["high"] * 0.9 + frame["close"] * 0.1, ts_mean(frame, "volume", 30), 10))
    right = _rank_series(
        frame,
        _corr_series(
            frame,
            _ts_rank_series(frame, (frame["high"] + frame["low"]) / 2.0, 4),
            _ts_rank_series(frame, frame["volume"], 10),
            7,
        ),
    )
    return left**right


def _alpha114(frame: pd.DataFrame) -> pd.Series:
    range_ratio = _safe_div(frame["high"] - frame["low"], ts_mean(frame, "close", 5))
    left = _rank_series(frame, _delay_series(frame, range_ratio, 2))
    middle = _safe_div(_rank_series(frame, _rank_series(frame, frame["volume"])), _safe_div(range_ratio, frame["vwap"] - frame["close"]))
    return left * middle


def _alpha117(frame: pd.DataFrame) -> pd.Series:
    return _ts_rank_series(frame, frame["volume"], 32) * (
        1.0 - _ts_rank_series(frame, frame["close"] + frame["high"] - frame["low"], 16)
    ) * (1.0 - ts_rank(frame, "ret", 32))


def _alpha118(frame: pd.DataFrame) -> pd.Series:
    return _safe_div(ts_sum(_one_col(frame, "value", frame["high"] - frame["open"]), "value", 20), ts_sum(_one_col(frame, "value", frame["open"] - frame["low"]), "value", 20)) * 100.0


def _alpha119(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(
        frame,
        _decay_series(frame, _corr_series(frame, frame["vwap"], _ts_sum_series(frame, ts_mean(frame, "volume", 5), 26), 5), 7),
    )
    corr = _corr_series(frame, _rank_series(frame, frame["open"]), _rank_series(frame, ts_mean(frame, "volume", 15)), 21)
    right = _rank_series(frame, _decay_series(frame, _ts_rank_series(frame, _ts_min_series(frame, corr, 9), 7), 8))
    return left - right


def _alpha120(frame: pd.DataFrame) -> pd.Series:
    return _safe_div(_rank_series(frame, frame["vwap"] - frame["close"]), _rank_series(frame, frame["vwap"] + frame["close"]))


def _alpha121(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, frame["vwap"] - ts_min(frame, "vwap", 12))
    right = _ts_rank_series(
        frame,
        _corr_series(frame, ts_rank(frame, "vwap", 20), _ts_rank_series(frame, ts_mean(frame, "volume", 60), 2), 18),
        3,
    )
    return -(left**right)


def _alpha122(frame: pd.DataFrame) -> pd.Series:
    log_close = np.log(frame["close"].clip(lower=1e-12))
    smoothed = _sma_series(frame, _sma_series(frame, _sma_series(frame, log_close, 13, 2), 13, 2), 13, 2)
    return _safe_div(smoothed - _delay_series(frame, smoothed, 1), _delay_series(frame, smoothed, 1))


def _alpha123(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    left = _rank_series(frame, _corr_series(frame, _ts_sum_series(frame, midpoint, 20), _ts_sum_series(frame, ts_mean(frame, "volume", 60), 20), 9))
    right = _rank_series(frame, correlation(frame, "low", "volume", 6))
    return -(left < right).astype(float)


def _alpha124(frame: pd.DataFrame) -> pd.Series:
    denominator = _decay_series(frame, _rank_series(frame, ts_max(frame, "close", 30)), 2)
    return _safe_div(frame["close"] - frame["vwap"], denominator)


def _alpha125(frame: pd.DataFrame) -> pd.Series:
    numerator = _rank_series(frame, _decay_series(frame, _corr_series(frame, frame["vwap"], ts_mean(frame, "volume", 80), 17), 20))
    denominator = _rank_series(frame, _decay_series(frame, _delta_series(frame, frame["close"] * 0.5 + frame["vwap"] * 0.5, 3), 16))
    return _safe_div(numerator, denominator)


def _alpha130(frame: pd.DataFrame) -> pd.Series:
    midpoint = (frame["high"] + frame["low"]) / 2.0
    numerator = _rank_series(frame, _decay_series(frame, _corr_series(frame, midpoint, ts_mean(frame, "volume", 40), 9), 10))
    denominator = _rank_series(
        frame,
        _decay_series(frame, _corr_series(frame, _rank_series(frame, frame["vwap"]), _rank_series(frame, frame["volume"]), 7), 3),
    )
    return _safe_div(numerator, denominator)


def _alpha127(frame: pd.DataFrame) -> pd.Series:
    high_close = ts_max(frame, "close", 12)
    value = 100.0 * _safe_div(frame["close"] - high_close, high_close**2)
    return np.sqrt(_ts_mean_series(frame, value.abs(), 12))


def _alpha128(frame: pd.DataFrame) -> pd.Series:
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    previous_typical = _delay_series(frame, typical, 1)
    positive = (typical * frame["volume"]).where(typical > previous_typical, 0.0)
    negative = (typical * frame["volume"]).where(typical < previous_typical, 0.0)
    money_ratio = _safe_div(_ts_sum_series(frame, positive, 14), _ts_sum_series(frame, negative, 14))
    return 100.0 - _safe_div(pd.Series(100.0, index=frame.index), 1.0 + money_ratio)


def _alpha129(frame: pd.DataFrame) -> pd.Series:
    close_delta = delta(frame, "close", 1)
    return _ts_sum_series(frame, close_delta.abs().where(close_delta < 0, 0.0), 12)


def _alpha131(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, delta(frame, "vwap", 1))
    right = _ts_rank_series(frame, _corr_series(frame, frame["close"], ts_mean(frame, "volume", 50), 18), 18)
    return left.clip(lower=1e-12) ** right


def _alpha133(frame: pd.DataFrame) -> pd.Series:
    return ((20.0 - highday(frame, "high", 20)) / 20.0 * 100.0) - ((20.0 - lowday(frame, "low", 20)) / 20.0 * 100.0)


def _alpha135(frame: pd.DataFrame) -> pd.Series:
    ratio = _safe_div(frame["close"], delay(frame, "close", 20))
    return _sma_series(frame, _delay_series(frame, ratio, 1), 20, 1)


def _alpha136(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(frame, delta(frame, "ret", 3)) * correlation(frame, "open", "volume", 10)


def _alpha137(frame: pd.DataFrame) -> pd.Series:
    return _alpha137_base(frame)


def _alpha138(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _decay_series(frame, _delta_series(frame, frame["low"] * 0.7 + frame["vwap"] * 0.3, 3), 20))
    corr = _corr_series(
        frame,
        _ts_rank_series(frame, frame["low"], 8),
        _ts_rank_series(frame, ts_mean(frame, "volume", 60), 17),
        5,
    )
    corr = pd.to_numeric(corr, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    right = _ts_rank_series(frame, _decay_series(frame, _ts_rank_series(frame, corr, 19), 16), 7)
    return -(left - right)


def _alpha140(frame: pd.DataFrame) -> pd.Series:
    rank_spread = (
        _rank_series(frame, frame["open"])
        + _rank_series(frame, frame["low"])
        - _rank_series(frame, frame["high"])
        - _rank_series(frame, frame["close"])
    )
    left = _rank_series(frame, _decay_series(frame, rank_spread, 8))
    corr = _corr_series(
        frame,
        _ts_rank_series(frame, frame["close"], 8),
        _ts_rank_series(frame, ts_mean(frame, "volume", 60), 20),
        8,
    )
    right = _ts_rank_series(frame, _decay_series(frame, corr, 7), 3)
    return _series_min(left, right)


def _alpha141(frame: pd.DataFrame) -> pd.Series:
    return -_rank_series(
        frame,
        _corr_series(frame, _rank_series(frame, frame["high"]), _rank_series(frame, ts_mean(frame, "volume", 15)), 9),
    )


def _alpha142(frame: pd.DataFrame) -> pd.Series:
    return (
        -_rank_series(frame, _ts_rank_series(frame, frame["close"], 10))
        * _rank_series(frame, delta(_one_col(frame, "_delta_close", delta(frame, "close", 1)), "_delta_close", 1))
        * _rank_series(frame, _ts_rank_series(frame, _safe_div(frame["volume"], ts_mean(frame, "volume", 20)), 5))
    )


def _alpha143(frame: pd.DataFrame) -> pd.Series:
    sorted_frame = frame.sort_values(["symbol", "trade_date"], kind="mergesort")
    output = pd.Series(index=sorted_frame.index, dtype="float64")
    for _, group in sorted_frame.groupby("symbol", sort=False):
        previous = 1.0
        previous_close = np.nan
        values: list[float] = []
        for close in group["close"]:
            if pd.notna(close) and pd.notna(previous_close) and close > previous_close and previous_close != 0:
                previous = previous * ((float(close) - float(previous_close)) / float(previous_close))
            values.append(previous)
            previous_close = close
        output.loc[group.index] = values
    return output.reindex(frame.index)


def _alpha144(frame: pd.DataFrame) -> pd.Series:
    previous_close = delay(frame, "close", 1)
    condition = frame["close"] < previous_close
    value = _safe_div((_safe_div(frame["close"], previous_close) - 1.0).abs(), frame["amount"])
    return _safe_div(_sum_if_series(frame, value, condition, 20), _count_true_series(frame, condition, 20))


def _alpha145(frame: pd.DataFrame) -> pd.Series:
    return _safe_div(ts_mean(frame, "volume", 9) - ts_mean(frame, "volume", 26), ts_mean(frame, "volume", 12)) * 100.0


def _alpha146(frame: pd.DataFrame) -> pd.Series:
    ret = _safe_div(frame["close"], delay(frame, "close", 1)) - 1.0
    ret_sma = _sma_series(frame, ret, 61, 2)
    residual = ret - ret_sma
    numerator = _ts_mean_series(frame, residual, 20) * residual
    denominator = _sma_series(frame, residual - residual**2, 60, 1)
    return _safe_div(numerator, denominator)


def _alpha147(frame: pd.DataFrame) -> pd.Series:
    return _regbeta_series(frame, ts_mean(frame, "close", 12), 12)


def _alpha148(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _corr_series(frame, frame["open"], _ts_sum_series(frame, ts_mean(frame, "volume", 60), 9), 6))
    right = _rank_series(frame, frame["open"] - ts_min(frame, "open", 14))
    return -(left < right).astype(float)


def _alpha149(frame: pd.DataFrame) -> pd.Series:
    benchmark_return = _safe_div(frame["benchmark_index_close"], _delay_series(frame, frame["benchmark_index_close"], 1)) - 1.0
    stock_return = _safe_div(frame["close"], delay(frame, "close", 1)) - 1.0
    benchmark_down = frame["benchmark_index_close"] < _delay_series(frame, frame["benchmark_index_close"], 1)
    return _filtered_regbeta_xy_series(frame, stock_return, benchmark_return, benchmark_down, 252)


def _alpha153(frame: pd.DataFrame) -> pd.Series:
    return (ts_mean(frame, "close", 3) + ts_mean(frame, "close", 6) + ts_mean(frame, "close", 12) + ts_mean(frame, "close", 24)) / 4.0


def _alpha152(frame: pd.DataFrame) -> pd.Series:
    ratio = _safe_div(frame["close"], delay(frame, "close", 9))
    smoothed = _sma_series(frame, _delay_series(frame, ratio, 1), 9, 1)
    delayed = _delay_series(frame, smoothed, 1)
    spread = _ts_mean_series(frame, delayed, 12) - _ts_mean_series(frame, delayed, 26)
    return _sma_series(frame, spread, 9, 1)


def _alpha154(frame: pd.DataFrame) -> pd.Series:
    left = frame["vwap"] - ts_min(frame, "vwap", 16)
    right = _corr_series(frame, frame["vwap"], ts_mean(frame, "volume", 180), 18)
    return (left < right).astype(float)


def _alpha155(frame: pd.DataFrame) -> pd.Series:
    fast = sma(frame, "volume", 13, 2)
    slow = sma(frame, "volume", 27, 2)
    diff = fast - slow
    return diff - _sma_series(frame, diff, 10, 2)


def _alpha156(frame: pd.DataFrame) -> pd.Series:
    left = _rank_series(frame, _decay_series(frame, delta(frame, "vwap", 5), 3))
    price_mix = frame["open"] * 0.15 + frame["low"] * 0.85
    right = _rank_series(frame, _decay_series(frame, -_safe_div(_delta_series(frame, price_mix, 2), price_mix), 3))
    return -_series_max(left, right)


def _alpha157(frame: pd.DataFrame) -> pd.Series:
    close_delta_rank = _rank_series(frame, delta(frame, "close", 5))
    nested = _rank_series(frame, _rank_series(frame, -close_delta_rank))
    left_base = _rank_series(frame, _rank_series(frame, np.log(_ts_sum_series(frame, _ts_min_series(frame, nested, 2), 1).clip(lower=1e-12))))
    left = _ts_min_series(frame, _ts_prod_series(frame, left_base, 1), 5)
    right = _ts_rank_series(frame, _delay_series(frame, -frame["ret"], 6), 5)
    return left + right


def _alpha158(frame: pd.DataFrame) -> pd.Series:
    close_sma = sma(frame, "close", 15, 2)
    return ((frame["high"] - close_sma) - (frame["low"] - close_sma)) / frame["close"].replace(0, pd.NA)


def _alpha160(frame: pd.DataFrame) -> pd.Series:
    value = ts_std(frame, "close", 20).where(frame["close"] <= delay(frame, "close", 1), 0.0)
    return _sma_series(frame, value, 20, 1)


def _alpha159(frame: pd.DataFrame) -> pd.Series:
    previous_close = delay(frame, "close", 1)

    def component(window: int, multiplier: float) -> pd.Series:
        low_or_prev = _series_min(frame["low"], previous_close)
        high_or_prev = _series_max(frame["high"], previous_close)
        numerator = frame["close"] - _ts_sum_series(frame, low_or_prev, window)
        denominator = _ts_sum_series(frame, high_or_prev - low_or_prev, window)
        return _safe_div(numerator, denominator) * multiplier * 24.0

    return (component(6, 12.0) + component(12, 6.0) + component(24, 6.0)) * 100.0 / (
        6.0 * 12.0 + 6.0 * 24.0 + 12.0 * 24.0
    )


def _alpha162(frame: pd.DataFrame) -> pd.Series:
    rsi = _rsi(frame, 12)
    return _safe_div(rsi - _ts_min_series(frame, rsi, 12), _ts_max_series(frame, rsi, 12) - _ts_min_series(frame, rsi, 12))


def _alpha163(frame: pd.DataFrame) -> pd.Series:
    return _rank_series(frame, -frame["ret"] * ts_mean(frame, "volume", 20) * frame["vwap"] * (frame["high"] - frame["close"]))


def _alpha164(frame: pd.DataFrame) -> pd.Series:
    close_delta = frame["close"] - delay(frame, "close", 1)
    impulse = pd.Series(1.0, index=frame.index)
    impulse = impulse.where(frame["close"] <= delay(frame, "close", 1), _safe_div(pd.Series(1.0, index=frame.index), close_delta))
    numerator = impulse - _ts_min_series(frame, impulse, 12)
    base = _safe_div(numerator, frame["high"] - frame["low"]) * 100.0
    return _sma_series(frame, base, 13, 2)


def _sumac_oscillator(frame: pd.DataFrame, window: int) -> pd.Series:
    residual = frame["close"] - ts_mean(frame, "close", window)
    cumulative = _ts_cumsum_series(frame, residual)
    return _safe_div(_ts_max_series(frame, cumulative, window) - _ts_min_series(frame, cumulative, window), ts_std(frame, "close", window))


def _alpha165(frame: pd.DataFrame) -> pd.Series:
    return _sumac_oscillator(frame, 48)


def _alpha166(frame: pd.DataFrame) -> pd.Series:
    window = 20
    ret = _safe_div(frame["close"], delay(frame, "close", 1)) - 1.0
    centered = ret - _ts_mean_series(frame, ret, window)
    numerator = -20.0 * ((window - 1.0) ** 1.5) * _ts_sum_series(frame, centered, window)
    denominator = ((window - 1.0) * (window - 2.0) * _ts_sum_series(frame, centered**2, window)) ** 1.5
    return _safe_div(numerator, denominator)


def _alpha167(frame: pd.DataFrame) -> pd.Series:
    return _ts_sum_series(frame, (frame["close"] - delay(frame, "close", 1)).clip(lower=0), 12)


def _alpha169(frame: pd.DataFrame) -> pd.Series:
    close_delta = delta(frame, "close", 1)
    signal = _delay_series(frame, _sma_series(frame, close_delta, 9, 1), 1)
    spread = _ts_mean_series(frame, signal, 12) - _ts_mean_series(frame, signal, 26)
    return _sma_series(frame, spread, 10, 1)


def _alpha170(frame: pd.DataFrame) -> pd.Series:
    left = _safe_div(_rank_series(frame, _safe_div(pd.Series(1.0, index=frame.index), frame["close"])) * frame["volume"], ts_mean(frame, "volume", 20))
    middle = _safe_div(frame["high"] * _rank_series(frame, frame["high"] - frame["close"]), ts_mean(frame, "high", 5))
    return left * middle - _rank_series(frame, frame["vwap"] - delay(frame, "vwap", 5))


def _alpha171(frame: pd.DataFrame) -> pd.Series:
    numerator = -((frame["low"] - frame["close"]) * (frame["open"] ** 5))
    denominator = (frame["close"] - frame["high"]) * (frame["close"] ** 5)
    return _safe_div(numerator, denominator)


def _alpha172(frame: pd.DataFrame) -> pd.Series:
    plus_di = _safe_div(_ts_sum_series(frame, frame["hd"].where((frame["hd"] > 0) & (frame["hd"] > frame["ld"]), 0.0), 14) * 100.0, ts_sum(frame, "tr", 14))
    minus_di = _safe_div(_ts_sum_series(frame, frame["ld"].where((frame["ld"] > 0) & (frame["ld"] > frame["hd"]), 0.0), 14) * 100.0, ts_sum(frame, "tr", 14))
    return _ts_mean_series(frame, (plus_di - minus_di).abs() + plus_di, 6)


def _alpha174(frame: pd.DataFrame) -> pd.Series:
    value = ts_std(frame, "close", 20).where(frame["close"] > delay(frame, "close", 1), 0.0)
    return _sma_series(frame, value, 20, 1)


def _alpha173(frame: pd.DataFrame) -> pd.Series:
    close_sma = sma(frame, "close", 13, 2)
    log_close = np.log(frame["close"].clip(lower=1e-12))
    log_sma = _sma_series(frame, _sma_series(frame, _sma_series(frame, log_close, 13, 2), 13, 2), 13, 2)
    return 3.0 * close_sma - 2.0 * _sma_series(frame, close_sma, 13, 2) + log_sma


def _alpha176(frame: pd.DataFrame) -> pd.Series:
    low_min = ts_min(frame, "low", 12)
    high_max = ts_max(frame, "high", 12)
    price_rank = _rank_series(frame, _safe_div(frame["close"] - low_min, high_max - low_min))
    return _corr_series(frame, price_rank, _rank_series(frame, frame["volume"]), 6)


def _alpha181(frame: pd.DataFrame) -> pd.Series:
    stock_return = _safe_div(frame["close"], delay(frame, "close", 1)) - 1.0
    stock_residual = stock_return - _ts_mean_series(frame, stock_return, 20)
    benchmark_centered = frame["benchmark_index_close"] - _ts_mean_series(frame, frame["benchmark_index_close"], 20)
    numerator = _ts_sum_series(frame, stock_residual - benchmark_centered**2, 20)
    denominator = _ts_sum_series(frame, benchmark_centered**3, 20)
    return _safe_div(numerator, denominator)


def _alpha179(frame: pd.DataFrame) -> pd.Series:
    return _rank_series(frame, correlation(frame, "vwap", "volume", 4)) * _rank_series(
        frame,
        _corr_series(frame, _rank_series(frame, frame["low"]), _rank_series(frame, ts_mean(frame, "volume", 50)), 12),
    )


def _alpha180(frame: pd.DataFrame) -> pd.Series:
    close_delta_7 = delta(frame, "close", 7)
    high_volume_signal = -_ts_rank_series(frame, close_delta_7.abs(), 60) * np.sign(close_delta_7)
    return high_volume_signal.where(ts_mean(frame, "volume", 20) < frame["volume"], -frame["volume"])


def _alpha182(frame: pd.DataFrame) -> pd.Series:
    temp = frame.copy()
    same_up = (frame["close"] > frame["open"]) & (frame["benchmark_index_close"] > frame["benchmark_index_open"])
    same_down = (frame["close"] < frame["open"]) & (frame["benchmark_index_close"] < frame["benchmark_index_open"])
    temp["_same_direction"] = same_up | same_down
    return count_true(temp, "_same_direction", 20) / 20.0


def _alpha183(frame: pd.DataFrame) -> pd.Series:
    return _sumac_oscillator(frame, 24)


def _alpha184(frame: pd.DataFrame) -> pd.Series:
    open_close = frame["open"] - frame["close"]
    delayed_spread = _delay_series(frame, open_close, 1)
    return _rank_series(frame, _corr_series(frame, delayed_spread, frame["close"], 200)) + _rank_series(frame, open_close)


def _alpha185(frame: pd.DataFrame) -> pd.Series:
    return _rank_series(frame, -((1.0 - _safe_div(frame["open"], frame["close"])) ** 2))


def _alpha186(frame: pd.DataFrame) -> pd.Series:
    plus_di = _safe_div(_ts_sum_series(frame, frame["hd"].where((frame["hd"] > 0) & (frame["hd"] > frame["ld"]), 0.0), 14) * 100.0, ts_sum(frame, "tr", 14))
    minus_di = _safe_div(_ts_sum_series(frame, frame["ld"].where((frame["ld"] > 0) & (frame["ld"] > frame["hd"]), 0.0), 14) * 100.0, ts_sum(frame, "tr", 14))
    dx = _safe_div((minus_di - plus_di).abs(), minus_di + plus_di) * 100.0
    adx = _ts_mean_series(frame, dx, 6)
    return (adx + _delay_series(frame, adx, 6)) / 2.0


def _alpha187(frame: pd.DataFrame) -> pd.Series:
    upside = pd.concat([frame["high"] - frame["open"], frame["open"] - delay(frame, "open", 1)], axis=1).max(axis=1)
    return _ts_sum_series(frame, upside.where(frame["open"] > delay(frame, "open", 1), 0.0), 20)


def _alpha188(frame: pd.DataFrame) -> pd.Series:
    spread = frame["high"] - frame["low"]
    spread_sma = _sma_series(frame, spread, 11, 2)
    return _safe_div(spread - spread_sma, spread_sma) * 100.0


def _alpha189(frame: pd.DataFrame) -> pd.Series:
    mean6 = ts_mean(frame, "close", 6)
    return _ts_mean_series(frame, (frame["close"] - mean6).abs(), 6)


def _alpha190(frame: pd.DataFrame) -> pd.Series:
    one_day_return = _safe_div(frame["close"], delay(frame, "close", 1)) - 1.0
    geometric_return = _safe_div(frame["close"], delay(frame, "close", 19)) ** (1.0 / 20.0) - 1.0
    deviation_sq = (one_day_return - geometric_return) ** 2
    upside = one_day_return > geometric_return
    downside = one_day_return < geometric_return
    numerator = (_count_true_series(frame, upside, 20) - 1.0) * _sum_if_series(frame, deviation_sq, downside, 20)
    denominator = _count_true_series(frame, downside, 20) * _sum_if_series(frame, deviation_sq, upside, 20)
    ratio = pd.to_numeric(_safe_div(numerator, denominator), errors="coerce")
    return np.log(ratio)


def _alpha191(frame: pd.DataFrame) -> pd.Series:
    return _corr_series(frame, ts_mean(frame, "volume", 20), frame["low"], 5) + (frame["high"] + frame["low"]) / 2.0 - frame["close"]
