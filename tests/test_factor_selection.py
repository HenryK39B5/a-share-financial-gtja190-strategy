import pandas as pd

from research.factors.selection import fit_factor_selector


def test_fit_factor_selector_supports_lasso_and_ridge():
    panel = pd.DataFrame(
        {
            "symbol": ["000001", "000002", "000003", "000004"],
            "month_end": pd.to_datetime(["2021-03-31"] * 4),
            "next_month_return": [0.05, 0.01, -0.02, 0.08],
            "net_margin": [0.2, 0.1, -0.1, 0.3],
            "cash_flow_to_profit": [1.5, 1.0, 0.5, 1.8],
        }
    )

    lasso = fit_factor_selector(
        panel, feature_columns=["net_margin", "cash_flow_to_profit"], method="lasso"
    )
    ridge = fit_factor_selector(
        panel, feature_columns=["net_margin", "cash_flow_to_profit"], method="ridge"
    )

    assert set(lasso["feature_columns"]) == {"net_margin", "cash_flow_to_profit"}
    assert set(ridge["feature_columns"]) == {"net_margin", "cash_flow_to_profit"}
    assert len(lasso["coefficients"]) == 2
    assert len(ridge["coefficients"]) == 2
    assert lasso["method"] == "lasso"
    assert ridge["method"] == "ridge"
