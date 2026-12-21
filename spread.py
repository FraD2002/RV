import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def curve(pair, beta=1.0):
    x, y = pair.columns
    return (pair[x] - beta * pair[y]).rename(f"{x} - {beta:g} × {y} (bp)")


def screen(s):
    # Fixed economic weight. Both tests include a constant.
    adf = adfuller(s, regression="c", autolag="AIC")
    kp = kpss(s, regression="c", nlags="auto")
    if adf[1] < .05 <= kp[1]:
        assessment = "Supports level stationarity"
    elif kp[1] < .05 <= adf[1]:
        assessment = "Evidence against level stationarity"
    else:
        assessment = "Inconclusive"
    return pd.Series(dict(mean=s.mean(), sd=s.std(), adf_p=adf[1], adf_lags=adf[2],
                          kpss_p=kp[1], kpss_lags=kp[2], assessment=assessment))


def rolling_stats(pair, window=126):
    changes = pair.diff()
    rolling = pair.rolling(window)
    corr = changes.iloc[:, 0].rolling(window).corr(changes.iloc[:, 1])
    return pd.concat([rolling.mean().add_suffix(" mean"), rolling.std().add_suffix(" sd"),
                      corr.rename("Change correlation")], axis=1)
