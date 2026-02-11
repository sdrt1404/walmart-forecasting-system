def add_lags(df, lags=[1, 2, 4]):
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby('Store')['Weekly_Sales'].shift(lag)
    return df

def add_rolling_features(df, windows=[4]):
    for window in windows:
        df[f'rolling_mean_{window}'] = (
            df.groupby('Store')['Weekly_Sales']
            .shift(1)
            .rolling(window)
            .mean()
        )
    return df

def add_time_features(df):
    df['month'] = df['Date'].dt.month
    df['week'] = df['Date'].dt.isocalendar().week
    df['year'] = df['Date'].dt.year
    return df

"""def add_growth_feature(df):
    df['sales_growth'] = (
        df.groupby('Store')['Weekly_Sales']
        .pct_change()
    )
    return df"""

def add_volatility_feature(df):
    df['rolling_std_4'] = (
        df.groupby('Store')['Weekly_Sales']
        .shift(1)
        .rolling(4)
        .std()
    )
    return df

def add_holiday_interaction(df):
    df['holiday_lag_interaction'] = df['Holiday_Flag'] * df['lag_1']
    return df

def add_temperature_deviation(df):
    temp_mean = df.groupby('Store')['Temperature'].transform('mean')
    df['temp_deviation'] = df['Temperature'] - temp_mean
    return df


