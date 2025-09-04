import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statistics as stats

# Tickers for the stocks to be analyzed
# Replace with actual ticker symbols as needed
# Equities, indicies, or securities to be that should be analyzed should be relative competitors

TICKER1 = 'T' 
TICKER2 = 'TMUS'
TICKER3 = 'VZ'
TICKER4 = 'CMCSA'

mean_std_dev_window = 10  # Rolling window for mean and standard deviation calculations
num_std_dev_thresh = .1 # Number of standard deviations to use as a threshold for strategy decisions

Start = '2009-01-01'
End = '2013-01-01'
Interval = '1d'  # Data interval (e.g., '1d' for daily, '1h' for hourly)

# Fetch historical data for a specific stock
def get_data():
    tickers = [TICKER1, TICKER2, TICKER3, TICKER4]
    df = yf.download(tickers, Start, End, interval = Interval)
    return df.fillna(0)  # Fill NaNs to avoid issues in calculations



# find the percentage change in adjusted close prices
def percentage_transform(df):
    df['Adj_T1_PERC'] = (df['Close'].loc[:, f'{TICKER1}']) / (df['Close'].loc[:, f'{TICKER1}'].shift(1)) - 1
    df['Adj_T2_PERC'] = (df['Close'].loc[:, f'{TICKER2}' ])/ (df['Close'].loc[:, f'{TICKER2}'].shift(1)) - 1
    df['Adj_T3_PERC'] = (df['Close'].loc[:, f'{TICKER3}']) / (df['Close'].loc[:, f'{TICKER3}'].shift(1)) - 1
    df['Adj_T4_PERC'] = (df['Close'].loc[:, f'{TICKER4}']) / (df['Close'].loc[:, f'{TICKER4}'].shift(1)) - 1
    return df.fillna(0)  # Fill NaNs to avoid issues in cumulative returns


    
def plot_data(df):
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['Adj_T1_PERC'], label=f'{TICKER1} Adjusted Percentage', color='blue')
    plt.plot(df.index, df['Adj_T2_PERC'], label=f'{TICKER2} Adjusted Percentage', color='purple')
    plt.plot(df.index, df['Adj_T3_PERC'], label=f'{TICKER3} Adjusted Percentage', color='green')
    plt.plot(df.index, df['Adj_T4_PERC'], label=f'{TICKER4} Adjusted Percentage', color='red')
    plt.title('Adjusted Percentage Returns of Stocks')
    plt.xlabel('Date')
    plt.ylabel('Adjusted Percentage Return')
    plt.legend()
    plt.grid()
    plt.show()

    df = collective_mean_std_dev(df)
    # Calculate cumulative rolling mean of adjusted percentage returns

    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df["cum_rolling_mean"], label=f'Cumulative Rolling Mean over {mean_std_dev_window} days', color='orange')
    plt.plot(df.index, df['rolling_std_dev'], label= f'Standard Deviation of returns for 4 Tickers over {mean_std_dev_window} days', color='blue')
    plt.title('Cumulative Rolling Mean of Adjusted Percentage Returns')
    plt.xlabel('Date')
    plt.ylabel(f'Cumulative Rolling Mean over {mean_std_dev_window} Days')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['CUMULATIVE_STRATEGY'], label='Cumulative Strategy Return', color='blue')
    plt.plot(df.index, df['CUMULATIVE_HOLD'], label='Cumulative Buy and Hold Return', color='orange')
    plt.title('Cumulative Returns: Strategy vs Buy and Hold')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid()
    plt.show()



def collective_mean_std_dev(df):
    # Calculate the mean of the adjusted percentage returns
    df["rolling_mean_t1"] = df['Adj_T1_PERC'].rolling(mean_std_dev_window).mean()
    df["rolling_mean_t2"] = df['Adj_T2_PERC'].rolling(mean_std_dev_window).mean()
    df["rolling_mean_t3"] = df['Adj_T3_PERC'].rolling(mean_std_dev_window).mean()
    df["rolling_mean_t4"] = df['Adj_T4_PERC'].rolling(mean_std_dev_window).mean()
    
    df["cum_rolling_mean"] = (df["rolling_mean_t1"] + df["rolling_mean_t2"] + df["rolling_mean_t3"] + df["rolling_mean_t4"]) / 4
    df["rolling_std_dev"] = df[['Adj_T1_PERC', 'Adj_T2_PERC', 'Adj_T3_PERC', 'Adj_T4_PERC']].rolling(mean_std_dev_window).std().mean(axis=1)
    print(f'The mean of {TICKER1, TICKER2, TICKER3, TICKER4} daily returns over {mean_std_dev_window} days: {df["cum_rolling_mean"]}')

    return df.fillna(0)  # Fill NaNs to avoid issues in cumulative returns

def strategy(df):
    df["Stategy_Short1"] = np.where(df["Adj_T1_PERC"] > (df["cum_rolling_mean"] + (num_std_dev_thresh * df["rolling_std_dev"])), 1, 0)
    df["Strategy_Short2"] = np.where(df["Adj_T2_PERC"] > (df["cum_rolling_mean"] + (num_std_dev_thresh * df["rolling_std_dev"])), 1, 0)
    df["Strategy_Short3"] = np.where(df["Adj_T3_PERC"] > (df["cum_rolling_mean"] + (num_std_dev_thresh * df["rolling_std_dev"])), 1, 0)
    df["Strategy_Short4"] = np.where(df["Adj_T4_PERC"] > (df["cum_rolling_mean"] + (num_std_dev_thresh * df["rolling_std_dev"])), 1, 0)
    df["Strategy_Long1"] = np.where(df["Adj_T1_PERC"] < (df["cum_rolling_mean"] - (num_std_dev_thresh * df["rolling_std_dev"])), -1, 0)
    df["Strategy_Long2"] = np.where(df["Adj_T2_PERC"] < (df["cum_rolling_mean"] - (num_std_dev_thresh * df["rolling_std_dev"])), -1, 0)
    df["Strategy_Long3"] = np.where(df["Adj_T3_PERC"] < (df["cum_rolling_mean"] - (num_std_dev_thresh * df["rolling_std_dev"])), -1, 0)
    df["Strategy_Long4"] = np.where(df["Adj_T4_PERC"] < (df["cum_rolling_mean"] - (num_std_dev_thresh * df["rolling_std_dev"])), -1, 0)

    df["Total_Strategy_T1"] = df["Stategy_Short1"] + df["Strategy_Long1"]
    df["Total_Strategy_T2"] = df["Strategy_Short2"] + df["Strategy_Long2"]
    df["Total_Strategy_T3"] = df["Strategy_Short3"] + df["Strategy_Long3"]
    df["Total_Strategy_T4"] = df["Strategy_Short4"] + df["Strategy_Long4"]


    return df.fillna(0)  # Fill NaNs to avoid issues in cumulative returns

def backtest(df):
    df["CUMULATIVE_STRATEGY_T1"] = (1 + df["Total_Strategy_T1"].shift(1) * df['Close'][TICKER1].pct_change()).cumprod() - 1
    df["CUMULATIVE_STRATEGY_T2"] = (1 + df["Total_Strategy_T2"].shift(1) * df['Close'][TICKER2].pct_change()).cumprod() - 1
    df["CUMULATIVE_STRATEGY_T3"] = (1 + df["Total_Strategy_T3"].shift(1) * df['Close'][TICKER3].pct_change()).cumprod() - 1
    df["CUMULATIVE_STRATEGY_T4"] = (1 + df["Total_Strategy_T4"].shift(1) * df['Close'][TICKER4].pct_change()).cumprod() - 1
    df['CUMULATIVE_STRATEGY'] = (df["CUMULATIVE_STRATEGY_T1"] + df["CUMULATIVE_STRATEGY_T2"] + df["CUMULATIVE_STRATEGY_T3"] + df["CUMULATIVE_STRATEGY_T4"])
    df["CUMULATIVE_HOLD_T1"] = (1 + df['Close'][TICKER1].pct_change()).cumprod() - 1
    df["CUMULATIVE_HOLD_T2"] = (1 + df['Close'][TICKER2].pct_change()).cumprod() - 1
    df["CUMULATIVE_HOLD_T3"] = (1 + df['Close'][TICKER3].pct_change()).cumprod() - 1
    df["CUMULATIVE_HOLD_T4"] = (1 + df['Close'][TICKER4].pct_change()).cumprod() - 1
    df['CUMULATIVE_HOLD'] = (df["CUMULATIVE_HOLD_T1"] + df["CUMULATIVE_HOLD_T2"] + df["CUMULATIVE_HOLD_T3"] + df["CUMULATIVE_HOLD_T4"])

    
    return df.fillna(0)  # Fill NaNs to avoid issues in cumulative returns

def main(df):
    get_data()
    print(df)
    percentage_transform(df)
    collective_mean_std_dev(df)
    strategy(df)
    backtest(df)
    plot_data(df)
    return df


df = get_data()
main(df)
