#!/usr/bin/env python3

import os
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['axes.unicode_minus'] = False

from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
np.random.seed(42)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

TIMEFRAMES = {
    '2h': 'BTCUSDT_2h_ohlcv.csv',
    '4h': 'BTCUSDT_4h_ohlcv.csv',
    '8h': 'BTCUSDT_8h_ohlcv.csv',
    '1d': 'BTCUSDT_1d_ohlcv.csv',
}
HORIZONS = [1, 2, 4, 12]
RV_WINDOW = 5
TRAIN_RATIO = 0.70
MAX_TRAIN_WINDOW = 100

model_configs = {
    'linear': {'kernel': 'linear', 'C': 1.0, 'epsilon': 0.001, 'cache_size': 500},
    'rbf':    {'kernel': 'rbf',    'C': 10.0, 'gamma': 'scale', 'epsilon': 0.001, 'cache_size': 500},
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("MULTI-HORIZON BITCOIN VOLATILITY FORECASTING USING SVR")
print("=" * 80)
print(f"Project root : {PROJECT_ROOT}")
print(f"Data dir     : {DATA_DIR}")
print(f"Output dir   : {OUTPUT_DIR}")


print("\n" + "=" * 80)
print("STEP 1: Loading data...")
print("=" * 80)

for tf_name, fname in TIMEFRAMES.items():
    fpath = os.path.join(DATA_DIR, fname)
    if not os.path.exists(fpath):
        print(f"  [ERROR] File not found: {fpath}")
        print(f"  Please ensure the CSV file is in the 'data/' directory.")
        raise FileNotFoundError(f"Missing data file: {fname}")
    print(f"  [OK] {fpath}")

data_raw = {}
for tf_name, fname in TIMEFRAMES.items():
    fpath = os.path.join(DATA_DIR, fname)
    df = pd.read_csv(fpath, parse_dates=['close_time'])
    df['close_time'] = pd.to_datetime(df['close_time'].astype(str).str.replace('_', ' '))
    df.sort_values('close_time', inplace=True)
    df.reset_index(drop=True, inplace=True)
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)
    data_raw[tf_name] = df
    print(f"  {tf_name}: {len(df)} rows, {df['close_time'].min()} -> {df['close_time'].max()}")


print("\n" + "=" * 80)
print("STEP 2: Computing log returns and realized volatility...")
print("=" * 80)

data_features = {}
for tf_name, df in data_raw.items():
    df = df.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['RV'] = df['log_return'].rolling(window=RV_WINDOW).std()
    data_features[tf_name] = df
    print(f"  {tf_name}: RV mean={df['RV'].mean():.6f}, std={df['RV'].std():.6f}")


print("\n" + "=" * 80)
print("STEP 3: Feature engineering...")
print("=" * 80)

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    for i in range(period, len(gain)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line

def compute_bb_width(series, window=20, num_std=2):
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    return (sma + num_std * std - (sma - num_std * std)) / sma

for tf_name, df in data_features.items():
    df = df.copy()
    for lag in [1, 2, 3, 5, 10]:
        df[f'RV_lag{lag}'] = df['RV'].shift(lag)
    for lag in [1, 2, 3]:
        df[f'ret_lag{lag}'] = df['log_return'].shift(lag)
    for lag in [1, 2]:
        df[f'vol_lag{lag}'] = df['volume'].shift(lag)
    df['RSI14'] = compute_rsi(df['close'], 14).shift(1)
    macd_line, signal_line = compute_macd(df['close'], 12, 26, 9)
    df['MACD_signal'] = signal_line.shift(1)
    df['BB_width'] = compute_bb_width(df['close'], 20, 2).shift(1)
    df['HL_spread'] = ((df['high'] - df['low']) / df['close']).shift(1)
    data_features[tf_name] = df
    print(f"  {tf_name}: features computed, {len(df)} rows")

print("\n" + "=" * 80)
print("STEP 4: Constructing target variables...")
print("=" * 80)

feature_cols = [
    'RV_lag1', 'RV_lag2', 'RV_lag3', 'RV_lag5', 'RV_lag10',
    'ret_lag1', 'ret_lag2', 'ret_lag3',
    'vol_lag1', 'vol_lag2',
    'RSI14', 'MACD_signal', 'BB_width', 'HL_spread'
]

datasets = {}
for tf_name, df in data_features.items():
    datasets[tf_name] = {}
    for h in HORIZONS:
        df_h = df.copy()
        df_h['target'] = df_h['RV'].shift(-h)
        df_h.dropna(subset=feature_cols + ['target'], inplace=True)
        df_h.reset_index(drop=True, inplace=True)
        X = df_h[feature_cols].values
        y = df_h['target'].values
        times = df_h['close_time'].values
        datasets[tf_name][h] = (X, y, times)
        print(f"  {tf_name}/h={h}: {len(y)} samples")

print("\n" + "=" * 80)
print("STEP 5-7: Walk-forward validation with SVR...")
print("=" * 80)

results = {}
best_predictions = {}
best_models_info = {}
tf_order = ['2h', '4h', '8h', '1d']

total_start = time.time()

for tf_name in tf_order:
    for h in HORIZONS:
        X, y, times = datasets[tf_name][h]
        n_total = len(y)
        n_train = int(n_total * TRAIN_RATIO)
        n_test = n_total - n_train

        if n_train < 10 or n_test < 5:
            continue

        scaler = MinMaxScaler()
        scaler.fit(X[:n_train])
        X_all_scaled = scaler.transform(X)

        for kernel_name, cfg in model_configs.items():
            t0 = time.time()
            print(f"  Running {tf_name}/h={h}/{kernel_name} (train={n_train}, test={n_test})...", flush=True)

            y_true_list = []
            y_pred_list = []

            for i in range(n_train, n_total):
                start_idx = max(0, i - MAX_TRAIN_WINDOW)
                X_train_wf = X_all_scaled[start_idx:i]
                y_train_wf = y[start_idx:i]
                X_test_wf = X_all_scaled[i:i+1]

                svr = SVR(**cfg)
                svr.fit(X_train_wf, y_train_wf)

                yhat = svr.predict(X_test_wf)[0]
                y_true_list.append(y[i])
                y_pred_list.append(yhat)

            y_true_arr = np.array(y_true_list)
            y_pred_arr = np.array(y_pred_list)

            mae = mean_absolute_error(y_true_arr, y_pred_arr)
            rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))

            mask = y_true_arr != 0
            mape = np.mean(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) * 100 if mask.sum() > 0 else np.nan
            r2 = r2_score(y_true_arr, y_pred_arr)

            key = (tf_name, h, kernel_name)
            results[key] = {
                'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2,
                'y_true': y_true_arr, 'y_pred': y_pred_arr,
                'n_train': n_train, 'n_test': n_test,
            }
            elapsed = time.time() - t0
            print(f"    DONE in {elapsed:.1f}s: MAE={mae:.6f}, RMSE={rmse:.6f}, MAPE={mape:.2f}%, R2={r2:.4f}")

print(f"\nTotal walk-forward time: {time.time() - total_start:.1f}s")

print("\n" + "=" * 80)
print("STEP 9: Best kernel per (timeframe, horizon)...")
print("=" * 80)

for tf_name in tf_order:
    for h in HORIZONS:
        best_rmse = np.inf
        best_kernel = None
        for kernel_name in model_configs.keys():
            key = (tf_name, h, kernel_name)
            if key in results and results[key]['RMSE'] < best_rmse:
                best_rmse = results[key]['RMSE']
                best_kernel = kernel_name
        if best_kernel:
            best_models_info[(tf_name, h)] = best_kernel
            best_predictions[(tf_name, h)] = (
                results[(tf_name, h, best_kernel)]['y_true'],
                results[(tf_name, h, best_kernel)]['y_pred']
            )
            print(f"  {tf_name}/h={h}: Best = {best_kernel} (RMSE={best_rmse:.6f})")

print("\n" + "=" * 80)
print("STEP 10: Generating figures...")
print("=" * 80)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("  Figure 1: BTC Daily Closing Price...")
df_1d = data_raw['1d']
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df_1d['close_time'], df_1d['close'], color='#1f77b4', linewidth=1.0)
ax.set_title('Bitcoin (BTCUSDT) Daily Closing Price', fontsize=14, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price (USDT)', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_btc_daily_price.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

print("  Figure 2: Prediction vs Actual (1d, h=1)...")
if ('1d', 1) in best_predictions:
    y_true, y_pred = best_predictions[('1d', 1)]
    X_1d1, y_1d1, times_1d1 = datasets['1d'][1]
    n_train_1d1 = int(len(y_1d1) * TRAIN_RATIO)
    test_times = pd.to_datetime(times_1d1[n_train_1d1:])

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test_times[:len(y_true)], y_true, color='#1f77b4', linewidth=1.0, label='Actual RV', alpha=0.8)
    ax.plot(test_times[:len(y_pred)], y_pred, color='#d62728', linewidth=1.0, label='Predicted RV', alpha=0.8)
    best_k = best_models_info.get(('1d', 1), 'rbf')
    ax.set_title(f'Actual vs Predicted Volatility - 1d, h=1 (Best Kernel: {best_k})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Realized Volatility', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig2_pred_vs_actual_1d_h1.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

print("  Figure 3: RMSE bar chart...")
colors_h = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
n_tfs = len(tf_order)
n_horizons = len(HORIZONS)
bar_width = 0.18
x = np.arange(n_tfs)

fig, ax = plt.subplots(figsize=(12, 6))
for j, h in enumerate(HORIZONS):
    rmses = []
    for tfn in tf_order:
        key = (tfn, h, best_models_info.get((tfn, h), 'rbf'))
        rmses.append(results[key]['RMSE'] if key in results else 0)
    bars = ax.bar(x + j * bar_width, rmses, bar_width, label=f'h={h}', color=colors_h[j], edgecolor='white')
    for bar, val in zip(bars, rmses):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.0001,
                    f'{val:.5f}', ha='center', va='bottom', fontsize=7, rotation=45)
ax.set_xlabel('Timeframe', fontsize=12)
ax.set_ylabel('RMSE (Best Kernel)', fontsize=12)
ax.set_title('RMSE by Timeframe and Forecast Horizon (Best Kernel)', fontsize=14, fontweight='bold')
ax.set_xticks(x + bar_width * (n_horizons - 1) / 2)
ax.set_xticklabels(tf_order, fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'fig3_rmse_bar_chart.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

print("  Figure 4: R-squared heatmap...")
r2_matrix = np.full((len(tf_order), len(HORIZONS)), np.nan)
for i, tfn in enumerate(tf_order):
    for j, h in enumerate(HORIZONS):
        key = (tfn, h, best_models_info.get((tfn, h), 'rbf'))
        if key in results:
            r2_matrix[i, j] = results[key]['R2']

fig, ax = plt.subplots(figsize=(8, 6))
vmin = np.nanmin(r2_matrix); vmax = max(np.nanmax(r2_matrix), 0.01)
im = ax.imshow(r2_matrix, cmap='YlOrRd', aspect='auto', vmin=vmin, vmax=vmax)
ax.set_xticks(range(len(HORIZONS)))
ax.set_xticklabels([f'h={h}' for h in HORIZONS], fontsize=11)
ax.set_yticks(range(len(tf_order)))
ax.set_yticklabels(tf_order, fontsize=11)
ax.set_title('R-squared Heatmap (Best Kernel per Combination)', fontsize=14, fontweight='bold')
for i in range(len(tf_order)):
    for j in range(len(HORIZONS)):
        val = r2_matrix[i, j]
        if not np.isnan(val):
            color = 'white' if (val - vmin) > (vmax - vmin) * 0.5 else 'black'
            ax.text(j, i, f'{val:.4f}', ha='center', va='center', fontsize=10, color=color)
plt.colorbar(im, ax=ax, label='R-squared')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'fig4_r2_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

print("  Figure 5: Scatter plot (1d, h=1)...")
if ('1d', 1) in best_predictions:
    y_true, y_pred = best_predictions[('1d', 1)]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.5, s=25, color='#1f77b4', edgecolors='none')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax.set_xlabel('Actual Volatility', fontsize=12)
    ax.set_ylabel('Predicted Volatility', fontsize=12)
    best_k = best_models_info.get(('1d', 1), 'rbf')
    ax.set_title(f'Actual vs Predicted Volatility - 1d, h=1 (Kernel: {best_k})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig5_scatter_1d_h1.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

print("  Figure 6: Feature importance (permutation, 1d, h=1, RBF)...")
if ('1d', 1, 'rbf') in results:
    X_1d1, y_1d1, times_1d1 = datasets['1d'][1]
    n_train_1d1 = int(len(y_1d1) * TRAIN_RATIO)

    scaler = MinMaxScaler()
    scaler.fit(X_1d1[:n_train_1d1])
    X_train_scaled = scaler.transform(X_1d1[:n_train_1d1])
    X_test_scaled = scaler.transform(X_1d1[n_train_1d1:])

    svr_rbf = SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.001, cache_size=500)
    svr_rbf.fit(X_train_scaled, y_1d1[:n_train_1d1])

    perm_result = permutation_importance(svr_rbf, X_test_scaled, y_1d1[n_train_1d1:],
                                          n_repeats=10, random_state=42, n_jobs=-1)

    sorted_idx = perm_result.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(sorted_idx)), perm_result.importances_mean[sorted_idx],
            xerr=perm_result.importances_std[sorted_idx], color='#2ca02c', edgecolor='white')
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feature_cols[i] for i in sorted_idx], fontsize=10)
    ax.set_xlabel('Permutation Importance (decrease in R-squared)', fontsize=12)
    ax.set_title('Feature Importance - 1d, h=1 (RBF SVR)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig6_feature_importance_1d_h1_rbf.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

print("  Figure 7 (bonus): Feature importance (permutation, 1d, h=1, Linear)...")
if ('1d', 1, 'linear') in results:
    X_1d1, y_1d1, times_1d1 = datasets['1d'][1]
    n_train_1d1 = int(len(y_1d1) * TRAIN_RATIO)

    scaler = MinMaxScaler()
    scaler.fit(X_1d1[:n_train_1d1])
    X_train_scaled = scaler.transform(X_1d1[:n_train_1d1])
    X_test_scaled = scaler.transform(X_1d1[n_train_1d1:])

    svr_lin = SVR(kernel='linear', C=1.0, epsilon=0.001, cache_size=500)
    svr_lin.fit(X_train_scaled, y_1d1[:n_train_1d1])

    perm_result_lin = permutation_importance(svr_lin, X_test_scaled, y_1d1[n_train_1d1:],
                                              n_repeats=10, random_state=42, n_jobs=-1)

    sorted_idx = perm_result_lin.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(sorted_idx)), perm_result_lin.importances_mean[sorted_idx],
            xerr=perm_result_lin.importances_std[sorted_idx], color='#1f77b4', edgecolor='white')
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feature_cols[i] for i in sorted_idx], fontsize=10)
    ax.set_xlabel('Permutation Importance (decrease in R-squared)', fontsize=12)
    ax.set_title('Feature Importance - 1d, h=1 (Linear SVR)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig7_feature_importance_1d_h1_linear.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

figure_files = {
    'Figure 1': 'fig1_btc_daily_price.png',
    'Figure 2': 'fig2_pred_vs_actual_1d_h1.png',
    'Figure 3': 'fig3_rmse_bar_chart.png',
    'Figure 4': 'fig4_r2_heatmap.png',
    'Figure 5': 'fig5_scatter_1d_h1.png',
    'Figure 6': 'fig6_feature_importance_1d_h1_rbf.png',
    'Figure 7': 'fig7_feature_importance_1d_h1_linear.png',
}
print("\n  --- Figure verification ---")
for label, fname in figure_files.items():
    fpath = os.path.join(OUTPUT_DIR, fname)
    status = 'OK' if os.path.exists(fpath) else 'MISSING'
    size_kb = os.path.getsize(fpath) / 1024 if os.path.exists(fpath) else 0
    print(f"  {label}: {fname} [{status}] ({size_kb:.0f} KB)")

print("\n" + "=" * 80)
print("STEP 11: STRUCTURED RESULTS SUMMARY")
print("=" * 80)

print("\n" + "-" * 110)
print(f"{'TF':<6} {'Horizon':<8} {'Kernel':<8} {'MAE':<12} {'RMSE':<12} {'MAPE(%)':<10} {'R2':<10}")
print("-" * 110)

for tf_name in tf_order:
    for h in HORIZONS:
        for kernel_name in ['linear', 'rbf']:
            key = (tf_name, h, kernel_name)
            if key in results:
                r = results[key]
                mape_s = f"{r['MAPE']:.2f}" if not np.isnan(r['MAPE']) else "N/A"
                print(f"{tf_name:<6} h={h:<5} {kernel_name:<8} {r['MAE']:<12.6f} {r['RMSE']:<12.6f} {mape_s:<10} {r['R2']:<10.4f}")
        print()

print("\n" + "-" * 70)
print("BEST KERNEL PER (TIMEFRAME, HORIZON) - Lowest RMSE")
print("-" * 70)
print(f"{'TF':<6} {'Horizon':<8} {'Best':<10} {'RMSE':<12} {'MAE':<12} {'MAPE(%)':<10} {'R2':<10}")
print("-" * 70)
for tf_name in tf_order:
    for h in HORIZONS:
        if (tf_name, h) in best_models_info:
            bk = best_models_info[(tf_name, h)]
            r = results[(tf_name, h, bk)]
            mape_s = f"{r['MAPE']:.2f}" if not np.isnan(r['MAPE']) else "N/A"
            print(f"{tf_name:<6} h={h:<5} {bk:<10} {r['RMSE']:<12.6f} {r['MAE']:<12.6f} {mape_s:<10} {r['R2']:<10.4f}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print(f"All figures saved to: {OUTPUT_DIR}")
print("=" * 80)
