# ============================================================
# Multi-Horizon Bitcoin Volatility Forecasting Using SVR
# ============================================================

*   **Python >= 3.9**

## Struktur Direktori

```
volatility_svm_project/
|
|-- volatility_svm_analysis.py    # Script utama analisis
|-- requirements.txt              # Dependencies Python
|
|-- data/                         # Dataset CSV (WAJIB ada sebelum dijalankan)
|   |-- BTCUSDT_2h_ohlcv.csv
|   |-- BTCUSDT_4h_ohlcv.csv
|   |-- BTCUSDT_8h_ohlcv.csv
|   |-- BTCUSDT_1d_ohlcv.csv
|
|-- output/                       # Hasil figur PNG (otomatis dibuat)
|   |-- fig1_btc_daily_price.png
|   |-- fig2_pred_vs_actual_1d_h1.png
|   |-- fig3_rmse_bar_chart.png
|   |-- fig4_r2_heatmap.png
|   |-- fig5_scatter_1d_h1.png
|   |-- fig6_feature_importance_1d_h1_rbf.png
|   +-- fig7_feature_importance_1d_h1_linear.png
```

## Cara Menjalankan

### 1. Setup Environment

```bash
# Buat virtual environment (opsional tapi direkomendasikan)
python -m venv venv

# Aktifkan virtual environment
# Linux / macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Pastikan Data Ada

Pastikan ke-4 file CSV sudah ditempatkan di folder `data/`.
Jika belum, salin file CSV ke folder tersebut.

### 3. Jalankan Analisis

```bash
python volatility_svm_analysis.py
```

### 4. Hasil

Script akan menghasilkan:
- **7 figur PNG** di folder `output/`
- **Output metrics** di console (MAE, RMSE, MAPE, R2 untuk semua kombinasi)
