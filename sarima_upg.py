"""
=============================================================================
PREDIKSI JUMLAH PENUMPANG DOMESTIK BANDARA SULTAN HASANUDDIN MAKASSAR
Metode: Seasonal AutoRegressive Integrated Moving Average (SARIMA)
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error
from itertools import product
import pmdarima as pm
import os
import glob

# ─── Path otomatis: cari CSV di folder yang sama dengan script ───────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output_sarima")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cari file CSV: prioritaskan file yang mengandung 'UPG' atau 'domestik',
# lalu fallback ke CSV pertama yang ditemukan di folder yang sama.
_candidates = (
    glob.glob(os.path.join(BASE_DIR, "*UPG*domestik*.csv")) +
    glob.glob(os.path.join(BASE_DIR, "*domestik*.csv")) +
    glob.glob(os.path.join(BASE_DIR, "*UPG*.csv")) +
    glob.glob(os.path.join(BASE_DIR, "*.csv"))
)
if not _candidates:
    raise FileNotFoundError(
        f"Tidak ada file CSV di folder:\n  {BASE_DIR}\n"
        "Pastikan file data (mis. lalinud_UPG_domestik.csv) "
        "berada di folder yang sama dengan sarima_upg.py"
    )
DATA_PATH = _candidates[0]
print(f"📂 File data  : {DATA_PATH}")
print(f"📁 Output dir : {OUTPUT_DIR}\n")

# ─── Konfigurasi Warna & Style ────────────────────────────────────────────────
COLORS = {
    "primary":   "#1a3a5c",
    "secondary": "#2e7bcf",
    "accent":    "#e84545",
    "success":   "#27ae60",
    "warning":   "#f39c12",
    "light_bg":  "#f4f8fc",
    "grid":      "#dce8f5",
}
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.facecolor":     COLORS["light_bg"],
    "figure.facecolor":   "white",
    "axes.grid":          True,
    "grid.color":         COLORS["grid"],
    "grid.linewidth":     0.8,
})

# ═══════════════════════════════════════════════════════════════════════════════
# 1. MEMUAT & MEMPERSIAPKAN DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  SARIMA — Prediksi Penumpang Domestik Bandara Sultan Hasanuddin")
print("=" * 70)

df_raw = pd.read_csv(DATA_PATH)

# Kolom target: total penumpang (datang + berangkat)
df_raw["Total_Penumpang"] = df_raw["Penumpang_Datang"] + df_raw["Penumpang_Berangkat"]
df_raw["Periode"] = pd.to_datetime(df_raw["Periode"], format="%Y-%m")
df_raw = df_raw.sort_values("Periode").reset_index(drop=True)

# Hapus baris 2026-05 (data parsial — hanya separuh bulan)
df_raw = df_raw[df_raw["Periode"] < "2026-05-01"].copy()

# Buat Series time-index
ts = df_raw.set_index("Periode")["Total_Penumpang"].asfreq("MS")

print(f"\n✔  Data dimuat: {len(ts)} observasi bulanan")
print(f"   Rentang   : {ts.index[0].strftime('%B %Y')} — {ts.index[-1].strftime('%B %Y')}")
print(f"   Min       : {ts.min():,.0f} penumpang")
print(f"   Max       : {ts.max():,.0f} penumpang")
print(f"   Rata-rata : {ts.mean():,.0f} penumpang\n")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. VISUALISASI EKSPLORASI DATA (EDA)
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 20))
gs  = GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.35)

# ── 2a. Deret Waktu Asli ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.fill_between(ts.index, ts.values, alpha=0.18, color=COLORS["secondary"])
ax1.plot(ts.index, ts.values, color=COLORS["primary"], linewidth=2, marker="o",
         markersize=4, label="Total Penumpang")
ax1.set_title("Data Historis Penumpang Domestik — Bandara Sultan Hasanuddin (UPG)",
              fontsize=14, fontweight="bold", pad=12)
ax1.set_xlabel("Periode")
ax1.set_ylabel("Jumlah Penumpang")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f} Jt"))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=9)

# annotasi COVID
ax1.axvspan(pd.Timestamp("2020-03"), pd.Timestamp("2020-07"),
            color="#e84545", alpha=0.12, label="Dampak COVID-19")
ax1.legend(fontsize=10)

# ── 2b. Statistik per Bulan (Boxplot Musiman) ─────────────────────────────────
ax2 = fig.add_subplot(gs[1, :])
month_data = {m: ts[ts.index.month == m].values
              for m in range(1, 13)}
month_names = ["Jan","Feb","Mar","Apr","Mei","Jun",
               "Jul","Agu","Sep","Okt","Nov","Des"]
bp = ax2.boxplot(list(month_data.values()), patch_artist=True,
                 medianprops=dict(color=COLORS["accent"], linewidth=2))
for patch, color in zip(bp["boxes"], [COLORS["secondary"]]*12):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax2.set_xticklabels(month_names)
ax2.set_title("Distribusi Penumpang per Bulan — Pola Musiman", fontsize=13, fontweight="bold")
ax2.set_ylabel("Jumlah Penumpang")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f} Jt"))

# ── 2c. ACF ───────────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[2, 0])
plot_acf(ts, lags=36, ax=ax3, color=COLORS["secondary"],
         title="ACF — Data Asli", alpha=0.05)
ax3.set_xlabel("Lag (bulan)")

# ── 2d. PACF ──────────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[2, 1])
plot_pacf(ts, lags=24, ax=ax4, color=COLORS["primary"],
          title="PACF — Data Asli", alpha=0.05)
ax4.set_xlabel("Lag (bulan)")

# ── 2e. Tren Tahunan ──────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[3, :])
yearly = ts.resample("YE").sum()
bars = ax5.bar(yearly.index.year, yearly.values / 1e6,
               color=COLORS["secondary"], alpha=0.75, width=0.6, edgecolor="white")
for bar, val in zip(bars, yearly.values / 1e6):
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             f"{val:.1f} Jt", ha="center", va="bottom", fontsize=9, fontweight="bold",
             color=COLORS["primary"])
ax5.set_title("Total Penumpang per Tahun", fontsize=13, fontweight="bold")
ax5.set_xlabel("Tahun")
ax5.set_ylabel("Jumlah Penumpang (Juta)")
ax5.set_xticks(yearly.index.year)

fig.suptitle("Eksplorasi Data — Penumpang Domestik Bandara Sultan Hasanuddin",
             fontsize=15, fontweight="bold", y=0.98, color=COLORS["primary"])
plt.savefig(os.path.join(OUTPUT_DIR, "01_eda.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✔  Plot EDA disimpan → 01_eda.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. UJI STASIONARITAS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3] Uji Stasionaritas")
print("-" * 50)

def uji_adf(series, label):
    result = adfuller(series.dropna())
    stasioner = "✔ STASIONER" if result[1] < 0.05 else "✘ TIDAK STASIONER"
    print(f"   {label}")
    print(f"     ADF Stat : {result[0]:.4f}  |  p-value : {result[1]:.4f}  →  {stasioner}")
    return result[1] < 0.05

s0 = uji_adf(ts, "Data Asli")
s1 = uji_adf(ts.diff(1).dropna(), "Differencing d=1")
s12 = uji_adf(ts.diff(12).dropna(), "Differencing Musiman D=1 (lag-12)")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. DEKOMPOSISI MUSIMAN
# ═══════════════════════════════════════════════════════════════════════════════
decomp = seasonal_decompose(ts, model="additive", period=12)

fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
fig.suptitle("Dekomposisi Deret Waktu — Penumpang Domestik UPG\n(Metode Aditif, Periode=12)",
             fontsize=13, fontweight="bold", color=COLORS["primary"])

components = [
    (ts,               "Data Asli",          COLORS["primary"]),
    (decomp.trend,     "Tren",               COLORS["secondary"]),
    (decomp.seasonal,  "Musiman (Seasonal)", COLORS["success"]),
    (decomp.resid,     "Residual",           COLORS["accent"]),
]
for ax, (comp, title, color) in zip(axes, components):
    ax.plot(comp, color=color, linewidth=1.8)
    ax.set_ylabel(title, fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f} Jt"))
    if title == "Residual":
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_decomposisi.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✔  Plot Dekomposisi disimpan → 02_decomposisi.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PEMILIHAN ORDER SARIMA (auto_arima)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[5] Pencarian Order SARIMA Terbaik (auto_arima) …")
print("-" * 50)

# Pisah train / test (12 bulan terakhir = test)
TRAIN_END = ts.index[-13]   # sampai sebelum 12 bulan terakhir
TEST_START = ts.index[-12]

train = ts[:TRAIN_END]
test  = ts[TEST_START:]

print(f"   Train : {train.index[0].strftime('%Y-%m')} — {train.index[-1].strftime('%Y-%m')} "
      f"({len(train)} obs)")
print(f"   Test  : {test.index[0].strftime('%Y-%m')} — {test.index[-1].strftime('%Y-%m')} "
      f"({len(test)} obs)")

auto_model = pm.auto_arima(
    train,
    start_p=0, max_p=3,
    start_q=0, max_q=3,
    d=None,
    start_P=0, max_P=2,
    start_Q=0, max_Q=2,
    D=1, m=12,
    seasonal=True,
    information_criterion="aic",
    stepwise=True,
    suppress_warnings=True,
    error_action="ignore",
    trace=False,
)

order         = auto_model.order          # (p, d, q)
seasonal_order = auto_model.seasonal_order  # (P, D, Q, m)

print(f"\n   ★  Order Terpilih  : SARIMA{order}x{seasonal_order}")
print(f"      AIC             : {auto_model.aic():.2f}")
print(f"      BIC             : {auto_model.bic():.2f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. FITTING MODEL SARIMA FINAL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[6] Fitting Model SARIMA …")
print("-" * 50)

model = SARIMAX(
    train,
    order=order,
    seasonal_order=seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
result = model.fit(disp=False)

print(result.summary())

# ═══════════════════════════════════════════════════════════════════════════════
# 7. DIAGNOSTIK RESIDUAL
# ═══════════════════════════════════════════════════════════════════════════════
fig = result.plot_diagnostics(figsize=(14, 10))
fig.suptitle("Diagnostik Residual Model SARIMA",
             fontsize=13, fontweight="bold", color=COLORS["primary"])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_diagnostik_residual.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n✔  Plot Diagnostik Residual disimpan → 03_diagnostik_residual.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. EVALUASI IN-SAMPLE (TEST SET)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[8] Evaluasi Model pada Data Test …")
print("-" * 50)

# Prediksi 12 bulan ke depan dari akhir training
forecast_test = result.get_forecast(steps=len(test))
pred_mean  = forecast_test.predicted_mean
pred_ci    = forecast_test.conf_int(alpha=0.05)

mae  = mean_absolute_error(test.values, pred_mean.values)
mse  = mean_squared_error(test.values, pred_mean.values)
rmse = np.sqrt(mse)
mape = np.mean(np.abs((test.values - pred_mean.values) / test.values)) * 100

print(f"   MAE   : {mae:>15,.0f} penumpang")
print(f"   RMSE  : {rmse:>15,.0f} penumpang")
print(f"   MAPE  : {mape:>14.2f} %")
print(f"   Akurasi: {100 - mape:.2f} %")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. REFIT DENGAN SEMUA DATA + PREDIKSI 12 BULAN KE DEPAN
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[9] Refit dengan seluruh data & prediksi 12 bulan ke depan …")

model_full = SARIMAX(
    ts,
    order=order,
    seasonal_order=seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
result_full = model_full.fit(disp=False)

N_FORECAST = 12
forecast_future = result_full.get_forecast(steps=N_FORECAST)
future_mean = forecast_future.predicted_mean
future_ci   = forecast_future.conf_int(alpha=0.05)

# Buat index untuk prediksi ke depan
future_index = pd.date_range(
    start=ts.index[-1] + pd.DateOffset(months=1),
    periods=N_FORECAST, freq="MS"
)
future_mean.index = future_index
future_ci.index   = future_index

print("\n   Prediksi 12 Bulan ke Depan:")
print(f"   {'Periode':<12} {'Prediksi':>15} {'CI Bawah 95%':>15} {'CI Atas 95%':>14}")
print("   " + "-" * 58)
for idx in future_index:
    p  = future_mean[idx]
    lo = future_ci.iloc[future_index.get_loc(idx), 0]
    hi = future_ci.iloc[future_index.get_loc(idx), 1]
    print(f"   {idx.strftime('%Y-%m'):<12} {p:>15,.0f} {lo:>15,.0f} {hi:>14,.0f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 10. PLOT UTAMA — HISTORIS + TEST + PREDIKSI
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(16, 13), gridspec_kw={"height_ratios": [2, 1]})

# ── Panel Atas: Seluruh Deret + Prediksi ─────────────────────────────────────
ax = axes[0]

ax.fill_between(ts.index, ts.values,
                alpha=0.12, color=COLORS["secondary"])
ax.plot(ts.index, ts.values,
        color=COLORS["primary"], linewidth=1.8, label="Data Historis", zorder=3)

# Fitted in-sample
fitted = result_full.fittedvalues
ax.plot(fitted.index, fitted.values,
        color=COLORS["success"], linewidth=1.4, linestyle="--",
        label="Fitted SARIMA", zorder=4)

# Prediksi future
ax.plot(future_mean.index, future_mean.values,
        color=COLORS["accent"], linewidth=2.5, marker="D",
        markersize=6, label="Prediksi 12 Bln ke Depan", zorder=5)
ax.fill_between(future_mean.index,
                future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                color=COLORS["accent"], alpha=0.18,
                label="Interval Kepercayaan 95%")

ax.axvline(x=ts.index[-1], color="gray", linestyle=":", linewidth=1.5,
           label=f"Batas Data ({ts.index[-1].strftime('%Y-%m')})")

ax.set_title(
    f"Prediksi Penumpang Domestik Bandara Sultan Hasanuddin (UPG)\n"
    f"Model SARIMA{order}×{seasonal_order}  |  MAPE Test: {mape:.2f}%",
    fontsize=13, fontweight="bold", color=COLORS["primary"]
)
ax.set_ylabel("Jumlah Penumpang", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f} Jt"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=9)
ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

# ── Panel Bawah: Evaluasi Test (Aktual vs Prediksi) ─────────────────────────
ax2 = axes[1]
ax2.plot(test.index, test.values,
         color=COLORS["primary"], linewidth=2, marker="o", markersize=5,
         label="Aktual (Test)")
ax2.plot(pred_mean.index, pred_mean.values,
         color=COLORS["accent"], linewidth=2, marker="s", markersize=5,
         linestyle="--", label="Prediksi")
ax2.fill_between(pred_ci.index, pred_ci.iloc[:, 0], pred_ci.iloc[:, 1],
                 alpha=0.2, color=COLORS["accent"],
                 label="CI 95%")
ax2.set_title(f"Evaluasi 12 Bulan Test — Aktual vs Prediksi  "
              f"(MAPE: {mape:.2f}%, Akurasi: {100-mape:.2f}%)",
              fontsize=11, fontweight="bold", color=COLORS["primary"])
ax2.set_ylabel("Jumlah Penumpang", fontsize=10)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f} Jt"))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=9)
ax2.legend(fontsize=9, framealpha=0.9)

plt.tight_layout(pad=2.5)
plt.savefig(os.path.join(OUTPUT_DIR, "04_prediksi_utama.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✔  Plot Prediksi Utama disimpan → 04_prediksi_utama.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 11. PLOT CLOSE-UP PREDIKSI 12 BULAN KE DEPAN
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 6))

# 24 bulan historis terakhir sebagai konteks
context = ts[-24:]
ax.plot(context.index, context.values,
        color=COLORS["primary"], linewidth=2, marker="o", markersize=5,
        label="Data Historis (24 bln terakhir)")

ax.plot(future_mean.index, future_mean.values,
        color=COLORS["accent"], linewidth=2.5, marker="D",
        markersize=8, label="Prediksi", zorder=5)
ax.fill_between(future_mean.index,
                future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                color=COLORS["accent"], alpha=0.2,
                label="Interval Kepercayaan 95%")

# Label nilai prediksi
for idx, val in future_mean.items():
    ax.annotate(f"{val/1e6:.2f} Jt",
                xy=(idx, val),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=7.5, color=COLORS["accent"],
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=COLORS["accent"], lw=0.7))

ax.axvline(x=ts.index[-1], color="gray", linestyle=":", linewidth=1.5)
ax.text(ts.index[-1], ax.get_ylim()[0] * 1.02, "  ← Historis | Prediksi →",
        fontsize=9, color="gray")

ax.set_title(
    f"Prediksi 12 Bulan ke Depan — Penumpang Domestik Bandara UPG\n"
    f"SARIMA{order}×{seasonal_order}",
    fontsize=13, fontweight="bold", color=COLORS["primary"]
)
ax.set_ylabel("Jumlah Penumpang")
ax.set_xlabel("Periode")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.2f} Jt"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=9)
ax.legend(fontsize=10, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_prediksi_closeup.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✔  Plot Prediksi Close-Up disimpan → 05_prediksi_closeup.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 12. SIMPAN HASIL KE CSV & EXCEL
# ═══════════════════════════════════════════════════════════════════════════════

# ── Tabel Evaluasi Test ───────────────────────────────────────────────────────
df_eval = pd.DataFrame({
    "Periode":          test.index.strftime("%Y-%m"),
    "Aktual":           test.values.astype(int),
    "Prediksi":         pred_mean.values.astype(int),
    "CI_Bawah_95":      pred_ci.iloc[:, 0].values.astype(int),
    "CI_Atas_95":       pred_ci.iloc[:, 1].values.astype(int),
    "Error":            (test.values - pred_mean.values).astype(int),
    "APE (%)":          np.round(np.abs((test.values - pred_mean.values) / test.values) * 100, 2),
})

# ── Tabel Prediksi ke Depan ───────────────────────────────────────────────────
df_future = pd.DataFrame({
    "Periode":      future_mean.index.strftime("%Y-%m"),
    "Prediksi":     future_mean.values.astype(int),
    "CI_Bawah_95":  future_ci.iloc[:, 0].values.astype(int),
    "CI_Atas_95":   future_ci.iloc[:, 1].values.astype(int),
})

df_eval.to_csv(os.path.join(OUTPUT_DIR, "evaluasi_test.csv"), index=False)
df_future.to_csv(os.path.join(OUTPUT_DIR, "prediksi_kedepan.csv"), index=False)

# ── Excel dengan beberapa sheet ───────────────────────────────────────────────
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, "hasil_sarima_upg.xlsx"), engine="openpyxl") as writer:
    df_raw[["Periode", "Total_Penumpang", "Penumpang_Datang", "Penumpang_Berangkat"]]\
        .to_excel(writer, sheet_name="Data_Historis", index=False)
    df_eval.to_excel(writer, sheet_name="Evaluasi_Test", index=False)
    df_future.to_excel(writer, sheet_name="Prediksi_12_Bln", index=False)
    pd.DataFrame({
        "Parameter":   ["Order (p,d,q)", "Seasonal Order (P,D,Q,m)",
                        "AIC", "BIC", "MAPE Test (%)", "Akurasi (%)",
                        "MAE", "RMSE"],
        "Nilai": [str(order), str(seasonal_order),
                  round(result.aic, 2), round(result.bic, 2),
                  round(mape, 2), round(100 - mape, 2),
                  round(mae, 0), round(rmse, 0)],
    }).to_excel(writer, sheet_name="Ringkasan_Model", index=False)

print("✔  Hasil tersimpan → evaluasi_test.csv, prediksi_kedepan.csv, hasil_sarima_upg.xlsx")

# ═══════════════════════════════════════════════════════════════════════════════
# 13. RINGKASAN AKHIR
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  RINGKASAN HASIL PEMODELAN SARIMA")
print("=" * 70)
print(f"  Model          : SARIMA{order} × {seasonal_order}")
print(f"  AIC            : {result.aic:.2f}")
print(f"  BIC            : {result.bic:.2f}")
print(f"  MAE            : {mae:,.0f} penumpang")
print(f"  RMSE           : {rmse:,.0f} penumpang")
print(f"  MAPE Test      : {mape:.2f}%")
print(f"  Akurasi        : {100 - mape:.2f}%")
print()
print("  Prediksi 12 Bulan ke Depan:")
total_pred = 0
for idx, val in future_mean.items():
    lo = future_ci.iloc[future_index.get_loc(idx), 0]
    hi = future_ci.iloc[future_index.get_loc(idx), 1]
    print(f"    {idx.strftime('%B %Y'):<15} : {val:>10,.0f}  [{lo:>10,.0f} — {hi:>10,.0f}]")
    total_pred += val
print(f"\n  Total Prediksi : {total_pred:,.0f} penumpang")
print("=" * 70)
print("\n✅  Semua output tersimpan di folder output!")