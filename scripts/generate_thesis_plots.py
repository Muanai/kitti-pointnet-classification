"""
Skrip Pembuatan Visualisasi Skripsi Bab V (5.3 & 5.4)
Judul: Ketahanan (Robustness) Model PointNet terhadap Sparsitas Data dan Sparsitas Model
       pada Klasifikasi Objek 3D KITTI

Menghasilkan:
1. Grafik 5.1 (2 Panel): Tren Penurunan Metrik Evaluasi & Kesalahan Klasifikasi terhadap Sparsitas Data (D0-D3)
2. Grafik 5.1 (1 Panel): Tren Penurunan Macro F1 terhadap Sparsitas Data (D0-D3)
3. Grafik 5.2 (2 Panel): Pola Nonmonotonik Performa Klasifikasi terhadap Sparsitas Model (M0-M3)
4. Grafik 5.2 (1 Panel): Pola Nonmonotonik Macro F1 terhadap Sparsitas Model (M0-M3)
5. Grafik 5.3 (Bonus 2 Panel): Interaksi Faktor Data x Model & Heatmap 16 Kombinasi (C01-C16)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Konfigurasi Gaya Visualisasi Publikasi Akademik (Keterbacaan & Estetika Tinggi)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "grid.color": "#D9D9D9",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})

# Palet Warna Okabe-Ito / Akademik Kontras Tinggi (Ramah Cetak & Buta Warna)
PALETTE = {
    "macro_f1": "#1D4ED8",      # Royal Blue (Metrik Utama)
    "car": "#15803D",           # Forest Green (Kelas Mayoritas/Stabil)
    "pedestrian": "#D97706",    # Amber/Ochra (VRU - Pedestrian)
    "cyclist": "#DC2626",       # Crimson Red (VRU Rentan - Cyclist)
    "model_main": "#0F766E",    # Deep Teal (Kurva Sparsitas Model)
    "winning_zone": "#CCFBF1",  # Soft Teal Highlight (Zona Winning Ticket)
    "cliff_zone": "#FEE2E2",    # Soft Red Highlight (Zona Degradasi M3)
    "neutral_gray": "#6B7280",  # Slate Gray
}


def fmt_koma(val: float, decimals: int = 4) -> str:
    """Format angka desimal menggunakan koma sesuai standar Bahasa Indonesia."""
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_persen(val: float, decimals: int = 2) -> str:
    """Format persentase menggunakan koma sesuai standar Bahasa Indonesia."""
    return f"{val:.{decimals}f}%".replace(".", ",")


def load_clean_results(csv_path: Path) -> pd.DataFrame:
    """Memuat results.csv dan melakukan deduplikasi run_id menjadi 48 run unik."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["run_id"], keep="last").copy()
    assert len(df) == 48, f"Diharapkan 48 baris unik, ditemukan {len(df)}"

    # Konversi laju kesalahan klasifikasi silang antar-VRU ke persentase (%)
    df["err_ped_to_cyc_pct"] = df["r_ped_to_cyc"] * 100.0
    df["err_cyc_to_ped_pct"] = df["r_cyc_to_ped"] * 100.0

    # Urutan eksplisit faktor D0 -> D3 dan M0 -> M3
    data_order = [1024, 512, 256, 128]
    model_order = [0.0, 0.2, 0.5, 0.8]
    df["data_level_idx"] = df["num_points"].apply(lambda x: data_order.index(int(x)))
    df["model_level_idx"] = df["prune_ratio"].apply(lambda x: model_order.index(float(x)))
    df = df.sort_values(["data_level_idx", "model_level_idx", "seed"]).reset_index(drop=True)
    return df


def setup_axis_style(ax: plt.Axes, y_decimals: int = 2, is_percent: bool = False):
    """Merapikan garis sumbu, grid, dan pemformatan angka koma."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.75, zorder=0)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45, zorder=0)
    if is_percent:
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: fmt_persen(v, y_decimals))
        )
    else:
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: fmt_koma(v, y_decimals))
        )


# ===========================================================================
# GRAFIK 5.1 (2 PANEL): SPARSITAS DATA (D0 HINGGA D3)
# ===========================================================================
def plot_grafik_5_1_komprehensif(df: pd.DataFrame, out_dir: Path):
    """
    Membuat Grafik 5.1 versi 2 Panel berdampingan:
    Panel (a): Tren penurunan Macro F1 dan Recall per Kelas (Car, Pedestrian, Cyclist)
    Panel (b): Peningkatan Kesalahan Klasifikasi Silang VRU (Cyclist <-> Pedestrian)
    """
    grp = df.groupby("data_level_idx", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        recall_car_mean=("recall_car", "mean"),
        recall_ped_mean=("recall_pedestrian", "mean"),
        recall_ped_sd=("recall_pedestrian", "std"),
        recall_cyc_mean=("recall_cyclist", "mean"),
        recall_cyc_sd=("recall_cyclist", "std"),
        err_c2p_mean=("err_cyc_to_ped_pct", "mean"),
        err_c2p_sd=("err_cyc_to_ped_pct", "std"),
        err_p2c_mean=("err_ped_to_cyc_pct", "mean"),
        err_p2c_sd=("err_ped_to_cyc_pct", "std"),
    )

    x = np.arange(4)
    x_labels = [
        "D0 (100%)\n[Rerata 239,7 ttk]",
        "D1 (50%)\n[Rerata 120,7 ttk]",
        "D2 (25%)\n[Rerata 63,4 ttk]",
        "D3 (12,5%)\n[Rerata 36,1 ttk]",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.suptitle(
        "Grafik 5.1 Tren Penurunan Metrik Evaluasi terhadap Sparsitas Data (D0 hingga D3)",
        y=1.02,
        fontsize=13.5,
        fontweight="bold",
    )

    # --- PANEL (a): Macro F1 & Per-Class Recall ---
    ax1.plot(
        x, grp["recall_car_mean"],
        marker="s", markersize=7, linewidth=2.0, linestyle=":",
        color=PALETTE["car"], label="Recall Car", zorder=3
    )
    ax1.plot(
        x, grp["recall_ped_mean"],
        marker="^", markersize=7.5, linewidth=2.2, linestyle="--",
        color=PALETTE["pedestrian"], label="Recall Pedestrian (VRU)", zorder=3
    )
    ax1.errorbar(
        x, grp["macro_f1_mean"], yerr=grp["macro_f1_sd"] / np.sqrt(12),
        marker="o", markersize=8.5, linewidth=2.8, capsize=4,
        color=PALETTE["macro_f1"], label="Macro F1 (Metrik Utama)", zorder=5
    )
    ax1.errorbar(
        x, grp["recall_cyc_mean"], yerr=grp["recall_cyc_sd"] / np.sqrt(12),
        marker="D", markersize=7.5, linewidth=2.5, capsize=4,
        color=PALETTE["cyclist"], label="Recall Cyclist (VRU)", zorder=4
    )

    # Anotasi nilai untuk Macro F1 (ditempatkan bersih di bawah cap error bar bawah)
    f1_se = grp["macro_f1_sd"] / np.sqrt(12)
    cyc_se = grp["recall_cyc_sd"] / np.sqrt(12)
    for i in range(4):
        f1_v = grp.loc[i, "macro_f1_mean"]
        ax1.annotate(
            fmt_koma(f1_v, 4),
            xy=(x[i], f1_v - f1_se.iloc[i]),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center", va="top",
            fontsize=8.8, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.98),
            zorder=10,
        )
        # Anotasi nilai untuk Recall Cyclist: ditempatkan di ATAS cap error bar atas agar tidak tabrakan dengan legenda
        cyc_v = grp.loc[i, "recall_cyc_mean"]
        ax1.annotate(
            fmt_koma(cyc_v, 4),
            xy=(x[i], cyc_v + cyc_se.iloc[i]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.98),
            zorder=10,
        )

    # Anotasi ujung awal dan akhir untuk Car & Pedestrian
    for i in [0, 3]:
        car_v = grp.loc[i, "recall_car_mean"]
        ped_v = grp.loc[i, "recall_ped_mean"]
        ax1.annotate(
            fmt_koma(car_v, 4), (x[i], car_v),
            textcoords="offset points", xytext=(0, 7),
            ha="center", fontsize=8.3, color=PALETTE["car"], fontweight="semibold", zorder=10
        )
        ax1.annotate(
            fmt_koma(ped_v, 4), (x[i], ped_v),
            textcoords="offset points", xytext=(0, 7),
            ha="center", fontsize=8.3, color="#B45309", fontweight="semibold", zorder=10
        )

    ax1.set_title("(a) Performa Klasifikasi (Macro F1 & Recall)", pad=12)
    ax1.set_xlabel("Tingkatan Sparsitas Data Input (Farthest Point Sampling)", labelpad=8)
    ax1.set_ylabel("Skor Evaluasi", labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0.830, 1.018)
    setup_axis_style(ax1, y_decimals=2, is_percent=False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    # --- PANEL (b): Kesalahan Klasifikasi Silang VRU ---
    c2p_se = grp["err_c2p_sd"] / np.sqrt(12)
    p2c_se = grp["err_p2c_sd"] / np.sqrt(12)

    ax2.errorbar(
        x, grp["err_c2p_mean"], yerr=c2p_se,
        marker="D", markersize=8, linewidth=2.6, capsize=4,
        color=PALETTE["cyclist"],
        label=r"Cyclist $\rightarrow$ Pedestrian ($R_{C\rightarrow P}$)",
        zorder=4
    )
    ax2.errorbar(
        x, grp["err_p2c_mean"], yerr=p2c_se,
        marker="^", markersize=7.5, linewidth=2.3, linestyle="--", capsize=4,
        color=PALETTE["pedestrian"],
        label=r"Pedestrian $\rightarrow$ Cyclist ($R_{P\rightarrow C}$)",
        zorder=3
    )

    for i in range(4):
        c2p_v = grp.loc[i, "err_c2p_mean"]
        p2c_v = grp.loc[i, "err_p2c_mean"]
        # Ditempatkan di ATAS cap error bar atas agar garis error bar tidak menembus kotak teks
        ax2.annotate(
            fmt_persen(c2p_v, 2),
            xy=(x[i], c2p_v + c2p_se.iloc[i]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.98),
            zorder=10,
        )
        # Ditempatkan di BAWAH cap error bar bawah untuk P->C
        ax2.annotate(
            fmt_persen(p2c_v, 2),
            xy=(x[i], p2c_v - p2c_se.iloc[i]),
            xytext=(0, -6),
            textcoords="offset points",
            ha="center", va="top",
            fontsize=8.5, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFBEB", edgecolor="#FDE68A", alpha=0.98),
            zorder=10,
        )

    ax2.set_title("(b) Laju Kesalahan Klasifikasi Silang VRU", pad=12)
    ax2.set_xlabel("Tingkatan Sparsitas Data Input (Farthest Point Sampling)", labelpad=8)
    ax2.set_ylabel("Proporsi Kesalahan Klasifikasi (%)", labelpad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(0.5, 17.8)
    setup_axis_style(ax2, y_decimals=0, is_percent=True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    fig.tight_layout()
    fig.savefig(out_dir / "grafik_5_1_sparsitas_data.png")
    fig.savefig(out_dir / "grafik_5_1_sparsitas_data.pdf")
    plt.close(fig)
    print("[PlotGenerator] Selesai membuat: grafik_5_1_sparsitas_data.(png/pdf)")


# ===========================================================================
# GRAFIK 5.1 (1 PANEL FOKUS): TREN PENURUNAN MACRO F1 (D0 HINGGA D3)
# ===========================================================================
def plot_grafik_5_1_single(df: pd.DataFrame, out_dir: Path):
    """
    Membuat Grafik 5.1 versi 1 Panel (Fokus pada Macro F1 dengan pita Simpangan Baku & SE)
    untuk opsi tampilan satu kolom besar di Microsoft Word.
    """
    grp = df.groupby("data_level_idx", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
    )
    x = np.arange(4)
    x_labels = [
        "D0: 100% Titik\n(Rerata 239,7 ttk)",
        "D1: 50% Titik\n(Rerata 120,7 ttk)",
        "D2: 25% Titik\n(Rerata 63,4 ttk)",
        "D3: 12,5% Titik\n(Rerata 36,1 ttk)",
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    f1_mean = grp["macro_f1_mean"].to_numpy()
    f1_sd = grp["macro_f1_sd"].to_numpy()
    f1_se = f1_sd / np.sqrt(12)

    # Pita +-1 SD untuk memperlihatkan sebaran antar-kondisi model
    ax.fill_between(
        x, f1_mean - f1_sd, f1_mean + f1_sd,
        color="#DBEAFE", alpha=0.55, label=r"Rentang $\pm 1$ Simpangan Baku ($n=12$)", zorder=1
    )
    ax.errorbar(
        x, f1_mean, yerr=f1_se,
        marker="o", markersize=9, linewidth=3.0, capsize=5,
        color=PALETTE["macro_f1"], label=r"Rata-rata Macro F1 ($\pm 1\text{ SE}$)", zorder=4
    )

    # Garis referensi horizontal D0 baseline
    ax.axhline(
        f1_mean[0], color=PALETTE["neutral_gray"], linestyle="--", linewidth=1.1,
        alpha=0.7, label=f"Baseline D0 ({fmt_koma(f1_mean[0], 4)})", zorder=2
    )

    for i in range(4):
        delta = f1_mean[i] - f1_mean[0]
        delta_str = "Baseline" if i == 0 else f"{fmt_koma(delta, 4)}"
        label_txt = f"{fmt_koma(f1_mean[i], 4)}\n({delta_str})" if i > 0 else f"{fmt_koma(f1_mean[i], 4)}\n(Baseline)"
        # Jangkar tepat di atas ujung atas error bar (f1_mean + f1_se) agar tidak tertembus garis SE
        ax.annotate(
            label_txt,
            xy=(x[i], f1_mean[i] + f1_se[i]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#3B82F6", linewidth=1.2, alpha=1.0),
            zorder=10,
        )

    ax.set_title(
        "Grafik 5.1 Tren Penurunan Macro F1 terhadap Sparsitas Data (D0 hingga D3)",
        pad=14, fontsize=12.8, fontweight="bold"
    )
    ax.set_xlabel("Tingkatan Sparsitas Data Input (Farthest Point Sampling)", labelpad=10)
    ax.set_ylabel("Macro F1-Score", labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0.926, 0.973)
    setup_axis_style(ax, y_decimals=3, is_percent=False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    fig.tight_layout()
    fig.savefig(out_dir / "grafik_5_1_macro_f1_single.png")
    fig.savefig(out_dir / "grafik_5_1_macro_f1_single.pdf")
    plt.close(fig)
    print("[PlotGenerator] Selesai membuat: grafik_5_1_macro_f1_single.(png/pdf)")


# ===========================================================================
# GRAFIK 5.2 (2 PANEL): SPARSITAS MODEL (M0 HINGGA M3)
# ===========================================================================
def plot_grafik_5_2_komprehensif(df: pd.DataFrame, out_dir: Path):
    """
    Membuat Grafik 5.2 versi 2 Panel berdampingan:
    Panel (a): Pola Nonmonotonik Macro F1 (Peningkatan M0->M2 & Penurunan Tajam M3)
    Panel (b): Respons Recall Kelas VRU dan Laju Salah Klasifikasi Cyclist->Pedestrian
    """
    grp = df.groupby("model_level_idx", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        recall_car_mean=("recall_car", "mean"),
        recall_ped_mean=("recall_pedestrian", "mean"),
        recall_cyc_mean=("recall_cyclist", "mean"),
        err_c2p_mean=("err_cyc_to_ped_pct", "mean"),
    )

    x = np.arange(4)
    # Label ringkas & rapi agar tidak saling bersentuhan secara horizontal
    x_labels = [
        "M0 (100% Aktif)\n[795.584 bobot]",
        "M1 (80% Aktif)\n[636.467 bobot]",
        "M2 (50% Aktif)\n[397.792 bobot]",
        "M3 (20% Aktif)\n[159.117 bobot]",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.suptitle(
        "Grafik 5.2 Pola Nonmonotonik Performa Klasifikasi terhadap Sparsitas Model (M0 hingga M3)",
        y=1.02,
        fontsize=13.5,
        fontweight="bold",
    )

    f1_mean = grp["macro_f1_mean"].to_numpy()
    f1_sd = grp["macro_f1_sd"].to_numpy()
    f1_se = f1_sd / np.sqrt(12)

    # --- PANEL (a): Pola Nonmonotonik Macro F1 ---
    ax1.axvspan(-0.25, 2.30, color=PALETTE["winning_zone"], alpha=0.35, zorder=0,
                label="Zona Winning Ticket (Setara/Melebihi Dense)")
    ax1.axhline(f1_mean[0], color=PALETTE["neutral_gray"], linestyle="--", linewidth=1.2,
                alpha=0.8, label=f"Baseline Dense M0 ({fmt_koma(f1_mean[0], 4)})", zorder=2)

    ax1.errorbar(
        x, f1_mean, yerr=f1_se,
        marker="o", markersize=9, linewidth=2.8, capsize=4.5,
        color=PALETTE["model_main"], label=r"Rata-rata Macro F1 ($\pm 1\text{ SE}, n=12$)", zorder=4
    )
    # Sorot titik puncak M2 dan titik jatuh M3
    ax1.plot(x[2], f1_mean[2], marker="o", markersize=10.5, color="#047857", zorder=6)
    ax1.plot(x[3], f1_mean[3], marker="o", markersize=10.5, color=PALETTE["cyclist"], zorder=6)

    for i in range(4):
        val_str = fmt_koma(f1_mean[i], 4)
        if i == 2:
            txt = f"{val_str} [Puncak]"
            box_fc, box_ec, txt_c = "#ECFDF5", "#059669", "#065F46"
            anchor_y = f1_mean[i] + f1_se[i]
            offset_y, va_align = 7, "bottom"
        elif i == 3:
            txt = f"{val_str} [Titik Kritis]"
            box_fc, box_ec, txt_c = "#FEF2F2", "#DC2626", "#991B1B"
            anchor_y = f1_mean[i] - f1_se[i]
            offset_y, va_align = -7, "top"
        else:
            txt = val_str
            box_fc, box_ec, txt_c = "#F0FDFA", "#5EEAD4", "#115E59"
            anchor_y = f1_mean[i] - f1_se[i]
            offset_y, va_align = -7, "top"

        ax1.annotate(
            txt,
            xy=(x[i], anchor_y),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center", va=va_align,
            fontsize=8.8, fontweight="bold", color=txt_c,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=box_fc, edgecolor=box_ec, linewidth=1.1, alpha=1.0),
            zorder=10,
        )

    ax1.set_title("(a) Pola Nonmonotonik Macro F1 (M0 hingga M3)", pad=12)
    ax1.set_xlabel("Tingkatan Kapasitas Parameter Model (Iterative Magnitude Pruning)", labelpad=8)
    ax1.set_ylabel("Macro F1-Score", labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_ylim(0.927, 0.961)
    setup_axis_style(ax1, y_decimals=3, is_percent=False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    # --- PANEL (b): Recall VRU vs Kesalahan Klasifikasi Cyclist->Pedestrian ---
    ax2_twin = ax2.twinx()

    l1 = ax2.plot(
        x, grp["recall_ped_mean"] * 100.0,
        marker="^", markersize=7.5, linewidth=2.2, linestyle="--",
        color=PALETTE["pedestrian"], label="Recall Pedestrian (%) [Sumbu Kiri]", zorder=3
    )
    l2 = ax2.plot(
        x, grp["recall_cyc_mean"] * 100.0,
        marker="D", markersize=8, linewidth=2.6,
        color=PALETTE["macro_f1"], label="Recall Cyclist (%) [Sumbu Kiri]", zorder=4
    )
    l3 = ax2_twin.plot(
        x, grp["err_c2p_mean"],
        marker="s", markersize=7.5, linewidth=2.4, linestyle="-.",
        color=PALETTE["cyclist"], label=r"Salah Klasifikasi $R_{C\rightarrow P}$ (%) [Sumbu Kanan]", zorder=5
    )

    for i in range(4):
        cyc_pct = grp.loc[i, "recall_cyc_mean"] * 100.0
        err_pct = grp.loc[i, "err_c2p_mean"]
        # Untuk i=0..2, Recall Cyclist di atas titik, Salah Klasifikasi di bawah titik
        ax2.annotate(
            fmt_persen(cyc_pct, 2),
            xy=(x[i], cyc_pct),
            xytext=(0, 8 if i < 3 else -15),
            textcoords="offset points",
            ha="center", va="bottom" if i < 3 else "top",
            fontsize=8.5, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.98),
            zorder=10,
        )
        ax2_twin.annotate(
            fmt_persen(err_pct, 2),
            xy=(x[i], err_pct),
            xytext=(0, -14 if i < 3 else 8),
            textcoords="offset points",
            ha="center", va="top" if i < 3 else "bottom",
            fontsize=8.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.98),
            zorder=10,
        )

    ax2.set_title("(b) Respons Recall VRU & Salah Klasifikasi Silang", pad=12)
    ax2.set_xlabel("Tingkatan Kapasitas Parameter Model (Iterative Magnitude Pruning)", labelpad=8)
    ax2.set_ylabel("Recall Kelas VRU (%)", color="#1E3A8A", labelpad=8)
    ax2_twin.set_ylabel(r"Salah Klasifikasi $R_{C\rightarrow P}$ (%)", color="#991B1B", labelpad=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlim(-0.35, 3.35)
    ax2.set_ylim(81.5, 99.0)
    ax2_twin.set_ylim(7.0, 18.2)

    setup_axis_style(ax2, y_decimals=0, is_percent=True)
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_persen(v, 0)))

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    fig.tight_layout()
    fig.savefig(out_dir / "grafik_5_2_sparsitas_model.png")
    fig.savefig(out_dir / "grafik_5_2_sparsitas_model.pdf")
    plt.close(fig)
    print("[PlotGenerator] Selesai membuat: grafik_5_2_sparsitas_model.(png/pdf)")


# ===========================================================================
# GRAFIK 5.2 (1 PANEL FOKUS): POLA NONMONOTONIK MACRO F1 (M0 HINGGA M3)
# ===========================================================================
def plot_grafik_5_2_single(df: pd.DataFrame, out_dir: Path):
    """
    Membuat Grafik 5.2 versi 1 Panel (Fokus pada pola nonmonotonik Macro F1 terhadap M0-M3)
    untuk opsi tampilan satu kolom besar di Microsoft Word.
    """
    grp = df.groupby("model_level_idx", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
    )
    x = np.arange(4)
    x_labels = [
        "M0: 100% Aktif\n(Dense: 795.584 bobot)",
        "M1: 80% Aktif\n(Prune 20%: 636.467 bobot)",
        "M2: 50% Aktif\n(Prune 50%: 397.792 bobot)",
        "M3: 20% Aktif\n(Prune 80%: 159.117 bobot)",
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    f1_mean = grp["macro_f1_mean"].to_numpy()
    f1_sd = grp["macro_f1_sd"].to_numpy()
    f1_se = f1_sd / np.sqrt(12)

    ax.axvspan(-0.25, 2.25, color=PALETTE["winning_zone"], alpha=0.35, zorder=0,
               label="Zona Sub-Jaringan Efektif (M0–M2 Tidak Berbeda Signifikan, p > 0,58)")
    ax.fill_between(
        x, f1_mean - f1_sd, f1_mean + f1_sd,
        color="#CCFBF1", alpha=0.55, label=r"Rentang $\pm 1$ Simpangan Baku ($n=12$)", zorder=1
    )
    ax.axhline(
        f1_mean[0], color=PALETTE["neutral_gray"], linestyle="--", linewidth=1.2,
        alpha=0.8, label=f"Baseline Dense M0 ({fmt_koma(f1_mean[0], 4)})", zorder=2
    )
    ax.errorbar(
        x, f1_mean, yerr=f1_se,
        marker="o", markersize=9.5, linewidth=3.0, capsize=5,
        color=PALETTE["model_main"], label=r"Rata-rata Macro F1 ($\pm 1\text{ SE}$)", zorder=4
    )
    ax.plot(x[2], f1_mean[2], marker="o", markersize=11, color="#047857", zorder=6)
    ax.plot(x[3], f1_mean[3], marker="o", markersize=11, color=PALETTE["cyclist"], zorder=6)

    for i in range(4):
        delta = f1_mean[i] - f1_mean[0]
        if i == 0:
            sub = "Baseline"
            fc, ec, tc = "white", "#0F766E", "#115E59"
            anchor_y = f1_mean[i] - f1_se[i]
            offset_y, va_align = -7, "top"
        elif i == 1:
            sub = f"+{fmt_koma(delta, 4)}"
            fc, ec, tc = "white", "#0F766E", "#115E59"
            anchor_y = f1_mean[i] - f1_se[i]
            offset_y, va_align = -7, "top"
        elif i == 2:
            sub = f"+{fmt_koma(delta, 4)} | Puncak"
            fc, ec, tc = "#ECFDF5", "#059669", "#065F46"
            anchor_y = f1_mean[i] + f1_se[i]
            offset_y, va_align = 7, "bottom"
        else:
            sub = f"{fmt_koma(delta, 4)} | Titik Kritis"
            fc, ec, tc = "#FEF2F2", "#DC2626", "#991B1B"
            anchor_y = f1_mean[i] + f1_se[i]
            offset_y, va_align = 7, "bottom"

        ax.annotate(
            f"{fmt_koma(f1_mean[i], 4)}\n({sub})",
            xy=(x[i], anchor_y),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center", va=va_align,
            fontsize=9.0, fontweight="bold", color=tc,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=fc, edgecolor=ec, linewidth=1.2, alpha=1.0),
            zorder=10,
        )

    ax.set_title(
        "Grafik 5.2 Pola Nonmonotonik Performa Klasifikasi terhadap Sparsitas Model (M0 hingga M3)",
        pad=14, fontsize=12.5, fontweight="bold"
    )
    ax.set_xlabel("Tingkatan Kapasitas Parameter Model (Iterative Magnitude Pruning)", labelpad=10)
    ax.set_ylabel("Macro F1-Score", labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.32, 3.32)
    ax.set_ylim(0.922, 0.966)
    setup_axis_style(ax, y_decimals=3, is_percent=False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    fig.tight_layout()
    fig.savefig(out_dir / "grafik_5_2_macro_f1_single.png")
    fig.savefig(out_dir / "grafik_5_2_macro_f1_single.pdf")
    plt.close(fig)
    print("[PlotGenerator] Selesai membuat: grafik_5_2_macro_f1_single.(png/pdf)")


# ===========================================================================
# GRAFIK 5.3 (BONUS): INTERAKSI DATA x MODEL & HEATMAP 16 KOMBINASI
# ===========================================================================
def plot_grafik_5_3_interaksi(df: pd.DataFrame, out_dir: Path):
    """
    Membuat Grafik 5.3 untuk Subbab 5.3.3 & 5.4:
    Panel (a): Interaction Plot (Sparsitas Model pada sumbu X, garis terpisah untuk D0-D3)
    Panel (b): Heatmap Matriks 4x4 (16 Kombinasi C01-C16) beserta rata-rata & SD
    """
    cell = df.groupby(["data_level_idx", "model_level_idx"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.suptitle(
        "Grafik 5.3 Hasil Kombinasi dan Interaksi Sparsitas Data × Sparsitas Model (16 Kondisi)",
        y=1.02,
        fontsize=13.5,
        fontweight="bold",
    )

    x = np.arange(4)
    m_labels = ["M0\n(100% Aktif)", "M1\n(80% Aktif)", "M2\n(50% Aktif)", "M3\n(20% Aktif)"]
    d_Configs = [
        (0, "D0 (100% Titik)", "#1D4ED8", "o", "-"),
        (1, "D1 (50% Titik)", "#059669", "s", "--"),
        (2, "D2 (25% Titik)", "#D97706", "^", "-."),
        (3, "D3 (12,5% Titik)", "#DC2626", "D", ":"),
    ]

    for d_idx, d_label, col, mk, ls in d_Configs:
        sub = cell[cell["data_level_idx"] == d_idx].sort_values("model_level_idx")
        means = sub["macro_f1_mean"].to_numpy()
        ses = sub["macro_f1_sd"].to_numpy() / np.sqrt(3)
        ax1.errorbar(
            x, means, yerr=ses,
            marker=mk, markersize=7.5, linewidth=2.3, linestyle=ls, capsize=3.5,
            color=col, label=d_label, zorder=4 - d_idx * 0.2
        )

    # Anotasi bersih hanya pada dua titik ekstrem (C03 tertinggi & C16 terendah) agar garis paralel tidak tertutup teks
    c03_sub = cell[(cell["data_level_idx"] == 0) & (cell["model_level_idx"] == 2)].iloc[0]
    c16_sub = cell[(cell["data_level_idx"] == 3) & (cell["model_level_idx"] == 3)].iloc[0]
    c03_se = c03_sub["macro_f1_sd"] / np.sqrt(3)
    c16_se = c16_sub["macro_f1_sd"] / np.sqrt(3)

    ax1.annotate(
        f"Tertinggi C03 (D0-M2)\n{fmt_koma(c03_sub['macro_f1_mean'], 4)}",
        xy=(2, c03_sub["macro_f1_mean"] + c03_se),
        xytext=(-15, 8),
        textcoords="offset points",
        ha="center", va="bottom",
        fontsize=8.5, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.98),
        zorder=10,
    )
    ax1.annotate(
        f"Terendah C16 (D3-M3)\n{fmt_koma(c16_sub['macro_f1_mean'], 4)}",
        xy=(3, c16_sub["macro_f1_mean"] - c16_se),
        xytext=(-28, -6),
        textcoords="offset points",
        ha="center", va="top",
        fontsize=8.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.98),
        zorder=10,
    )

    ax1.set_title("(a) Profil Interaksi Data × Model (Uji Paralelisme ANOVA)", pad=12)
    ax1.set_xlabel("Tingkatan Sparsitas Model (Kapasitas Bobot Aktif)", labelpad=8)
    ax1.set_ylabel("Macro F1-Score", labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels)
    ax1.set_xlim(-0.3, 3.3)
    ax1.set_ylim(0.919, 0.968)
    setup_axis_style(ax1, y_decimals=3, is_percent=False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", title="Tingkatan Sparsitas Data", framealpha=0.96)

    # --- PANEL (b): Heatmap Matriks 4x4 ---
    pivot_mean = cell.pivot(index="data_level_idx", columns="model_level_idx", values="macro_f1_mean").to_numpy()
    pivot_sd = cell.pivot(index="data_level_idx", columns="model_level_idx", values="macro_f1_sd").to_numpy()

    im = ax2.imshow(pivot_mean, cmap="YlGnBu", aspect="auto", vmin=0.925, vmax=0.962)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_koma(v, 3)))
    cbar.set_label("Macro F1-Score", fontweight="bold", labelpad=8)

    d_short = ["D0\n(100%)", "D1\n(50%)", "D2\n(25%)", "D3\n(12,5%)"]
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(m_labels)
    ax2.set_yticks(np.arange(4))
    ax2.set_yticklabels(d_short)
    ax2.set_title("(b) Matriks Performa 16 Kombinasi (Macro F1 ± SD)", pad=12)
    ax2.set_xlabel("Tingkatan Sparsitas Model", labelpad=8)
    ax2.set_ylabel("Tingkatan Sparsitas Data", labelpad=8)

    for i in range(4):
        for j in range(4):
            c_idx = i * 4 + j + 1
            m_val = pivot_mean[i, j]
            s_val = pivot_sd[i, j]
            text_color = "white" if m_val > 0.948 else "#111827"
            cell_txt = f"C{c_idx:02d}\n{fmt_koma(m_val, 4)}\n(±{fmt_koma(s_val, 4)})"
            ax2.text(
                j, i, cell_txt,
                ha="center", va="center",
                color=text_color, fontsize=8.8, fontweight="bold"
            )

    fig.tight_layout()
    fig.savefig(out_dir / "grafik_5_3_kombinasi_interaksi.png")
    fig.savefig(out_dir / "grafik_5_3_kombinasi_interaksi.pdf")
    plt.close(fig)
    print("[PlotGenerator] Selesai membuat: grafik_5_3_kombinasi_interaksi.(png/pdf)")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    csv_path = repo_root / "outputs" / "results.csv"
    out_dir = repo_root / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_results(csv_path)
    print(f"[PlotGenerator] Berhasil memuat {len(df)} run unik dari outputs/results.csv.")

    plot_grafik_5_1_komprehensif(df, out_dir)
    plot_grafik_5_1_single(df, out_dir)
    plot_grafik_5_2_komprehensif(df, out_dir)
    plot_grafik_5_2_single(df, out_dir)
    plot_grafik_5_3_interaksi(df, out_dir)

    print(f"\n[PlotGenerator] Seluruh visualisasi berhasil disimpan di: {out_dir}")


if __name__ == "__main__":
    main()
