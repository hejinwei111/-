from __future__ import annotations


import os
import matplotlib
from matplotlib import font_manager

# 注册字体
FONT_PATH = r'C:\Windows\Fonts\msyh.ttc'
if os.path.exists(FONT_PATH):
    try:
        font_manager.fontManager.addfont(FONT_PATH)
        print(f'[字体注册] 成功注册: {FONT_PATH}')
    except Exception as e:
        print(f'[字体注册错误] {FONT_PATH}: {e}')
else:
    print(f'[字体注册] 字体文件不存在: {FONT_PATH}')

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
import numpy as np
import pandas as pd


import math

sns.set_theme(
    style="whitegrid",
    context="notebook",
    rc={
        "axes.edgecolor": "0.85",
        "grid.color": "0.9",
        "grid.linestyle": "--",
        "axes.linewidth": 0.8,
    },
)

# ✅ 在所有 seaborn 设置之后强制设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
print('font:', plt.rcParams['font.sans-serif'])

# ==============================
# 中文显示配置
# ==============================

FEATURE_CN = {
    "Length": "船长",
    "Breadth": "船宽",
    "Depth": "吃水深度",
    "Deadweight": "载重吨",
    "GrossTonnage": "总吨",
    "NetTonnage": "净吨",
}

TARGET_CN = "等泊时长（小时）"


def shorten_bin_label(label: str, digits: int = 1) -> str:
    """
    把 (1234.567, 3456.789] → 1234.6~3456.8
    """
    import re

    nums = re.findall(r"-?\d+\.?\d*", label)
    if len(nums) == 2:
        a, b = map(float, nums)
        return f"{round(a, digits)}~{round(b, digits)}"
    return label




def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 统一列名：去空格、空格变下划线、去掉特殊空白字符
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace("\u3000", " ", regex=False)  # 全角空格 -> 半角
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)     # 所有空白 -> _
        .str.replace(r"_+", "_", regex=True)      # 多个 _ 合并
    )
    return df


# ========== 你要分析的列 ==========
TARGET = "wait_time_hour"
FEATURES = ["Length", "Breadth", "Depth", "Deadweight", "GrossTonnage", "NetTonnage"]
ALL_COLS = [TARGET] + FEATURES




def set_style() -> None:
    """让图更不单调：统一主题 + 字体 + 网格 + 分辨率。"""
    sns.set_theme(style="whitegrid", context="talk")
    # ✅ 在 seaborn 设置之后强制设置中文字体
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["axes.titlepad"] = 12
    plt.rcParams["axes.labelpad"] = 8


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """把目标列强制转成数值，非法变 NaN。"""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def robust_clip(s: pd.Series, lower_q=0.01, upper_q=0.99) -> pd.Series:
    """可选：为了画图更舒服，剪裁极端值（不改变原数据文件）。"""
    s2 = s.copy()
    lo, hi = s2.quantile(lower_q), s2.quantile(upper_q)
    return s2.clip(lo, hi)


def savefig(fig, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_univariate_boxplots(df: pd.DataFrame, outdir: Path) -> None:
    """7 个变量各画一张箱线图。"""
    # ✅ 确保中文字体设置
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    for col in ALL_COLS:
        if col not in df.columns:
            print(f"⚠ 跳过（找不到列）：{col}")
            continue

        data = df[col].dropna()
        if data.empty:
            print(f"⚠ 跳过（全为空）：{col}")
            continue

        # 让极端值不至于把箱体压扁（只用于画图）
        data_plot = robust_clip(data)

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        sns.boxplot(
            x=data_plot,
            ax=ax,
            width=0.45,
            fliersize=2.5,
            whis=1.5,
        )
        sns.stripplot(
            x=data_plot.sample(min(len(data_plot), 800), random_state=42),
            ax=ax,
            size=2,
            alpha=0.25,
            jitter=0.25,
        )
        ax.set_title(f"Boxplot: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("")

        # 统计信息写在角落（更像报告）
        ax.text(
            0.99,
            0.95,
            f"n={len(data):,}\nmedian={np.nanmedian(data):.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9),
        )

        savefig(fig, outdir / f"box_{col}.png")


def bin_series(s: pd.Series, bins: int = 6) -> pd.Series:
    """
    用分位数分箱（每箱样本量更均衡）。
    出现重复分位点时，duplicates='drop' 会自动减少箱数。
    """
    s2 = s.dropna()
    if s2.empty:
        return pd.Series([np.nan] * len(s), index=s.index)

    binned = pd.qcut(s, q=bins, duplicates="drop")
    # 美化标签：把区间转成更短的字符串
    return binned.astype(str)


# 依赖你已有的函数/全局变量
# TARGET: str
# FEATURES: list[str]
# bin_series(series, bins=int) -> pd.Series  # 返回类别bin（最好是pd.Categorical）
# robust_clip(series, q_low, q_high) -> pd.Series
# savefig(fig, path: Path) -> None

def plot_binned_boxplots(
    df: pd.DataFrame,
    outdir: Path,
    bins: int = 6,
    ncols: int = 3,
    max_strip: int = 1200,
    clip_q: tuple[float, float] = (0.01, 0.99),
    figsize_per_ax: tuple[float, float] = (4.4, 3.2),
) -> None:
    """
    把 wait_time_hour(TARGET) vs 多个 feature 的“分箱箱线图”放到同一张图中。
    - 每个 feature 一个子图：x=分箱(bin), y=TARGET(clip后)
    - x 的 bin 顺序按每箱 y 的 median 从小到大排序，便于观察单调性
    - 美化外观：whitegrid、去上右边框、箱线/中位线更清晰、散点透明
    """

    if TARGET not in df.columns:
        raise KeyError(f"缺少目标列：{TARGET}")

    outdir.mkdir(parents=True, exist_ok=True)

    # 只画实际存在的 feature
    feats = [f for f in FEATURES if f in df.columns]
    if not feats:
        print("⚠️ 没有可用特征列（FEATURES 在 df 中都不存在）")
        return

    # seaborn主题（更干净）
    sns.set_theme(style="whitegrid", context="notebook")
    # ✅ 在 seaborn 设置之后强制设置中文字体
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    n = len(feats)
    ncols = max(1, int(ncols))
    nrows = math.ceil(n / ncols)

    fig_w = figsize_per_ax[0] * ncols * 1.3  # 增加宽度30%
    fig_h = figsize_per_ax[1] * nrows * 1.6  # 增加高度60%，给标题和标签更多空间
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h), squeeze=False)

    # 间距控制：极大增加间距彻底避免文字重叠（删除主标题后可以给子图更多顶部空间）
    fig.subplots_adjust(left=0.12, right=0.95, top=0.96, bottom=0.25, wspace=0.60, hspace=0.70)
    # 删除主标题避免与子图标题重叠
    # fig.suptitle(
    #     f"等泊时长与船舶特征关系（分位数分箱，bins={bins}）",
    #     fontsize=16,
    #     fontweight="bold",
    #     y=0.98,
    # )


    # 统一箱线图样式（更“干净”）
    box_kws = dict(
    width=0.6,
    showfliers=False,
    whis=1.5,
    linewidth=0.9,
    boxprops=dict(linewidth=0.9, alpha=0.85),
    whiskerprops=dict(linewidth=0.9),
    capprops=dict(linewidth=0.9),
    medianprops=dict(linewidth=1.4),
)


    for i, feat in enumerate(feats):
        r, c = divmod(i, ncols)
        ax = axes[r][c]

        tmp = df[[TARGET, feat]].copy()
        tmp = tmp.dropna(subset=[TARGET, feat])
        if tmp.empty:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{feat}\n(no valid data)", ha="center", va="center")
            continue

        # 分箱（横轴）
        tmp["bin"] = bin_series(tmp[feat], bins=bins)
        tmp = tmp.dropna(subset=["bin"])
        if tmp.empty:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{feat}\n(no bins)", ha="center", va="center")
            continue

        # y 轻微裁剪（只用于画图，避免极端值撑爆坐标）
        ql, qh = clip_q
        tmp["_y"] = robust_clip(tmp[TARGET], ql, qh)

        # x轴类别顺序：按每箱 y 的 median 排序
        order = (
            tmp.groupby("bin")["_y"]
            .median()
            .sort_values()
            .index
            .tolist()
        )

        # 画箱线图（修复 FutureWarning：使用 hue 参数）
        sns.boxplot(
        data=tmp,
        x="bin",
        y="_y",
        hue="bin",
        dodge=False,
        legend=False,
        order=order,
        ax=ax,
        palette="crest",
        **box_kws,
        )



        # 叠加散点（采样避免太密）
        plot_tmp = tmp
        if len(tmp) > max_strip:
            plot_tmp = tmp.sample(max_strip, random_state=42)

        sns.stripplot(
        data=plot_tmp,
        x="bin",
        y="_y",
        order=order,
        ax=ax,
        size=2,
        alpha=0.18,
        jitter=0.25,
        linewidth=0,
        color="#F4A261",
        )


        # 标题与标签（极大增加间距彻底避免重叠）
        feat_cn = FEATURE_CN.get(feat, feat)

        ax.set_title(f"{feat_cn} 分箱箱线图", fontsize=12, fontweight="bold", pad=25)
        ax.set_xlabel("分箱区间", fontsize=10, labelpad=18)
        ax.set_ylabel(TARGET_CN, fontsize=10, labelpad=15)


        # x刻度美化（极大增加间距和旋转角度避免重叠）
        ax.tick_params(axis="x", rotation=45, labelsize=7, pad=12)
        ax.tick_params(axis="y", labelsize=9, pad=10)

        # 去掉上右边框，更干净
        sns.despine(ax=ax, top=True, right=True)

        # 右上角标注样本量（大幅调整位置避免与标题重叠）
        ax.text(
            0.99, 0.88,
            f"样本量 = {len(tmp)}",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.85", alpha=0.9),
        )


        # ===== 缩短横轴 bin 标签 =====
        # ✅ 修复 set_xticklabels 警告：先设置 ticks
        ax.set_xticks(ax.get_xticks())
        labels = [shorten_bin_label(t.get_text()) for t in ax.get_xticklabels()]
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)  # 旋转角度45度，减小字体，右对齐避免重叠

    # 多余子图关掉
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].set_axis_off()

    out_path = outdir / f"binned_{TARGET}_vs_features_bins{bins}_grid.png"
    savefig(fig, out_path)
    plt.close(fig)
    print(f"✅ Saved: {out_path}")



def plot_corr_heatmaps(df: pd.DataFrame, outdir: Path) -> None:
    """
    画 Pearson / Spearman 相关系数热力图（对 ALL_COLS）。
    同时输出与 wait_time_hour 相关性最强的特征。
    """
    # ✅ 确保中文字体设置
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    cols = [c for c in ALL_COLS if c in df.columns]
    if len(cols) < 2:
        print("⚠ 相关性热力图：可用列不足，跳过。")
        return

    data = df[cols].copy()

    def _draw_corr(corr: pd.DataFrame, method_name: str) -> None:
        # 只显示下三角（更清爽）
        mask = np.triu(np.ones_like(corr, dtype=bool))

        fig, ax = plt.subplots(figsize=(9.5, 7.5))
        sns.heatmap(
            corr,
            mask=mask,
            cmap="RdBu_r",          # 红-蓝对称，更适合相关系数
            vmin=-1, vmax=1, center=0,
            annot=True, fmt=".2f",
            annot_kws={"size": 10},
            linewidths=0.8,
            cbar_kws={"shrink": 0.85, "label": f"{method_name} correlation"},
            square=True,
            ax=ax,
        )
        ax.set_title(f"Correlation Heatmap ({method_name})")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

        savefig(fig, outdir / f"corr_heatmap_{method_name.lower()}.png")

    # 1) Pearson
    pearson = data.corr(method="pearson")
    _draw_corr(pearson, "Pearson")

    # 2) Spearman
    spearman = data.corr(method="spearman")
    _draw_corr(spearman, "Spearman")

    # 打印：哪个变量与 wait_time_hour 相关最强（绝对值最大）
    if TARGET in cols:
        for name, corr in [("Pearson", pearson), ("Spearman", spearman)]:
            s = corr[TARGET].drop(index=TARGET, errors="ignore").dropna()
            if s.empty:
                print(f"⚠ {name}: 无法计算 {TARGET} 的相关性（可能全为空/样本不足）。")
                continue
            best_feat = s.abs().idxmax()
            best_val = s.loc[best_feat]
            print(f"✅ {name}: 与 {TARGET} 相关性最强的是 {best_feat}，corr={best_val:.3f}")


def plot_waittime_vs_params(df: pd.DataFrame, outdir: Path) -> None:
    """
    wait_time_hour vs 各船舶参数（连续）：
    - 散点（透明）
    - 趋势线
    - y 轴按 IQR 自动缩放，避免极端异常值压缩主体区域
    """
    # ✅ 确保中文字体设置
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    cols = [
        "Length",
        "Breadth",
        "Depth",
        "Deadweight",
        "GrossTonnage",
        "NetTonnage",
    ]

    target = "wait_time_hour"

    outdir = outdir / "waittime_vs_params"
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------- 计算全局 IQR 上界 ----------
    s = df[target].dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr

    print(f"📊 wait_time_hour IQR 上界 = {upper:.1f} h（绘图截断）")

    for col in cols:
        if col not in df.columns:
            continue

        data = df[[target, col]].dropna()
        if len(data) < 30:
            continue

        fig, ax = plt.subplots(figsize=(7.5, 5.8))

        # ---- 散点 ----
        sns.scatterplot(
            data=data,
            x=col,
            y=target,
            s=22,
            alpha=0.25,
            color="#4C72B0",
            ax=ax,
        )

        # ---- 趋势线 ----
        sns.regplot(
            data=data,
            x=col,
            y=target,
            scatter=False,
            ci=None,
            color="#DD8452",
            line_kws={"lw": 3},
            ax=ax,
        )

        # ---- 截断 y 轴显示 ----
        ax.set_ylim(0, upper)

        ax.set_title(
            f"wait_time_hour vs {col}  (y clipped at {upper:.0f}h)",
            fontsize=13,
        )

        ax.set_xlabel(col)
        ax.set_ylabel("wait_time_hour (hours)")
        ax.grid(alpha=0.25)

        savefig(fig, outdir / f"waittime_vs_{col.lower()}_clipped.png")




def main():
    set_style()

    # ✅ 你的文件路径（按你截图）
    data_path = Path(r"D:\vscode\Projects\建发港口预警项目\dataset\历史等泊-厦门_合并船舶档案.xlsx")

    # 输出目录：项目/dataset/figures
    outdir = data_path.parent / "figures"
    outdir.mkdir(exist_ok=True, parents=True)

    # 读 Excel：如果有多个 sheet，优先读 “厦门”
    xls = pd.ExcelFile(data_path)
    sheet = "厦门" if "厦门" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(data_path, sheet_name=sheet)

    df = normalize_columns(df)

    print("df columns:", df.columns.tolist())  # 先打印确认
    # 列名容错：有些表可能写的是 wait_time 而不是 wait_time_hour
    if TARGET not in df.columns and "wait_time" in df.columns:
        df = df.rename(columns={"wait_time": TARGET})

    # 只保留关心列
    keep = [c for c in ALL_COLS if c in df.columns]
    df = df[keep].copy()

    # 转数值
    df = coerce_numeric(df, keep)

    # 画图
    plot_univariate_boxplots(df, outdir=outdir)
    plot_binned_boxplots(df, outdir=outdir, bins=6)
    plot_corr_heatmaps(df, outdir=outdir)
    plot_waittime_vs_params(df, outdir=outdir)


if __name__ == "__main__":
    main()
