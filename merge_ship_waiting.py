from pathlib import Path
import pandas as pd


# 需要从船舶档案表补进历史等泊表的字段
SHIP_COLS_TO_ADD = [
    "Length", "Breadth", "Depth",
    "Deadweight", "GrossTonnage", "NetTonnage"
]


def read_table(path: Path) -> pd.DataFrame:
    """
    自动用 pandas 读取 Excel/CSV。
    你的文件目前看是 Excel（WPS 显示 XLS 工作表），这里也兼容 CSV。
    """
    suffix = path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    raise ValueError(f"不支持的文件类型: {suffix} -> {path}")


def main():
    # === 按你的实际路径修改这两行（也可以改成命令行参数） ===
    dataset_dir = Path(r"D:\vscode\Projects\建发港口预警项目\dataset")
    ship_file = dataset_dir / "船舶档案-厦门.xlsx"      # 或 .xlsx
    wait_file = dataset_dir / "历史等泊-厦门.xlsx"      # 或 .xlsx

    # 输出文件（新建，不覆盖原表）
    out_file = dataset_dir / "历史等泊-厦门_合并船舶档案.xlsx"

    # 1) 读取
    ship_df = read_table(ship_file)
    wait_df = read_table(wait_file)
    # ===============================
    # ⭐ 统一清洗列名（非常重要）
    # ===============================
    for df in [ship_df, wait_df]:
        df.columns = df.columns.astype(str)
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace(" ", "_")
        df.columns = df.columns.str.replace("-", "_")
        df.columns = df.columns.str.replace(r"__+", "_", regex=True)
    print("ship_df columns:", ship_df.columns.tolist())
    print("wait_df columns:", wait_df.columns.tolist())

    
    # 2) 基础校验：关键列是否存在
    for col in ["mmsi"]:
        if col not in ship_df.columns:
            raise KeyError(f"船舶档案表缺少列: {col}")
        if col not in wait_df.columns:
            raise KeyError(f"历史等泊表缺少列: {col}")

    if "end_time" not in wait_df.columns:
        raise KeyError("历史等泊表缺少列: end_time")

    # 3) 处理 end_time 为时间，并按 end_time 排序
    #    errors='coerce' 会把非法时间变成 NaT，避免直接报错
    wait_df = wait_df.copy()
    wait_df["end_time"] = pd.to_datetime(wait_df["end_time"], errors="coerce")
    wait_df = wait_df.sort_values("end_time", ascending=True).reset_index(drop=True)

    # 4) 从船舶档案表构建 “mmsi -> 需要字段” 的映射表
    #    如果船舶档案存在重复 mmsi，这里保留第一条（也可改成 last）
    missing_cols = [c for c in SHIP_COLS_TO_ADD if c not in ship_df.columns]
    if missing_cols:
        raise KeyError(f"船舶档案表缺少这些要补入的列: {missing_cols}")

    ship_map = ship_df[["mmsi"] + SHIP_COLS_TO_ADD].drop_duplicates(subset=["mmsi"], keep="first")

    # 5) 左连接：以历史等泊为主，把船舶信息补进去（生成新表）
    merged = wait_df.merge(ship_map, on="mmsi", how="left")

    # 6) 输出
    merged.to_excel(out_file, index=False)
    print(f"✅ 合并完成：{out_file}")


if __name__ == "__main__":
    main()
