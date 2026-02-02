"""
使用LightGBM预测未来5天的'value'值
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def load_data(file_path: Path) -> pd.DataFrame:
    """
    加载Excel或CSV文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的DataFrame
    """
    suffix = file_path.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
    elif suffix == ".csv":
        df = pd.read_csv(file_path, encoding="utf-8")
    else:
        raise ValueError(f"不支持的文件类型: {suffix}")
    
    print(f"✅ 成功加载数据: {file_path}")
    print(f"   数据形状: {df.shape}")
    return df


def create_lag_features(df: pd.DataFrame, target_col: str = 'value', lag_days: int = 5) -> pd.DataFrame:
    """
    创建滞后特征（使用过去lag_days天的数据）
    注意：所有 lag 特征必须是 shift(+k)，使用过去的数据
    
    Args:
        df: 原始数据框
        target_col: 目标列名
        lag_days: 滞后天数
        
    Returns:
        包含滞后特征的数据框
    """
    df = df.copy()
    
    # 确保数据按日期排序
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values('date').reset_index(drop=True)
    
    # 创建目标变量的滞后特征（使用过去的数据，shift(+k)）
    # 注意：这里创建的是历史值，用于预测未来
    for lag in range(1, lag_days + 1):
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)  # shift(+lag) 使用过去
    
    # 创建其他数值特征的滞后特征（使用过去1-3天的数据）
    # 排除目标列和已创建的滞后特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols 
                   if col != target_col 
                   and not col.startswith(f'{target_col}_lag_')
                   and not col.startswith(f'{target_col}_rolling_')
                   and 'value' not in col.lower()
                   and 'target' not in col.lower()
                   and 'label' not in col.lower()
                   and 'pred' not in col.lower()]
    
    # 为重要特征创建滞后特征（避免特征过多）
    for col in feature_cols[:20]:  # 只对前20个特征创建滞后，避免特征爆炸
        for lag in [1, 2, 3]:
            df[f'{col}_lag_{lag}'] = df[col].shift(lag)  # shift(+lag) 使用过去
    
    # 创建滚动统计特征（使用过去的数据）
    for window in [3, 5, 7]:
        df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window=window, min_periods=1).mean().shift(1)
        df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window=window, min_periods=1).std().shift(1)
    
    # 创建时间特征（如果有日期列）
    if 'date' in df.columns:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_year'] = df['date'].dt.dayofyear
    
    print(f"✅ 滞后特征创建完成，总特征数: {len(df.columns)}")
    return df


def prepare_features_and_target(df: pd.DataFrame, target_col: str = 'value', forecast_horizon: int = 5) -> tuple:
    """
    准备特征和目标变量
    目标变量是未来 forecast_horizon 天的值
    
    Args:
        df: 数据框
        target_col: 目标列名
        forecast_horizon: 预测未来多少天（h=5表示预测未来5天）
        
    Returns:
        (特征数据, 目标变量, 日期数据, 目标日期数据)
    """
    # 创建未来目标：y = df[target_col].shift(-h)，表示预测未来h天的值
    y = df[target_col].shift(-forecast_horizon)
    
    # 保存日期信息（如果有）
    dates = None
    target_dates = None
    if 'date' in df.columns:
        dates = df['date'].copy()
        # 目标日期是未来h天的日期
        target_dates = dates.shift(-forecast_horizon)
    
    # 排除所有包含 value/target/label/pred 的列（防止信息泄漏）
    exclude_keywords = ['value', 'target', 'label', 'pred']
    exclude_cols = [target_col, 'date']
    
    # 检查并排除所有包含关键词的列
    all_cols = df.columns.tolist()
    feature_cols = []
    for col in all_cols:
        if col in exclude_cols:
            continue
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in exclude_keywords):
            print(f"⚠️  排除可能泄漏信息的列: {col}")
            continue
        feature_cols.append(col)
    
    X = df[feature_cols].copy()
    
    # 检查特征中是否还有包含 value 的列
    value_cols = [c for c in X.columns if "value" in c.lower()]
    if value_cols:
        print(f"⚠️  警告：特征中仍包含 'value' 相关列: {value_cols}")
        print("   这些列将被排除")
        X = X[[c for c in X.columns if c not in value_cols]]
    
    # 删除包含NaN的行
    # 由于滞后特征，前几行会有NaN
    # 由于未来目标 shift(-h)，最后h行会有NaN
    valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[valid_mask].reset_index(drop=True)
    y = y[valid_mask].reset_index(drop=True)
    
    if dates is not None:
        dates = dates[valid_mask].reset_index(drop=True)
        target_dates = target_dates[valid_mask].reset_index(drop=True)
    
    print(f"✅ 特征准备完成")
    print(f"   特征数量: {X.shape[1]}")
    print(f"   有效样本数: {X.shape[0]}")
    print(f"   预测目标: 未来 {forecast_horizon} 天的 {target_col}")
    
    # 检查并打印特征列中是否包含 value 相关列
    value_cols_in_features = [c for c in X.columns if "value" in c.lower()]
    print(f"\n🔍 特征检查：")
    print(f"   包含 'value' 的列: {value_cols_in_features}")
    if value_cols_in_features:
        print(f"❌ 错误：特征中仍包含 'value' 相关列: {value_cols_in_features}")
        raise ValueError(f"特征中包含信息泄漏列: {value_cols_in_features}")
    else:
        print(f"   ✅ 未发现 'value' 相关列，特征安全")
    
    return X, y, dates, target_dates


def train_lgbm_model(X_train: pd.DataFrame, y_train: pd.Series, 
                     X_val: pd.DataFrame = None, y_val: pd.Series = None) -> lgb.Booster:
    """
    训练LightGBM模型
    
    Args:
        X_train: 训练特征
        y_train: 训练目标
        X_val: 验证特征（可选）
        y_val: 验证目标（可选）
        
    Returns:
        训练好的模型
    """
    # LightGBM参数
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    # 创建数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    
    if X_val is not None and y_val is not None:
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        # 训练模型（带验证集）
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'eval'],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=50)]
        )
    else:
        # 训练模型（无验证集）
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            callbacks=[lgb.log_evaluation(period=50)]
        )
    
    print("✅ 模型训练完成")
    return model


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算平均绝对百分比误差 (MAPE)
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        
    Returns:
        MAPE值
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # 避免除以0
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(model: lgb.Booster, X: pd.DataFrame, y: pd.Series, 
                   dates: pd.Series = None, target_dates: pd.Series = None, set_name: str = "数据集") -> dict:
    """
    评估模型性能
    
    Args:
        model: 训练好的模型
        X: 特征数据
        y: 真实目标值
        dates: 日期数据（可选）
        set_name: 数据集名称
        
    Returns:
        评估指标字典（包含预测值和日期）
    """
    y_pred = model.predict(X, num_iteration=model.best_iteration if hasattr(model, 'best_iteration') else None)
    
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    mape = calculate_mape(y, y_pred)
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2,
        'y_true': y.values,
        'y_pred': y_pred
    }
    
    # 添加日期信息（如果有）
    if dates is not None:
        metrics['dates'] = dates.values
    # 添加目标日期信息（预测值对应的日期，即未来h天的日期）
    if target_dates is not None:
        metrics['target_dates'] = target_dates.values
    elif dates is not None:
        # 如果没有提供 target_dates，使用 dates（这种情况不应该发生，但作为兜底）
        metrics['target_dates'] = dates.values
    
    print(f"\n📊 {set_name}评估结果:")
    print(f"   MSE:  {mse:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE:  {mae:.4f}")
    print(f"   MAPE: {mape:.4f}%")
    print(f"   R²:   {r2:.4f}")
    
    return metrics


def predict_future(model: lgb.Booster, df: pd.DataFrame, target_col: str = 'value', 
                   forecast_days: int = 5) -> pd.DataFrame:
    """
    预测未来forecast_days天的值
    
    Args:
        model: 训练好的模型
        df: 历史数据（包含所有特征）
        target_col: 目标列名
        forecast_days: 预测天数
        
    Returns:
        包含预测结果的DataFrame
    """
    # 获取最后几行数据用于预测
    last_data = df.tail(10).copy()  # 保留最后10行以确保有足够的历史数据
    
    predictions = []
    dates = []
    
    # 获取最后日期
    if 'date' in df.columns:
        last_date = pd.to_datetime(df['date'].iloc[-1])
    else:
        # 如果没有日期列，使用索引
        last_date = pd.Timestamp.now()
    
    # 准备特征列（排除目标列、日期列和所有包含 value/target/label/pred 的列）
    exclude_keywords = ['value', 'target', 'label', 'pred']
    exclude_cols = [target_col, 'date']
    
    feature_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in exclude_keywords):
            continue
        feature_cols.append(col)
    
    print(f"✅ 未来预测使用特征数: {len(feature_cols)}")
    
    # 逐步预测未来5天
    # 使用更多的历史数据以确保有足够的滞后特征
    current_data = df.tail(20).copy().reset_index(drop=True)
    
    for day in range(1, forecast_days + 1):
        # 准备当前的特征数据（使用最后一行）
        X_current = current_data[feature_cols].iloc[-1:].copy()
        
        # 处理NaN值（用前一个值填充，然后填充0）
        X_current = X_current.ffill().bfill().fillna(0)
        
        # 进行预测
        pred = model.predict(X_current, num_iteration=model.best_iteration if hasattr(model, 'best_iteration') else None)[0]
        predictions.append(pred)
        
        # 计算预测日期
        if 'date' in df.columns:
            next_date = last_date + pd.Timedelta(days=day)
            dates.append(next_date)
        else:
            dates.append(None)
        
        # 创建新行，复制最后一行数据
        new_row = current_data.iloc[-1:].copy().reset_index(drop=True)
        new_row[target_col] = pred
        
        # 更新日期（如果有）
        if 'date' in new_row.columns:
            new_row['date'] = next_date if 'date' in df.columns else None
        
        # 将新行添加到current_data
        current_data = pd.concat([current_data, new_row], ignore_index=True)
        
        # 重新计算所有滞后特征和滚动特征
        # 更新目标变量的滞后特征
        for lag in range(1, 6):
            lag_col = f'{target_col}_lag_{lag}'
            if lag_col in current_data.columns:
                current_data[lag_col] = current_data[target_col].shift(lag)
        
        # 更新其他特征的滞后特征
        numeric_cols = [col for col in current_data.select_dtypes(include=[np.number]).columns 
                       if col != target_col and not col.startswith(f'{target_col}_lag_') 
                       and not col.startswith(f'{target_col}_rolling_')]
        for col in numeric_cols[:20]:  # 只更新前20个特征
            for lag in [1, 2, 3]:
                lag_col = f'{col}_lag_{lag}'
                if lag_col in current_data.columns:
                    current_data[lag_col] = current_data[col].shift(lag)
        
        # 更新滚动统计特征
        for window in [3, 5, 7]:
            mean_col = f'{target_col}_rolling_mean_{window}'
            std_col = f'{target_col}_rolling_std_{window}'
            if mean_col in current_data.columns:
                current_data[mean_col] = current_data[target_col].rolling(window=window, min_periods=1).mean().shift(1)
            if std_col in current_data.columns:
                current_data[std_col] = current_data[target_col].rolling(window=window, min_periods=1).std().shift(1)
        
        # 更新时间特征（如果有日期列）
        if 'date' in current_data.columns:
            current_data['year'] = pd.to_datetime(current_data['date']).dt.year
            current_data['month'] = pd.to_datetime(current_data['date']).dt.month
            current_data['day'] = pd.to_datetime(current_data['date']).dt.day
            current_data['day_of_week'] = pd.to_datetime(current_data['date']).dt.dayofweek
            current_data['day_of_year'] = pd.to_datetime(current_data['date']).dt.dayofyear
    
    # 创建预测结果DataFrame
    result_df = pd.DataFrame({
        'date': dates if dates[0] is not None else [f'Day_{i+1}' for i in range(forecast_days)],
        'predicted_value': predictions
    })
    
    print(f"\n✅ 未来{forecast_days}天预测完成")
    return result_df


def clean_datetime_column(series: pd.Series, name: str = "date") -> pd.Series:
    """
    清洗日期时间列，去除时区信息
    
    Args:
        series: 日期时间Series
        name: 列名（用于错误信息）
        
    Returns:
        清洗后的日期时间Series
    """
    if series is None or len(series) == 0:
        return series
    
    # 转换为datetime
    series = pd.to_datetime(series, errors='coerce')
    
    # 删除NaN
    if series.isna().any():
        # 如果全部是NaN，返回原series
        if series.isna().all():
            return series
    
    # 检查是否是tz-aware
    try:
        if hasattr(series.dt, 'tz') and series.dt.tz is not None:
            # 使用 tz_convert 去除时区
            series = series.dt.tz_convert(None)
    except (AttributeError, TypeError):
        # 如果 tz_convert 失败，尝试 tz_localize
        try:
            series = series.dt.tz_localize(None)
        except (AttributeError, TypeError, ValueError):
            # 如果都失败，尝试重新转换
            series = pd.to_datetime(series, errors='coerce')
    
    return series


def plot_results(train_metrics: dict, test_metrics: dict, future_predictions: pd.DataFrame, 
                 df: pd.DataFrame, target_col: str = 'value', output_dir: Path = Path(".")) -> None:
    """
    绘制可视化图表
    
    Args:
        train_metrics: 训练集评估指标
        test_metrics: 测试集评估指标
        future_predictions: 未来预测结果
        df: 原始数据
        target_col: 目标列名
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 清洗 future_predictions 的日期列
    if 'date' in future_predictions.columns:
        print("\n🔍 调试信息 - future_predictions 日期列:")
        print(f"future_predictions date dtype: {future_predictions['date'].dtype}")
        print(future_predictions[['date']].head())
        try:
            tz_info = getattr(future_predictions['date'].dt, 'tz', None)
            print(f"tz: {tz_info}")
        except (AttributeError, TypeError):
            print("tz: 无法获取时区信息")
        
        # 清洗日期列
        future_predictions = future_predictions.copy()
        future_predictions['date'] = clean_datetime_column(future_predictions['date'], 'future_predictions.date')
        future_predictions = future_predictions.dropna(subset=['date'])
        future_predictions = future_predictions.sort_values('date')
        print("✅ future_predictions 日期列已清洗并排序")
    
    # 清洗 df 的日期列
    if 'date' in df.columns:
        df = df.copy()
        df['date'] = clean_datetime_column(df['date'], 'df.date')
        df = df.dropna(subset=['date'])
    
    # 0. 测试集最近30天的时间序列对比图（真实值 vs 预测值）
    # 注意：预测值是未来h天的值，需要使用 target_dates 对齐
    # 只显示测试集，不显示训练集
    if 'target_dates' in test_metrics:
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # 创建测试集 DataFrame
        test_target_dates = clean_datetime_column(pd.Series(test_metrics['target_dates']), 'test_target_dates')
        test_mask = ~test_target_dates.isna()
        
        test_dates_clean = test_target_dates[test_mask]
        test_y_true_clean = np.array(test_metrics['y_true'])[test_mask]
        test_y_pred_clean = np.array(test_metrics['y_pred'])[test_mask]
        
        # 构建测试集 DataFrame
        test_df = pd.DataFrame({
            'date': test_dates_clean.values,
            'actual_value': test_y_true_clean,
            'predicted_value': test_y_pred_clean
        })
        
        # 确保日期列是 datetime 类型并清洗
        test_df['date'] = pd.to_datetime(test_df['date'], errors='coerce')
        test_df = test_df.dropna(subset=['date'])
        
        # 去除时区信息（如果存在）- 使用统一的清洗函数
        test_df['date'] = clean_datetime_column(test_df['date'], 'test_df.date')
        test_df = test_df.dropna(subset=['date'])
        
        # 筛选最近30天的数据
        if len(test_df) > 0:
            end_date = test_df['date'].max()
            start_date = end_date - pd.Timedelta(days=30)
            test_recent = test_df[(test_df['date'] >= start_date) & (test_df['date'] <= end_date)].copy()
            
            # 按日期排序
            test_recent = test_recent.sort_values('date').reset_index(drop=True)
            
            if len(test_recent) > 0:
                # 绘制测试集真实值（橙色实线）
                ax.plot(test_recent['date'].values, test_recent['actual_value'].values, 
                       color='orange', linestyle='-', label='测试集真实值（未来5天）', 
                       linewidth=2, alpha=0.8)
                
                # 绘制测试集预测值（蓝色实线，不同颜色）
                ax.plot(test_recent['date'].values, test_recent['predicted_value'].values, 
                       color='steelblue', linestyle='-', label='测试集预测值（未来5天）', 
                       linewidth=2, alpha=0.8)
                
                ax.set_xlabel('时间', fontsize=12)
                ax.set_ylabel('Value', fontsize=12)
                ax.set_title('测试集最近30天：真实值 vs 预测值（预测未来5天）', fontsize=14, fontweight='bold')
                ax.legend(fontsize=11, loc='best')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(output_dir / 'test_last30days_comparison.png', dpi=300, bbox_inches='tight')
                print(f"✅ 测试集最近30天对比图已保存: {output_dir / 'test_last30days_comparison.png'}")
                plt.close()
            else:
                print("⚠️  警告：筛选后测试集最近30天数据为空，跳过绘图")
        else:
            print("⚠️  警告：测试集数据为空，跳过绘图")
    
    # 1. 训练集和测试集的预测vs实际值对比图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('模型预测结果可视化', fontsize=16, fontweight='bold')
    
    # 1.1 训练集预测vs实际值
    ax1 = axes[0, 0]
    ax1.scatter(train_metrics['y_true'], train_metrics['y_pred'], alpha=0.5, s=20)
    min_val = min(train_metrics['y_true'].min(), train_metrics['y_pred'].min())
    max_val = max(train_metrics['y_true'].max(), train_metrics['y_pred'].max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测线')
    ax1.set_xlabel('实际值', fontsize=12)
    ax1.set_ylabel('预测值', fontsize=12)
    ax1.set_title(f'训练集: 预测值 vs 实际值\nR² = {train_metrics["R2"]:.4f}, RMSE = {train_metrics["RMSE"]:.4f}', fontsize=11)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 1.2 测试集预测vs实际值
    ax2 = axes[0, 1]
    ax2.scatter(test_metrics['y_true'], test_metrics['y_pred'], alpha=0.5, s=20, color='orange')
    min_val = min(test_metrics['y_true'].min(), test_metrics['y_pred'].min())
    max_val = max(test_metrics['y_true'].max(), test_metrics['y_pred'].max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测线')
    ax2.set_xlabel('实际值', fontsize=12)
    ax2.set_ylabel('预测值', fontsize=12)
    ax2.set_title(f'测试集: 预测值 vs 实际值\nR² = {test_metrics["R2"]:.4f}, RMSE = {test_metrics["RMSE"]:.4f}', fontsize=11)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 1.3 训练集残差图
    ax3 = axes[1, 0]
    train_residuals = train_metrics['y_true'] - train_metrics['y_pred']
    ax3.scatter(train_metrics['y_pred'], train_residuals, alpha=0.5, s=20)
    ax3.axhline(y=0, color='r', linestyle='--', lw=2)
    ax3.set_xlabel('预测值', fontsize=12)
    ax3.set_ylabel('残差 (实际值 - 预测值)', fontsize=12)
    ax3.set_title('训练集残差图', fontsize=11)
    ax3.grid(True, alpha=0.3)
    
    # 1.4 测试集残差图
    ax4 = axes[1, 1]
    test_residuals = test_metrics['y_true'] - test_metrics['y_pred']
    ax4.scatter(test_metrics['y_pred'], test_residuals, alpha=0.5, s=20, color='orange')
    ax4.axhline(y=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('预测值', fontsize=12)
    ax4.set_ylabel('残差 (实际值 - 预测值)', fontsize=12)
    ax4.set_title('测试集残差图', fontsize=11)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'prediction_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ 预测对比图已保存: {output_dir / 'prediction_comparison.png'}")
    plt.close()
    
    # 2. 时间序列预测图（如果有日期列）
    if 'date' in df.columns:
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # 获取最后一部分历史数据用于展示
        df_sorted = df.sort_values('date').reset_index(drop=True)
        last_n_days = min(100, len(df_sorted))  # 显示最后100天或全部
        df_recent = df_sorted.tail(last_n_days).copy()
        
        # 确保日期列已清洗
        df_recent['date'] = clean_datetime_column(df_recent['date'], 'df_recent.date')
        df_recent = df_recent.dropna(subset=['date'])
        
        # 绘制历史数据 - 使用 .values
        ax.plot(df_recent['date'].values, df_recent[target_col].values, 'b-', label='历史实际值', linewidth=2, alpha=0.7)
        
        # 绘制测试集预测值（如果有日期信息）
        # 这里简化处理，实际应该根据测试集的日期来绘制
        
        # 绘制未来预测
        if 'date' in future_predictions.columns and len(future_predictions) > 0:
            # 确保日期列已清洗
            future_dates_clean = clean_datetime_column(future_predictions['date'], 'future_predictions.date')
            future_mask = ~future_dates_clean.isna()
            future_dates_plot = future_dates_clean[future_mask].values
            future_values_plot = future_predictions['predicted_value'].values[future_mask]
            
            ax.plot(future_dates_plot, future_values_plot, 
                   'r-o', label='未来5天预测', linewidth=2.5, markersize=8)
            # 添加预测值的标注
            for idx, row in future_predictions[future_mask].iterrows():
                try:
                    ax.annotate(f'{row["predicted_value"]:.2f}', 
                               (row['date'], row['predicted_value']),
                               textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
                except (TypeError, ValueError):
                    # 如果标注失败，跳过
                    pass
        
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title('时间序列预测: 历史数据与未来5天预测', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'time_series_forecast.png', dpi=300, bbox_inches='tight')
        print(f"✅ 时间序列预测图已保存: {output_dir / 'time_series_forecast.png'}")
        plt.close()
    
    # 3. 评估指标对比图
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics_names = ['MSE', 'RMSE', 'MAE', 'MAPE']
    train_values = [train_metrics[m] for m in metrics_names]
    test_values = [test_metrics[m] for m in metrics_names]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_values, width, label='训练集', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_values, width, label='测试集', alpha=0.8)
    
    ax.set_xlabel('评估指标', fontsize=12)
    ax.set_ylabel('指标值', fontsize=12)
    ax.set_title('模型评估指标对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ 评估指标对比图已保存: {output_dir / 'metrics_comparison.png'}")
    plt.close()
    
    # 4. 未来预测柱状图
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if 'date' in future_predictions.columns and len(future_predictions) > 0:
        # 确保日期列已清洗
        future_dates_clean = clean_datetime_column(future_predictions['date'], 'future_predictions.date')
        future_mask = ~future_dates_clean.isna()
        if future_mask.sum() > 0:
            dates = future_dates_clean[future_mask].dt.strftime('%m-%d')
            values = future_predictions['predicted_value'].values[future_mask]
        else:
            dates = [f'Day {i+1}' for i in range(len(future_predictions))]
            values = future_predictions['predicted_value'].values
    else:
        dates = [f'Day {i+1}' for i in range(len(future_predictions))]
        values = future_predictions['predicted_value'].values
    
    bars = ax.bar(dates, values, 
                  color='steelblue', alpha=0.7, edgecolor='navy', linewidth=1.5)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('预测值', fontsize=12)
    ax.set_title('未来5天预测值', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / 'future_forecast.png', dpi=300, bbox_inches='tight')
    print(f"✅ 未来预测图已保存: {output_dir / 'future_forecast.png'}")
    plt.close()
    
    print(f"\n✅ 所有可视化图表已保存到: {output_dir}")


def main():
    """主函数"""
    print("=" * 60)
    print("LightGBM 未来5天 'value' 预测脚本")
    print("=" * 60)
    
    # 1. 加载数据
    dataset_dir = Path("dataset")
    data_file = dataset_dir / "processed_v3.csv"  # 也支持 .xlsx
    
    # 如果CSV不存在，尝试Excel
    if not data_file.exists():
        data_file = dataset_dir / "processed_v3.xlsx"
    
    if not data_file.exists():
        raise FileNotFoundError(f"找不到数据文件: {data_file}")
    
    df = load_data(data_file)
    
    # 检查必要的列
    if 'value' not in df.columns:
        raise KeyError("数据中缺少 'value' 列")
    
    print(f"\n数据概览:")
    print(df.head())
    print(f"\n数据信息:")
    print(df.info())
    
    # 2. 创建滞后特征
    print("\n" + "=" * 60)
    print("步骤2: 创建滞后特征")
    print("=" * 60)
    df_with_features = create_lag_features(df, target_col='value', lag_days=5)
    
    # 设置预测未来天数
    forecast_horizon = 5  # h=5，预测未来5天
    
    # 3. 准备特征和目标变量
    print("\n" + "=" * 60)
    print("步骤3: 准备特征和目标变量")
    print(f"预测目标: 未来 {forecast_horizon} 天的 'value'")
    print("=" * 60)
    X, y, dates, target_dates = prepare_features_and_target(df_with_features, target_col='value', forecast_horizon=forecast_horizon)
    
    # 检查特征中是否包含 value 相关列
    value_cols_in_features = [c for c in X.columns if "value" in c.lower()]
    if value_cols_in_features:
        print(f"❌ 错误：特征中仍包含 'value' 相关列: {value_cols_in_features}")
        raise ValueError(f"特征中包含信息泄漏列: {value_cols_in_features}")
    else:
        print(f"✅ 特征检查通过：未发现 'value' 相关列")
    
    # 4. 划分训练集和测试集（按时间顺序，前80%训练，后20%测试）
    print("\n" + "=" * 60)
    print("步骤4: 划分训练集和测试集（按时间顺序）")
    print("=" * 60)
    # 使用时间序列划分：前80%作为训练集，后20%作为测试集
    # 注意：不进行 shuffle，保持时间顺序
    split_idx = int(len(X) * 0.8)
    X_train = X.iloc[:split_idx].copy()
    y_train = y.iloc[:split_idx].copy()
    X_test = X.iloc[split_idx:].copy()
    y_test = y.iloc[split_idx:].copy()
    
    # 划分日期（如果有）
    train_dates = None
    test_dates = None
    train_target_dates = None
    test_target_dates = None
    if dates is not None:
        train_dates = dates.iloc[:split_idx]
        test_dates = dates.iloc[split_idx:]
    if target_dates is not None:
        train_target_dates = target_dates.iloc[:split_idx]
        test_target_dates = target_dates.iloc[split_idx:]
    
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print("✅ 数据划分完成（按时间顺序，无 shuffle）")
    
    # 5. 训练模型
    print("\n" + "=" * 60)
    print("步骤5: 训练LightGBM模型")
    print("=" * 60)
    model = train_lgbm_model(X_train, y_train, X_test, y_test)
    
    # 6. 评估模型
    print("\n" + "=" * 60)
    print("步骤6: 评估模型性能")
    print("=" * 60)
    train_metrics = evaluate_model(model, X_train, y_train, train_dates, train_target_dates, "训练集")
    test_metrics = evaluate_model(model, X_test, y_test, test_dates, test_target_dates, "测试集")
    
    # 7. 预测未来5天
    print("\n" + "=" * 60)
    print("步骤7: 预测未来5天")
    print("=" * 60)
    future_predictions = predict_future(model, df_with_features, target_col='value', forecast_days=5)
    
    # 8. 输出预测结果
    print("\n" + "=" * 60)
    print("预测结果")
    print("=" * 60)
    print(future_predictions.to_string(index=False))
    
    # 保存预测结果
    output_file = Path("future_predictions.csv")
    future_predictions.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n✅ 预测结果已保存到: {output_file}")
    
    # 9. 保存评估指标到CSV
    print("\n" + "=" * 60)
    print("步骤9: 保存评估指标")
    print("=" * 60)
    metrics_df = pd.DataFrame({
        '指标': ['MSE', 'RMSE', 'MAE', 'MAPE(%)', 'R²'],
        '训练集': [
            train_metrics['MSE'],
            train_metrics['RMSE'],
            train_metrics['MAE'],
            train_metrics['MAPE'],
            train_metrics['R2']
        ],
        '测试集': [
            test_metrics['MSE'],
            test_metrics['RMSE'],
            test_metrics['MAE'],
            test_metrics['MAPE'],
            test_metrics['R2']
        ]
    })
    metrics_file = Path("model_metrics.csv")
    metrics_df.to_csv(metrics_file, index=False, encoding='utf-8-sig')
    print(f"✅ 评估指标已保存到: {metrics_file}")
    print("\n评估指标汇总:")
    print(metrics_df.to_string(index=False))
    
    # 10. 可视化结果
    print("\n" + "=" * 60)
    print("步骤10: 生成可视化图表")
    print("=" * 60)
    plot_results(train_metrics, test_metrics, future_predictions, df, target_col='value')
    
    # 11. 显示特征重要性（前20个）
    print("\n" + "=" * 60)
    print("特征重要性 (Top 20)")
    print("=" * 60)
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False).head(20)
    print(feature_importance.to_string(index=False))
    
    print("\n" + "=" * 60)
    print("✅ 所有步骤完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

