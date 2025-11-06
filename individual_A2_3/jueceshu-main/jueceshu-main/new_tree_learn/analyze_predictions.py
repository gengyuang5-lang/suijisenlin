"""
分析模型预测结果，包括准确率和详细对比
"""
import pandas as pd
import os

def analyze_predictions(file_path):
    """
    分析预测结果文件
    """
    try:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.xlsx', '.xls', '.xlsm', '.xlsb']:
            df = pd.read_excel(file_path)
        elif ext == '.csv':
            # 尝试不同的编码
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except:
                df = pd.read_csv(file_path, encoding='gbk')
        else:
            print(f"不支持的文件格式: {ext}")
            return None
        
        print("=" * 100)
        print(f"预测结果分析: {file_path}")
        print("=" * 100)
        print(f"总记录数: {len(df)}")
        print(f"列名: {list(df.columns)}")
        
        # 检查是否有真实标签和预测结果
        has_actual = 'Defaulted' in df.columns
        has_prediction = 'prediction' in df.columns
        
        if has_prediction:
            print("\n" + "-" * 100)
            print("预测结果统计:")
            print("-" * 100)
            pred_counts = df['prediction'].value_counts()
            pred_percent = df['prediction'].value_counts(normalize=True) * 100
            for label, count in pred_counts.items():
                percent = pred_percent[label]
                print(f"  {label}: {count} 条 ({percent:.2f}%)")
        
        # 如果有真实标签，计算准确率
        if has_actual and has_prediction:
            print("\n" + "-" * 100)
            print("预测准确率分析:")
            print("-" * 100)
            
            # 计算准确率
            correct = (df['Defaulted'] == df['prediction']).sum()
            total = len(df)
            accuracy = (correct / total) * 100 if total > 0 else 0
            
            print(f"正确预测: {correct} / {total}")
            print(f"准确率: {accuracy:.2f}%")
            
            # 混淆矩阵
            print("\n" + "-" * 100)
            print("混淆矩阵 (实际 vs 预测):")
            print("-" * 100)
            confusion = pd.crosstab(df['Defaulted'], df['prediction'], margins=True)
            print(confusion)
            
            # 详细对比
            print("\n" + "-" * 100)
            print("详细预测对比:")
            print("-" * 100)
            
            # 只显示关键列
            display_cols = ['ID'] if 'ID' in df.columns else []
            display_cols.extend(['Home Owner', 'Marital Status', 'Annual Income', 'Defaulted', 'prediction'])
            display_cols = [col for col in display_cols if col in df.columns]
            
            display_df = df[display_cols].copy()
            display_df['正确'] = (df['Defaulted'] == df['prediction']).map({True: '[OK]', False: '[X]'})
            
            # 格式化输出
            for idx, row in display_df.iterrows():
                status = "[OK]" if row.get('Defaulted') == row.get('prediction') else "[X]"
                print(f"\n记录 {row.get('ID', idx+1)}: {status}")
                for col in display_cols:
                    if col != 'ID':
                        print(f"  {col}: {row[col]}")
        
        # 显示所有预测结果
        print("\n" + "=" * 100)
        print("完整预测结果:")
        print("=" * 100)
        
        # 选择要显示的列
        show_cols = []
        if 'ID' in df.columns:
            show_cols.append('ID')
        show_cols.extend([col for col in df.columns if col not in ['ID', 'prediction']])
        if 'prediction' in df.columns:
            show_cols.append('prediction')
        
        show_cols = [col for col in show_cols if col in df.columns]
        
        for idx, row in df.iterrows():
            print(f"\n记录 {idx + 1}:")
            for col in show_cols:
                val = row[col]
                if pd.isna(val):
                    val = "N/A"
                print(f"  {col}: {val}")
        
        return df
        
    except Exception as e:
        print(f"分析文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # 分析预测结果文件
    prediction_files = [
        'predictions_display.csv',
        'predictions_ID_test.xlsx'
    ]
    
    for file_path in prediction_files:
        if os.path.exists(file_path):
            analyze_predictions(file_path)
            print("\n\n")
        else:
            print(f"文件不存在: {file_path}\n")

