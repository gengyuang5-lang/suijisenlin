"""
查看模型预测结果
"""
import pandas as pd
import os

def view_predictions(file_path):
    """
    查看预测结果文件（CSV 或 Excel）
    """
    try:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.xlsx', '.xls', '.xlsm', '.xlsb']:
            df = pd.read_excel(file_path)
        elif ext == '.csv':
            df = pd.read_csv(file_path, encoding='utf-8-sig')
        else:
            print(f"不支持的文件格式: {ext}")
            return None
        
        print("=" * 80)
        print(f"预测结果文件: {file_path}")
        print("=" * 80)
        print(f"总记录数: {len(df)}")
        print(f"\n列名: {list(df.columns)}")
        print("\n" + "-" * 80)
        print("预测结果预览:")
        print("-" * 80)
        
        # 显示所有数据
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 30)
        try:
            print(df.to_string(index=False))
        except UnicodeEncodeError:
            # 如果遇到编码问题，使用更安全的方式显示
            for idx, row in df.iterrows():
                print(f"记录 {idx + 1}: {dict(row)}")
        
        # 如果有 prediction 列，显示统计信息
        if 'prediction' in df.columns:
            print("\n" + "-" * 80)
            print("预测结果统计:")
            print("-" * 80)
            print(df['prediction'].value_counts())
            print(f"\n预测分布:")
            print(df['prediction'].value_counts(normalize=True) * 100)
        
        return df
    except Exception as e:
        print(f"读取文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # 查看已有的预测结果
    prediction_files = [
        'predictions_ID_test.csv',
        'predictions_ID_test.xlsx'
    ]
    
    for file_path in prediction_files:
        if os.path.exists(file_path):
            print(f"\n{'='*80}")
            print(f"查看文件: {file_path}")
            print(f"{'='*80}\n")
            view_predictions(file_path)
            print("\n")
        else:
            print(f"文件不存在: {file_path}")

