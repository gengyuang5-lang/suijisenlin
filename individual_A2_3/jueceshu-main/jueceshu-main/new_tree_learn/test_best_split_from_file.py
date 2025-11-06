"""
方法三：从 CSV/Excel 文件读取数据并调用 best_split_attribute
"""
import pandas as pd
from info_gain import best_split_attribute
import sys
import os

def test_from_file(file_path, class_attribute_name, class_labels):
    """
    从文件读取数据并找到最佳分割属性
    
    Parameters:
    - file_path: 数据文件路径（支持 .csv 或 .xlsx）
    - class_attribute_name: 类属性名称
    - class_labels: 类标签列表
    """
    try:
        # 根据文件扩展名选择读取方式
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.xlsx', '.xls', '.xlsm', '.xlsb']:
            dataTable = pd.read_excel(file_path)
        elif ext == '.csv':
            dataTable = pd.read_csv(file_path, encoding='utf-8')
        else:
            print(f"不支持的文件格式: {ext}")
            return
        
        print(f"成功读取文件: {file_path}")
        print(f"数据形状: {dataTable.shape}")
        print(f"列名: {list(dataTable.columns)}")
        print("-" * 60)
        
        # 调用 best_split_attribute 函数
        result = best_split_attribute(dataTable, class_attribute_name, class_labels)
        
        print(f"最佳分割属性: {result}")
        return result
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # 示例：使用示例数据创建临时文件
    print("=" * 60)
    print("方法三：从文件读取数据并找到最佳分割属性")
    print("=" * 60)
    
    # 创建示例数据并保存为 CSV
    example_data = pd.DataFrame({
        'Home Owner': ['yes', 'no', 'no', 'yes', 'no', 'no', 'yes', 'no'],
        'Marital Status': ['divorced', 'married', 'single', 'married', 'single', 'single', 'married', 'married'],
        'Annual Income': ['high', 'medium', 'low', 'high', 'medium', 'low', 'low', 'low'],
        'Defaulted': ['yes', 'no', 'no', 'no', 'yes', 'dubious', 'no', 'yes']
    })
    
    temp_csv = 'temp_example_data.csv'
    example_data.to_csv(temp_csv, index=False, encoding='utf-8')
    print(f"\n创建临时示例文件: {temp_csv}\n")
    
    # 测试从 CSV 文件读取
    test_from_file(temp_csv, 'Defaulted', ['no', 'dubious', 'yes'])
    
    # 清理临时文件
    if os.path.exists(temp_csv):
        os.remove(temp_csv)
        print(f"\n已删除临时文件: {temp_csv}")

