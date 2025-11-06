"""
测试 best_split_attribute 函数
"""
import pandas as pd
from info_gain import best_split_attribute

# 创建示例数据集（根据作业描述）
dataTable = pd.DataFrame({
    'Home Owner': ['yes', 'no', 'no', 'yes', 'no', 'no', 'yes', 'no'],
    'Marital Status': ['divorced', 'married', 'single', 'married', 'single', 'single', 'married', 'married'],
    'Annual Income': ['high', 'medium', 'low', 'high', 'medium', 'low', 'low', 'low'],
    'Defaulted': ['yes', 'no', 'no', 'no', 'yes', 'dubious', 'no', 'yes']
})

classAttributeName = 'Defaulted'
classLabels = ['no', 'dubious', 'yes']

# 测试函数
result = best_split_attribute(dataTable, classAttributeName, classLabels)
print(f"最佳分割属性: {result}")
print(f"预期结果: 'Marital Status'")
print(f"测试通过: {result == 'Marital Status'}")

