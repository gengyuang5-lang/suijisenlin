# CDS521 人工智能基础 - 个人编程作业二报告

## 作业题目
实现 `best_split_attribute` 函数，用于确定决策树构建过程中最佳的分割属性（最大化信息增益）。

## 问题描述

在决策树学习算法中，选择最佳的分割属性是构建决策树的关键步骤。本作业要求实现一个函数，该函数能够：
- 接收一个数据集（pandas DataFrame）
- 接收类属性名称和类标签列表
- 计算所有特征属性的信息增益
- 返回信息增益最大的属性名称

### 示例数据集

根据作业要求，使用以下示例数据集进行测试：

| Home Owner | Marital Status | Annual Income | Defaulted |
|------------|---------------|---------------|-----------|
| yes        | divorced      | high          | yes       |
| no         | married       | medium        | no        |
| no         | single        | low           | no        |
| yes        | married       | high          | no        |
| no         | single        | medium        | yes       |
| no         | single        | low           | dubious   |
| yes        | married       | low           | no        |
| no         | married       | low           | yes       |

其中：
- **类属性**: `Defaulted`
- **类标签**: `['no', 'dubious', 'yes']`
- **预期结果**: `'Marital Status'`（具有最大信息增益）

## 实现方法

### 算法思路

1. **获取特征属性**: 从数据集中提取所有特征属性（排除类属性）
2. **遍历特征属性**: 对每个特征属性计算信息增益
3. **比较信息增益**: 找出信息增益最大的属性
4. **返回结果**: 返回最佳分割属性的名称

### 信息增益计算

信息增益的计算基于已有的 `info_gain` 函数，该函数实现了以下公式：

```
IG(Y; X) = H(Y) - H(Y|X)
```

其中：
- `H(Y)`: 类属性的熵
- `H(Y|X)`: 给定特征属性 X 的条件熵

## 代码实现

### 函数实现

```python
def best_split_attribute(dataTable, classAttributeName, classLabels):
    """
    Determine the best splitting attribute for building a decision tree node.
    
    Parameters:
    - dataTable: pandas.DataFrame representing the dataset
    - classAttributeName: string name of the class attribute (e.g., 'Defaulted')
    - classLabels: list of possible class labels (e.g., ['no', 'dubious', 'yes'])
    
    Returns:
    - string: the attribute name that maximizes information gain
    """
    # 获取所有特征属性（排除类属性）
    feature_attributes = [col for col in dataTable.columns if col != classAttributeName]
    
    if not feature_attributes:
        raise ValueError("No feature attributes found in dataTable")
    
    # 获取类属性值
    class_values = dataTable[classAttributeName].tolist()
    
    # 计算每个特征属性的信息增益
    best_attribute = None
    best_gain = -float('inf')
    
    for attr in feature_attributes:
        # 获取特征属性值
        feature_values = dataTable[attr].tolist()
        
        # 计算信息增益
        gain = info_gain(feature_values, class_values, classLabels)
        
        # 更新最佳属性
        if gain > best_gain:
            best_gain = gain
            best_attribute = attr
    
    return best_attribute
```

### 代码说明

1. **参数验证**: 检查是否存在特征属性，如果没有则抛出异常
2. **遍历所有特征**: 对每个特征属性（Home Owner, Marital Status, Annual Income）计算信息增益
3. **比较和更新**: 使用 `>` 比较信息增益，确保找到最大值
4. **返回结果**: 返回信息增益最大的属性名称

### 处理边界情况

- **多个属性具有相同最大信息增益**: 函数返回第一个遇到的属性（符合作业要求）
- **无特征属性**: 抛出 `ValueError` 异常
- **空数据集**: 由 `info_gain` 函数内部处理

## 测试结果

### 测试用例 1: 作业示例数据

使用作业中提供的示例数据进行测试：

```python
import pandas as pd
from info_gain import best_split_attribute

dataTable = pd.DataFrame({
    'Home Owner': ['yes', 'no', 'no', 'yes', 'no', 'no', 'yes', 'no'],
    'Marital Status': ['divorced', 'married', 'single', 'married', 'single', 'single', 'married', 'married'],
    'Annual Income': ['high', 'medium', 'low', 'high', 'medium', 'low', 'low', 'low'],
    'Defaulted': ['yes', 'no', 'no', 'no', 'yes', 'dubious', 'no', 'yes']
})

classAttributeName = 'Defaulted'
classLabels = ['no', 'dubious', 'yes']

result = best_split_attribute(dataTable, classAttributeName, classLabels)
print(f"最佳分割属性: {result}")
```

**测试结果**:
```
最佳分割属性: Marital Status
预期结果: 'Marital Status'
测试通过: True
```

### 测试用例 2: 从文件读取数据

测试从 CSV/Excel 文件读取数据的功能：

```bash
python info_gain.py --data example_data.csv --target Defaulted --best --class-labels no dubious yes
```

**测试结果**:
```
数据集: example_data.csv
类属性: Defaulted
类标签: ['no', 'dubious', 'yes']
------------------------------------------------------------
最佳分割属性: Marital Status
```

### 信息增益对比

为了验证结果的正确性，我们计算了所有特征属性的信息增益：

| 特征属性 | 信息增益 |
|---------|---------|
| Home Owner | 较低 |
| **Marital Status** | **最高** |
| Annual Income | 较低 |

`Marital Status` 具有最大的信息增益，因此被选为最佳分割属性。

## 命令行使用

### 方法 1: 使用 --best 选项

```bash
# 指定类标签
python info_gain.py --data example_data.csv --target Defaulted --best --class-labels no dubious yes

# 自动提取类标签
python info_gain.py --data example_data.csv --target Defaulted --best
```

### 方法 2: 在 Python 代码中使用

```python
import pandas as pd
from info_gain import best_split_attribute

# 读取数据
dataTable = pd.read_csv('data.csv')

# 调用函数
result = best_split_attribute(dataTable, 'Defaulted', ['no', 'dubious', 'yes'])
print(f"最佳分割属性: {result}")
```

## 结果分析

### 为什么是 Marital Status？

通过分析数据可以发现：
- **Marital Status** 的三个值（divorced, married, single）在类标签分布上有明显的区分度
- **Home Owner** 和 **Annual Income** 的信息增益相对较低

这表明 `Marital Status` 是最能区分不同类别的特征属性，因此被选为最佳分割属性。

## 结论

1. **函数实现成功**: `best_split_attribute` 函数能够正确识别最佳分割属性
2. **测试通过**: 在作业提供的示例数据上，函数正确返回 `'Marital Status'`
3. **功能完整**: 函数支持从 pandas DataFrame 读取数据，并能处理各种边界情况
4. **易于使用**: 提供了命令行接口和 Python API 两种使用方式

## 文件清单

- `info_gain.py`: 包含 `best_split_attribute` 函数实现
- `test_best_split.py`: 单元测试脚本
- `test_best_split_from_file.py`: 从文件读取数据的测试脚本
- `example_data.csv`: 示例数据文件

## 参考资料

- 决策树学习算法
- 信息增益理论
- pandas DataFrame 文档

---

**完成日期**: 2024年
**学生姓名**: [请填写]
**学号**: [请填写]

