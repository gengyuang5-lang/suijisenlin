import argparse
import csv
import math
import os
import openpyxl
import pandas as pd


def normalize_label(v):#归一化
    if v is None:
        return None
    s = str(v).strip().lower()#转换为字符串，去除首尾空白字符，转换小写
    if s in ("yes", "y", "1", "true"):  # positive
        return "Yes"
    if s in ("no", "n", "0", "false"):   # negative
        return "No"
    return str(v).strip()


def read_two_columns(path: str, attr_col: str, target_col: str):#读取两列数据
    ext = os.path.splitext(path)[1].lower()#获取文件扩展名，转换为小写
    pairs = []
    if ext in [".xlsx", ".xlsm", ".xlsb", ".xls"]:
        wb = openpyxl.load_workbook(path, data_only=True)#加载Excel文件,只读取数据(不要公式)
        ws = wb.active#获取工作表
        header = [str(c.value).strip() if c.value is not None else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
        try:
            a_idx = header.index(attr_col)#获取属性列索引
            t_idx = header.index(target_col)#获取目标列索引
        except ValueError:
            raise SystemExit(f"Column not found. Available: {header}")#如果列不存在，抛出异常
        for r in ws.iter_rows(min_row=2, values_only=True):#从第二行开始读取数据
            a = r[a_idx]#获取属性列数据
            t = r[t_idx]#获取目标列数据
            pairs.append((a, t))#将属性列数据和目标列数据添加到pairs列表中
    else:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)#字典方式读取CSV文件,将每一行转换为字典
            for row in reader:#遍历每一行
                pairs.append((row.get(attr_col), row.get(target_col)))#将属性列数据和目标列数据添加到pairs列表中    
    return pairs


def read_all_columns(path: str, target_col: str):
    """读取所有列的数据，返回字典格式"""
    ext = os.path.splitext(path)[1].lower()#获取文件扩展名，转换为小写
    data = []
    headers = []
    
    if ext in [".xlsx", ".xlsm", ".xlsb", ".xls"]:
        wb = openpyxl.load_workbook(path, data_only=True)#加载Excel文件,只读取数据(不要公式)
        ws = wb.active#获取工作表
        headers = [str(c.value).strip() if c.value is not None else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
        for r in ws.iter_rows(min_row=2, values_only=True):
            row_dict = {}#创建一个空字典
            for i, value in enumerate(r):
                if i < len(headers):
                    row_dict[headers[i]] = value#将属性列数据和目标列数据添加到row_dict字典中
            data.append(row_dict)#将row_dict字典添加到data列表中
    else:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)#字典方式读取CSV文件,将每一行转换为字典
            for row in reader:#遍历每一行
                data.append(row)#将row字典添加到data列表中
    
    return data


def entropy(counts):#计算熵
    total = sum(counts.values())#计算总数
    if total == 0:
        return 0.0
    h = 0.0#初始化熵为0
    for c in counts.values():
        if c == 0:#如果概率为0，跳过    
            continue
        p = c / total#计算概率
        h -= p * math.log2(p)#熵的公式H = −∑ p log2 p
    return h


def information_gain(pairs):#计算信息增益
    # pairs: list of (X, Y)
    # normalize labels for Y (target)
    norm_pairs = []#创建一个空列表
    for x, y in pairs:
        norm_pairs.append((str(x).strip() if x is not None else "", normalize_label(y)))#将属性列数据和目标列数据添加到norm_pairs列表中
    #归一化目标列数据
    # H(Y)
    y_counts = {}
    for _, y in norm_pairs:#遍历norm_pairs列表，不使用第一个值，只取第二个值
        y_counts[y] = y_counts.get(y, 0) + 1#将目标列数据添加到y_counts字典中
    h_y = entropy(y_counts)

    # H(Y|X) = sum_x p(x) H(Y | X=x)
    from collections import defaultdict#导入defaultdict
    x_to_y = defaultdict(list)
    for x, y in norm_pairs:
        x_to_y[x].append(y)#将属性列数据和目标列数据添加到x_to_y字典中

    total = len(norm_pairs)
    h_y_given_x = 0.0#初始化H(Y|X)为0
    for x, ys in x_to_y.items():
        yc = {}#创建一个空字典
        for y in ys:
            yc[y] = yc.get(y, 0) + 1#将目标列数据添加到yc字典中
        h = entropy(yc)#计算熵
        h_y_given_x += (len(ys) / total) * h

    ig = h_y - h_y_given_x#计算信息增益
    return h_y, h_y_given_x, ig, y_counts, {x: {y: ys.count(y) for y in set(ys)} for x, ys in x_to_y.items()}


# Required function per assignment
def info_gain(featureAttributeValues, classAttributeValues, classLabels):#计算信息增益
    """
    Compute information gain IG(Y; X) for splitting on feature X.

    Parameters:
    - featureAttributeValues: iterable of feature values X (categorical recommended)
    - classAttributeValues: iterable of class labels Y (same length as feature)
    - classLabels: iterable of possible class labels (e.g., ["Yes", "No"]) used to stabilize entropy

    Returns:
    - float: information gain H(Y) - H(Y|X)
    """
    X = list(featureAttributeValues)#将特征列数据转换为列表
    Y = list(classAttributeValues)#将目标列数据转换为列表
    if len(X) != len(Y):#如果特征列数据和目标列数据长度不一致，抛出异常
        raise ValueError("featureAttributeValues and classAttributeValues must have the same length")

    labels = list(dict.fromkeys(classLabels)) if classLabels else sorted({y for y in Y if y is not None})

    # H(Y)
    y_counts = {lbl: 0 for lbl in labels}#创建一个空字典
    for y in Y:
        if y in y_counts:
            y_counts[y] += 1#将目标列数据添加到y_counts字典中
        else:
            # include unseen labels if not provided
            y_counts.setdefault(y, 0)
            y_counts[y] += 1#将目标列数据添加到y_counts字典中
    h_y = entropy(y_counts)#计算熵

    # H(Y|X)
    from collections import defaultdict
    x_to_y = defaultdict(list)#创建一个空字典
    for x, y in zip(X, Y):
        x_to_y[x].append(y)#将属性列数据和目标列数据添加到x_to_y字典中
    total = len(Y)
    h_y_given_x = 0.0
    for x, ys in x_to_y.items():
        yc = {lbl: 0 for lbl in labels}#创建一个空字典
        for y in ys:
            if y in yc:
                yc[y] += 1#将目标列数据添加到yc字典中
            else:
                yc.setdefault(y, 0)#如果目标列数据不存在，则添加到yc字典中
                yc[y] += 1#将目标列数据添加到yc字典中
        h = entropy(yc)#计算熵
        h_y_given_x += (len(ys) / total) * h#计算H(Y|X)
    return h_y - h_y_given_x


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


def calculate_all_information_gains(data_path: str, target_col: str):
    """计算所有特征列相对于目标列的信息增益"""
    # 读取所有数据
    data = read_all_columns(data_path, target_col)
    
    if not data:
        print("没有找到数据")
        return
    
    # 获取所有列名（除了目标列）
    all_columns = list(data[0].keys())
    feature_columns = [col for col in all_columns if col != target_col]
    
    print(f"数据集包含 {len(data)} 行数据")
    print(f"特征列: {feature_columns}")
    print(f"目标列: {target_col}")
    print("=" * 60)
    
    # 获取目标列的所有可能值
    target_values = [normalize_label(row[target_col]) for row in data if row[target_col] is not None]
    unique_targets = list(set(target_values))
    
    print(f"目标列的唯一值: {unique_targets}")
    print("=" * 60)
    
    # 计算每个特征列的信息增益
    results = []
    
    for feature_col in feature_columns:
        try:
            # 提取特征值和目标值
            feature_values = [str(row[feature_col]).strip() if row[feature_col] is not None else "" for row in data]
            target_values = [normalize_label(row[target_col]) for row in data if row[target_col] is not None]
            
            # 确保长度一致
            min_len = min(len(feature_values), len(target_values))
            feature_values = feature_values[:min_len]
            target_values = target_values[:min_len]
            
            # 计算信息增益
            ig = info_gain(feature_values, target_values, unique_targets)
            results.append((feature_col, ig))
            
        except Exception as e:
            print(f"计算列 '{feature_col}' 的信息增益时出错: {e}")
            results.append((feature_col, 0.0))
    
    # 按信息增益降序排序
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("各列的信息增益 (按降序排列):")
    print("-" * 40)
    for i, (col_name, ig) in enumerate(results, 1):
        print(f"{i:2d}. {col_name:<20} : {ig:.6f}")
    
    print("=" * 60)
    print(f"最高信息增益的特征: {results[0][0]} (IG = {results[0][1]:.6f})")
    
    return results


def main():
    ap = argparse.ArgumentParser(description="Compute information gain for splitting on an attribute")
    ap.add_argument("--data", required=True, help="Path to dataset (.xlsx or .csv)")
    ap.add_argument("--attr", help="Attribute column name (e.g., Marital Status) - 如果指定则计算单个特征的信息增益")
    ap.add_argument("--target", required=True, help="Target column name (e.g., Defaulted)")
    ap.add_argument("--all", action="store_true", help="计算所有特征列的信息增益")
    ap.add_argument("--best", action="store_true", help="找到最佳分割属性（最大化信息增益）")
    ap.add_argument("--class-labels", nargs="+", help="类标签列表（用于 --best 选项，例如: --class-labels no dubious yes）")
    args = ap.parse_args()

    if args.best:
        # 找到最佳分割属性
        # 读取数据文件
        ext = os.path.splitext(args.data)[1].lower()
        if ext in ['.xlsx', '.xls', '.xlsm', '.xlsb']:
            dataTable = pd.read_excel(args.data)
        elif ext == '.csv':
            dataTable = pd.read_csv(args.data, encoding='utf-8')
        else:
            print(f"不支持的文件格式: {ext}")
            return
        
        # 获取类标签
        if args.class_labels:
            class_labels = args.class_labels
        else:
            # 如果没有指定，从数据中自动提取
            class_values = dataTable[args.target].dropna().unique().tolist()
            class_labels = [str(v).strip() for v in class_values]
            print(f"未指定 --class-labels，自动从数据中提取: {class_labels}")
        
        print(f"数据集: {args.data}")
        print(f"类属性: {args.target}")
        print(f"类标签: {class_labels}")
        print("-" * 60)
        
        result = best_split_attribute(dataTable, args.target, class_labels)
        print(f"最佳分割属性: {result}")
        
    elif args.all:
        # 计算所有列的信息增益
        calculate_all_information_gains(args.data, args.target)
    elif args.attr:
        # 计算单个特征的信息增益
        pairs = read_two_columns(args.data, args.attr, args.target)
        h_y, h_yx, ig, y_counts, cond_counts = information_gain(pairs)

        print(f"H(Y)        = {h_y:.6f}")
        print(f"H(Y|{args.attr}) = {h_yx:.6f}")
        print(f"IG({args.attr}) = {ig:.6f}")
        print("Y counts:", y_counts)
        print(f"Conditional Y counts by {args.attr}:")
        for x, yc in cond_counts.items():
            print(f"  {x}: {yc}")
    else:
        print("请指定以下选项之一：")
        print("  --best: 找到最佳分割属性")
        print("  --attr <属性名>: 计算单个特征的信息增益")
        print("  --all: 计算所有特征列的信息增益")


if __name__ == "__main__":
    main()


