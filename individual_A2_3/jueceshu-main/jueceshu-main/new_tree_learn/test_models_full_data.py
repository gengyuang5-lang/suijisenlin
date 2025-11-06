"""
使用完整数据集测试决策树和随机森林（不分割，用于小数据集）
"""
import os
import pickle
from simple_tree import SimpleDecisionTree, SimpleRandomForest
import openpyxl
import csv
from collections import Counter

def load_data(data_path, target_col, id_column=None):
    """加载数据"""
    ext = os.path.splitext(data_path)[1].lower()
    rows = []
    
    if ext in [".xlsx", ".xlsm", ".xlsb", ".xls"]:
        wb = openpyxl.load_workbook(data_path, data_only=True)
        ws = wb.active
        header = [str(c.value).strip() if c.value is not None else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
        for r in ws.iter_rows(min_row=2, values_only=True):
            row = {header[i]: r[i] for i in range(len(header))}
            rows.append(row)
    else:
        with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    
    if not rows or target_col not in rows[0]:
        raise ValueError(f"Target column '{target_col}' not found.")
    
    # 构建 X 和 y
    drop_col = id_column.strip() if id_column else None
    X = []
    y = []
    
    for row in rows:
        label_raw = row.get(target_col)
        if label_raw is None:
            continue
        
        label_str = str(label_raw).strip()
        label_lower = label_str.lower()
        
        if label_lower in ("yes", "y", "1", "true"):
            label_norm = "Yes"
        elif label_lower in ("no", "n", "0", "false"):
            label_norm = "No"
        elif label_lower in ("dubious", "doubtful", "uncertain"):
            label_norm = "Dubious"
        else:
            label_norm = label_str
        
        feat = {k: v for k, v in row.items() if k != target_col}
        if drop_col and drop_col in feat:
            feat.pop(drop_col)
        X.append(feat)
        y.append(label_norm)
    
    return X, y

def calculate_accuracy(y_true, y_pred):
    """计算准确率"""
    if len(y_true) == 0:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return (correct / len(y_true)) * 100

def main():
    data_path = 'ID.xlsx'
    target_col = 'Defaulted'
    
    print("=" * 80)
    print("使用完整数据集测试模型")
    print("=" * 80)
    
    # 加载数据
    X, y = load_data(data_path, target_col, id_column='ID')
    print(f"总样本数: {len(X)}")
    print(f"特征数: {len(X[0]) if X else 0}")
    print(f"类别分布: {Counter(y)}")
    print(f"特征列: {list(X[0].keys()) if X else []}")
    
    if len(X) < 3:
        print("警告: 数据集太小，无法进行有效的训练和测试")
        return
    
    # 训练决策树
    print("\n" + "=" * 80)
    print("训练决策树（使用完整数据集）...")
    print("=" * 80)
    dt = SimpleDecisionTree(
        max_depth=5,
        min_samples_leaf=1,
        random_state=42
    )
    dt.fit(X, y)
    dt_pred = dt.predict(X)
    dt_accuracy = calculate_accuracy(y, dt_pred)
    print(f"决策树准确率（训练集）: {dt_accuracy:.2f}%")
    print(f"预测结果: {dt_pred}")
    print(f"真实标签: {y}")
    
    # 训练随机森林
    print("\n" + "=" * 80)
    print("训练随机森林（使用完整数据集）...")
    print("=" * 80)
    rf = SimpleRandomForest(
        n_estimators=30,
        max_depth=5,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42
    )
    rf.fit(X, y)
    rf_pred = rf.predict(X)
    rf_accuracy = calculate_accuracy(y, rf_pred)
    print(f"随机森林准确率（训练集）: {rf_accuracy:.2f}%")
    print(f"预测结果: {rf_pred}")
    print(f"真实标签: {y}")
    
    # 对比结果
    print("\n" + "=" * 80)
    print("模型对比结果")
    print("=" * 80)
    print(f"决策树准确率:     {dt_accuracy:.2f}%")
    print(f"随机森林准确率:   {rf_accuracy:.2f}%")
    improvement = rf_accuracy - dt_accuracy
    print(f"准确率提升:       {improvement:+.2f}%")
    
    if dt_accuracy > 0:
        improvement_ratio = (improvement / dt_accuracy * 100)
        print(f"提升比例:         {improvement_ratio:+.2f}%")
    else:
        if rf_accuracy > 0:
            print(f"提升比例:         随机森林从0%提升到{rf_accuracy:.2f}%")
        else:
            print(f"提升比例:         两个模型准确率都为0%，需要检查数据或模型")
    
    # 详细对比
    print("\n" + "-" * 80)
    print("详细预测对比:")
    print("-" * 80)
    for i, (true, dt_p, rf_p) in enumerate(zip(y, dt_pred, rf_pred)):
        dt_ok = "[OK]" if true == dt_p else "[X]"
        rf_ok = "[OK]" if true == rf_p else "[X]"
        print(f"样本 {i+1}: 真实={true:8s} | 决策树={dt_p:8s} {dt_ok} | 随机森林={rf_p:8s} {rf_ok}")

if __name__ == "__main__":
    main()

