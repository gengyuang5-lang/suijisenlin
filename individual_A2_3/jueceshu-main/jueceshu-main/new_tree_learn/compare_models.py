"""
对比决策树和随机森林的准确率
"""
import argparse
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
            continue  # 跳过空标签
        
        label_str = str(label_raw).strip()
        label_lower = label_str.lower()
        
        # 标准化标签
        if label_lower in ("yes", "y", "1", "true"):
            label_norm = "Yes"
        elif label_lower in ("no", "n", "0", "false"):
            label_norm = "No"
        elif label_lower in ("dubious", "doubtful", "uncertain"):
            label_norm = "Dubious"
        else:
            # 保持原始值，但去除首尾空格
            label_norm = label_str
        
        feat = {k: v for k, v in row.items() if k != target_col}
        if drop_col and drop_col in feat:
            feat.pop(drop_col)
        X.append(feat)
        y.append(label_norm)
    
    return X, y

def stratified_split(X_list, y_list, test_size: float, random_state: int):
    """分层随机分割"""
    from collections import defaultdict
    import random

    rng = random.Random(random_state)
    label_to_indices = defaultdict(list)
    for i, yy in enumerate(y_list):
        label_to_indices[yy].append(i)

    test_indices = []
    train_indices = []
    for _, indices in label_to_indices.items():
        rng.shuffle(indices)
        k = max(1, int(len(indices) * test_size)) if len(indices) > 0 else 0
        test_indices.extend(indices[:k])
        train_indices.extend(indices[k:])

    if not test_indices or not train_indices:
        n = len(X_list)
        k = max(1, int(n * test_size))
        perm = list(range(n))
        rng.shuffle(perm)
        test_indices = perm[:k]
        train_indices = perm[k:]

    X_train_ = [X_list[i] for i in train_indices]
    X_test_ = [X_list[i] for i in test_indices]
    y_train_ = [y_list[i] for i in train_indices]
    y_test_ = [y_list[i] for i in test_indices]
    return X_train_, X_test_, y_train_, y_test_

def calculate_accuracy(y_true, y_pred):
    """计算准确率"""
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return (correct / len(y_true)) * 100 if y_true else 0.0

def main():
    parser = argparse.ArgumentParser(description="对比决策树和随机森林的准确率")
    parser.add_argument("--data", required=True, help="数据文件路径")
    parser.add_argument("--target", required=True, help="目标列名")
    parser.add_argument("--id_column", default=None, help="ID列（可选）")
    parser.add_argument("--test_size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--random_state", type=int, default=42, help="随机种子")
    parser.add_argument("--max_depth", type=int, default=None, help="最大深度")
    parser.add_argument("--min_samples_leaf", type=int, default=1, help="最小叶节点样本数")
    parser.add_argument("--n_estimators", type=int, default=50, help="随机森林的树数量")
    parser.add_argument("--max_features", default="sqrt", help="随机森林的特征数（sqrt/log2/int/float）")
    args = parser.parse_args()
    
    # 加载数据
    print("=" * 80)
    print("加载数据...")
    print("=" * 80)
    X, y = load_data(args.data, args.target, args.id_column)
    print(f"总样本数: {len(X)}")
    print(f"特征数: {len(X[0]) if X else 0}")
    print(f"类别分布: {Counter(y)}")
    
    # 分割数据
    X_train, X_test, y_train, y_test = stratified_split(X, y, args.test_size, args.random_state)
    print(f"\n训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    
    # 检查数据是否足够
    if len(X_train) < 3:
        print("警告: 训练集太小，可能影响模型性能")
    if len(X_test) < 1:
        print("警告: 测试集太小，无法准确评估模型")
        return
    
    print(f"训练集类别分布: {Counter(y_train)}")
    print(f"测试集类别分布: {Counter(y_test)}")
    
    # 训练决策树
    print("\n" + "=" * 80)
    print("训练决策树...")
    print("=" * 80)
    dt = SimpleDecisionTree(
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state
    )
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_accuracy = calculate_accuracy(y_test, dt_pred)
    print(f"决策树准确率: {dt_accuracy:.2f}%")
    
    # 调试信息
    if dt_accuracy == 0 and len(y_test) > 0:
        print(f"  调试: 测试集真实标签: {y_test}")
        print(f"  调试: 决策树预测标签: {dt_pred}")
        print(f"  调试: 匹配数量: {sum(1 for a, b in zip(y_test, dt_pred) if a == b)}/{len(y_test)}")
    
    # 训练随机森林
    print("\n" + "=" * 80)
    print("训练随机森林...")
    print("=" * 80)
    
    # 解析 max_features
    if args.max_features == "sqrt" or args.max_features == "log2":
        max_features = args.max_features
    elif args.max_features.replace('.', '').isdigit():
        if '.' in args.max_features:
            max_features = float(args.max_features)
        else:
            max_features = int(args.max_features)
    else:
        max_features = "sqrt"
    
    rf = SimpleRandomForest(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=max_features,
        random_state=args.random_state
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_accuracy = calculate_accuracy(y_test, rf_pred)
    print(f"随机森林准确率: {rf_accuracy:.2f}%")
    
    # 调试信息
    if rf_accuracy == 0 and len(y_test) > 0:
        print(f"  调试: 测试集真实标签: {y_test}")
        print(f"  调试: 随机森林预测标签: {rf_pred}")
        print(f"  调试: 匹配数量: {sum(1 for a, b in zip(y_test, rf_pred) if a == b)}/{len(y_test)}")
    
    # 对比结果
    print("\n" + "=" * 80)
    print("模型对比结果")
    print("=" * 80)
    print(f"决策树准确率:     {dt_accuracy:.2f}%")
    print(f"随机森林准确率:   {rf_accuracy:.2f}%")
    improvement = rf_accuracy - dt_accuracy
    print(f"准确率提升:       {improvement:+.2f}%")
    
    # 修复除零错误
    if dt_accuracy > 0:
        improvement_ratio = (improvement / dt_accuracy * 100)
        print(f"提升比例:         {improvement_ratio:+.2f}%")
    else:
        if rf_accuracy > 0:
            print(f"提升比例:         随机森林从0%提升到{rf_accuracy:.2f}%")
        else:
            print(f"提升比例:         两个模型准确率都为0%，需要检查数据或模型")
    
    # 混淆矩阵对比
    print("\n" + "-" * 80)
    print("决策树混淆矩阵:")
    print("-" * 80)
    dt_cm = Counter(zip(y_test, dt_pred))
    for k, v in sorted(dt_cm.items()):
        print(f"  {k[0]} -> {k[1]}: {v}")
    
    print("\n" + "-" * 80)
    print("随机森林混淆矩阵:")
    print("-" * 80)
    rf_cm = Counter(zip(y_test, rf_pred))
    for k, v in sorted(rf_cm.items()):
        print(f"  {k[0]} -> {k[1]}: {v}")
    
    # 保存模型
    print("\n" + "=" * 80)
    print("保存模型...")
    print("=" * 80)
    with open('model_dt.pkl', 'wb') as f:
        pickle.dump(dt, f)
    print("决策树模型已保存: model_dt.pkl")
    
    with open('model_rf.pkl', 'wb') as f:
        pickle.dump(rf, f)
    print("随机森林模型已保存: model_rf.pkl")

if __name__ == "__main__":
    main()

