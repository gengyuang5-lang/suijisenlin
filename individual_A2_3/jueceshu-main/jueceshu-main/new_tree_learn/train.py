import argparse
import os
from typing import List, Optional
from simple_tree import SimpleDecisionTree
import openpyxl
import csv


def infer_column_types_dict(rows: List[dict], target: str) -> (List[str], List[str]):#推断列类型
    if not rows:
        return [], []
    feature_cols = [c for c in rows[0].keys() if c != target]#特征列
    cat_cols: List[str] = []
    num_cols: List[str] = []
    for c in feature_cols:
        # simple numeric detection
        def is_num(v):#判断是否为数值
            try:
                float(v)
                return True
            except Exception:
                return False
        vals = [r.get(c) for r in rows if r.get(c) is not None]#获取特征列数据
        if vals and all(is_num(v) for v in vals):
            num_cols.append(c)#数值列
        else:
            cat_cols.append(c)#分类列
    return num_cols, cat_cols


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]):#构建预处理器
    return None


def main():
    parser = argparse.ArgumentParser(description="Train a Decision Tree for bank loan default classification")#训练决策树
    parser.add_argument("--data", required=True, help="Path to CSV dataset containing features and target column")
    parser.add_argument("--target", required=True, help="Target column name (e.g., default)")
    parser.add_argument("--model_out", default="model.joblib", help="Output path for the trained model")
    parser.add_argument("--max_depth", type=int, default=None, help="Max depth of the decision tree")
    parser.add_argument("--min_samples_leaf", type=int, default=1, help="Min samples per leaf")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    parser.add_argument("--export_text", default=None, help="Optional path to save text view of the tree")
    parser.add_argument("--id_column", default=None, help="Optional column to drop from features (e.g., ID)")
    parser.add_argument("--drop_unknown_labels", action="store_true", help="Drop rows whose target label is not recognized as Yes/No")
    args = parser.parse_args()

    # Load data by extension (pure python)
    data_path = args.data
    ext = os.path.splitext(data_path)[1].lower()#文件扩展名
    rows = []
    if ext in [".xlsx", ".xlsm", ".xlsb", ".xls"]:
        wb = openpyxl.load_workbook(data_path, data_only=True)
        wb = openpyxl.load_workbook(data_path, data_only=True)#加载工作簿
        ws = wb.active
        header = [str(c.value).strip() if c.value is not None else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]#获取表头
        for r in ws.iter_rows(min_row=2, values_only=True):
            row = {header[i]: r[i] for i in range(len(header))}
            rows.append(row)
    else:
        with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)#读取CSV文件
            for row in reader:
                rows.append(row)
    if not rows or args.target not in rows[0]:
        raise ValueError(f"Target column '{args.target}' not found.")

    # Build X/y with optional ID drop and label normalization
    drop_col = args.id_column.strip() if args.id_column else None#获取ID列 去除首尾空白字符
    X = []
    y = []
    dropped_unknown = 0
    for row in rows:
        label_raw = row.get(args.target)#获取目标列数据
        label_str = str(label_raw).strip().lower() if label_raw is not None else ""
        if label_str in ("yes", "y", "1", "true"):#如果目标列数据为是
            label_norm = "Yes"
        elif label_str in ("no", "n", "0", "false"):#如果目标列数据为否
            label_norm = "No"
        else:
            if args.drop_unknown_labels:#如果需要删除未知标签
                dropped_unknown += 1
                continue
            label_norm = label_raw
        feat = {k: v for k, v in row.items() if k != args.target}#获取特征列数据
        if drop_col and drop_col in feat:#如果需要删除ID列
            feat.pop(drop_col)
        X.append(feat)
        y.append(label_norm)
    if dropped_unknown:#如果删除未知标签
        print(f"Dropped rows with unknown labels: {dropped_unknown}")

    # stratified random split (no sklearn)
    def stratified_split(X_list, y_list, test_size: float, random_state: int):#分层随机分割
        from collections import defaultdict
        import random

        rng = random.Random(random_state)#随机数生成器
        label_to_indices = defaultdict(list)
        for i, yy in enumerate(y_list):
            label_to_indices[yy].append(i)#将目标列数据添加到label_to_indices字典中 目标列数据为键，索引为值

        test_indices = []
        train_indices = []
        for _, indices in label_to_indices.items():
            rng.shuffle(indices)#随机打乱
            k = max(1, int(len(indices) * test_size)) if len(indices) > 0 else 0
            test_indices.extend(indices[:k])#将test_indices列表扩展    
            train_indices.extend(indices[k:])

        # If one of the splits becomes empty due to tiny data, fall back to tail split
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

    X_train, X_test, y_train, y_test = stratified_split(X, y, args.test_size, args.random_state)

    model = SimpleDecisionTree(max_depth=args.max_depth, min_samples_leaf=args.min_samples_leaf, random_state=args.random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = (sum(1 for a, b in zip(y_pred, y_test) if a == b) / len(y_test)) if y_test else float('nan')
    print(f"Accuracy: {acc:.4f}")
    from collections import Counter
    print("Train size:", len(y_train), "Test size:", len(y_test))
    print("Train label distribution:", Counter(y_train))
    print("Test  label distribution:", Counter(y_test))
    cm = Counter(zip(y_test, y_pred))
    print("Confusion Pairs (y_true, y_pred) -> count:")
    for k, v in cm.items():
        print(k, "->", v)

    import pickle
    with open(args.model_out, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {args.model_out}")

    if args.export_text:
        tree_text = model.export_text()
        with open(args.export_text, "w", encoding="utf-8") as f:
            f.write(tree_text)
        print(f"Tree text exported to: {args.export_text}")


if __name__ == "__main__":
    main()


