from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import math


@dataclass
class TreeNode:#树节点
    is_leaf: bool
    prediction: Optional[Any] = None
    feature: Optional[str] = None
    threshold: Optional[float] = None#决策边界（max基尼增益）
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    def to_dict(self) -> Dict[str, Any]:
        if self.is_leaf:
            return {"leaf": True, "prediction": self.prediction}
        return {
            "leaf": False,
            "feature": self.feature,
            "threshold": self.threshold,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None,
        }


def unique(values: List[Any]) -> List[Any]:
    seen = set()#去重
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)#记录已经出现的值
            out.append(v)#记录去重后的值
    return out


def gini_impurity(y: List[Any]) -> float:#基尼不纯度
    n = len(y)
    if n == 0:
        return 0.0
    counts: Dict[Any, int] = {}
    for v in y:
        counts[v] = counts.get(v, 0) + 1
    return 1.0 - sum((c / n) ** 2 for c in counts.values())
    #Gini = 1 − Σ p_k²，p_k为第k个类别的概率
    #Gini越小，数据集的纯度越高


def best_split_numeric(x: List[float], y: List[Any]) -> Optional[Tuple[float, float]]:
    pairs = sorted(zip(x, y), key=lambda t: t[0])#按x排序
    x_sorted = [a for a, _ in pairs]#属性列数据
    y_sorted = [b for _, b in pairs]#目标列数据
    uniq = unique(x_sorted)#去重
    if len(uniq) <= 1:
        return None
    thresholds = [(uniq[i] + uniq[i + 1]) / 2.0 for i in range(len(uniq) - 1)]#阈值
    parent = gini_impurity(y_sorted)#基尼不纯度
    best_gain = -1.0
    best_thr = None
    for thr in thresholds:
        y_left = [yv for xv, yv in zip(x_sorted, y_sorted) if xv <= thr]#左子树 目标列数据
        y_right = [yv for xv, yv in zip(x_sorted, y_sorted) if xv > thr]#右子树 目标列数据
        if not y_left or not y_right:#如果左子树或右子树为空，跳过
            continue
        impurity = (len(y_left) * gini_impurity(y_left) + len(y_right) * gini_impurity(y_right)) / len(y_sorted)#基尼不纯度
        gain = parent - impurity
        if gain > best_gain:#信息增益
            best_gain = gain
            best_thr = thr
    if best_thr is None:#如果阈值为空，返回None
        return None
    return best_thr, best_gain


class SimpleDecisionTree:#简单决策树
    def __init__(self, max_depth: Optional[int] = None, min_samples_leaf: int = 1, random_state: int = 42) -> None:
        self.max_depth = max_depth#最大深度
        self.min_samples_leaf = int(min_samples_leaf)#最小样本数
        self.random_state = int(random_state)
        self.root: Optional[TreeNode] = None#根节点
        self.feature_names_: List[str] = []
        self._label_maps: Dict[str, Dict[Any, int]] = {}#标签映射

    def fit(self, X_rows: List[Dict[str, Any]], y: List[Any]) -> "SimpleDecisionTree":#训练
        self.feature_names_ = list(X_rows[0].keys()) if X_rows else []
        # Basic NA + label encoding
        cols = self.feature_names_
        # 构建标签映射 非数值
        # build label maps for non-numeric
        for c in cols:
            # detect numeric
            def is_num(v: Any) -> bool:
                try:
                    float(v)
                    return True
                except Exception:
                    return False
            if not all(is_num(row.get(c)) for row in X_rows if row.get(c) is not None):
                uniques = unique([row.get(c, "") for row in X_rows])#去重
                self._label_maps[c] = {v: i for i, v in enumerate(uniques)}
        X_num: List[List[float]] = []
        for row in X_rows:
            vec: List[float] = []#创建一个空列表
            for c in cols:
                v = row.get(c)
                if c in self._label_maps:
                    vec.append(float(self._label_maps[c].get(v, -1)))#将标签映射添加到vec列表中
                else:
                    try:
                        vec.append(float(v) if v is not None else 0.0)#将数值添加到vec列表中
                    except Exception:
                        vec.append(0.0)
            X_num.append(vec)#将vec列表添加到X_num列表中
        self.root = self._build_tree(X_num, y, cols, 0, feature_subset=None)
        return self

    def _build_tree(self, X: List[List[float]], y: List[Any], features: List[str], depth: int, feature_subset: Optional[List[int]] = None) -> TreeNode:
        if len(unique(y)) == 1:#如果目标列数据唯一，返回叶节点
            return TreeNode(is_leaf=True, prediction=y[0])
        if self.max_depth is not None and depth >= self.max_depth:#如果最大深度达到，返回叶节点
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        if len(X) <= self.min_samples_leaf:#如果样本数小于最小样本数，返回叶节点
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        
        # 如果指定了特征子集，只考虑这些特征
        feature_indices = feature_subset if feature_subset is not None else list(range(len(features)))
        
        best_gain = -1.0#最佳信息增益
        best_j = None
        best_thr = None
        for j in feature_indices:
            split = best_split_numeric([row[j] for row in X], y)#最佳分割
            if not split:
                continue
            thr, gain = split#阈值，信息增益
            if gain > best_gain:
                best_gain = gain
                best_j = j#最佳特征 下标 
                best_thr = thr
        if best_j is None or best_gain <= 0:
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        left_X, left_y, right_X, right_y = [], [], [], []
        for row, yy in zip(X, y):
            if row[best_j] <= best_thr:
                left_X.append(row)
                left_y.append(yy)
            else:
                right_X.append(row)
                right_y.append(yy)
        return TreeNode(
            is_leaf=False,
            feature=features[best_j],
            threshold=float(best_thr),
            left=self._build_tree(left_X, left_y, features, depth + 1, feature_subset),
            right=self._build_tree(right_X, right_y, features, depth + 1, feature_subset),
        )

    def _majority(self, y: List[Any]) -> Any:
        counts: Dict[Any, int] = {}
        for v in y:
            counts[v] = counts.get(v, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def predict(self, X_rows: List[Dict[str, Any]]) -> List[Any]:
        preds: List[Any] = []
        for row in X_rows:
            vec: Dict[str, float] = {}
            for c in self.feature_names_:
                v = row.get(c)
                if c in self._label_maps:
                    vec[c] = float(self._label_maps[c].get(v, -1))
                else:
                    try:
                        vec[c] = float(v) if v is not None else 0.0
                    except Exception:
                        vec[c] = 0.0
            preds.append(self._predict_row(vec))
        return preds

    def _predict_row(self, row: Dict[str, float]) -> Any:
        n = self.root
        while n and not n.is_leaf:
            if row.get(n.feature, 0.0) <= float(n.threshold):
                n = n.left
            else:
                n = n.right
        return n.prediction if n else None

    def export_text(self) -> str:
        def rec(n: TreeNode, d: int) -> List[str]:
            ind = "  " * d
            if n.is_leaf:
                return [f"{ind}Leaf -> predict {n.prediction}"]
            out = [f"{ind}if {n.feature} <= {n.threshold:.6g}:"]
            out += rec(n.left, d + 1)
            out += [f"{ind}else:"]
            out += rec(n.right, d + 1)
            return out
        return "(empty tree)" if not self.root else "\n".join(rec(self.root, 0))


class SimpleRandomForest:
    """随机森林分类器"""
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 1,
        max_features: Optional[Union[int, float, str]] = "sqrt",
        random_state: int = 42,
        bootstrap: bool = True
    ) -> None:
        """
        参数:
        - n_estimators: 树的数量
        - max_depth: 树的最大深度
        - min_samples_leaf: 叶节点的最小样本数
        - max_features: 每次分割时考虑的特征数
            - "sqrt": sqrt(总特征数)
            - "log2": log2(总特征数)
            - int: 固定数量
            - float: 总特征数的比例
        - random_state: 随机种子
        - bootstrap: 是否使用Bootstrap采样
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.bootstrap = bootstrap
        self.trees: List[SimpleDecisionTree] = []
        self.feature_names_: List[str] = []
        self._label_maps: Dict[str, Dict[Any, int]] = {}
        self._rng = None

    def fit(self, X_rows: List[Dict[str, Any]], y: List[Any]) -> "SimpleRandomForest":
        """训练随机森林"""
        import random
        self._rng = random.Random(self.random_state)
        
        if not X_rows:
            return self
        
        self.feature_names_ = list(X_rows[0].keys())
        n_features = len(self.feature_names_)
        
        # 计算每次分割时考虑的特征数
        if self.max_features == "sqrt":
            n_features_to_use = max(1, int(math.sqrt(n_features)))
        elif self.max_features == "log2":
            n_features_to_use = max(1, int(math.log2(n_features))) if n_features > 1 else 1
        elif isinstance(self.max_features, float):
            n_features_to_use = max(1, int(n_features * self.max_features))
        elif isinstance(self.max_features, int):
            n_features_to_use = min(self.max_features, n_features)
        else:
            n_features_to_use = n_features
        
        # 训练多棵树
        for i in range(self.n_estimators):
            # Bootstrap采样
            if self.bootstrap:
                n_samples = len(X_rows)
                indices = [self._rng.randint(0, n_samples - 1) for _ in range(n_samples)]
                X_boot = [X_rows[j] for j in indices]
                y_boot = [y[j] for j in indices]
            else:
                X_boot = X_rows
                y_boot = y
            
            # 为每棵树随机选择特征子集
            feature_indices = list(range(n_features))
            self._rng.shuffle(feature_indices)
            selected_feature_indices = sorted(feature_indices[:n_features_to_use])
            selected_features = [self.feature_names_[idx] for idx in selected_feature_indices]
            
            # 创建只包含选定特征的数据
            X_boot_subset = []
            for row in X_boot:
                subset_row = {feat: row[feat] for feat in selected_features}
                X_boot_subset.append(subset_row)
            
            # 创建并训练决策树（只使用选定的特征）
            tree = SimpleDecisionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state + i
            )
            tree.fit(X_boot_subset, y_boot)
            
            self.trees.append(tree)
        
        return self
    
    def predict(self, X_rows: List[Dict[str, Any]]) -> List[Any]:
        """使用投票机制进行预测"""
        from collections import Counter
        
        all_predictions = []
        for tree in self.trees:
            # 只使用树训练时使用的特征
            X_subset = []
            for row in X_rows:
                subset_row = {feat: row.get(feat) for feat in tree.feature_names_}
                X_subset.append(subset_row)
            preds = tree.predict(X_subset)
            all_predictions.append(preds)
        
        # 对每个样本，收集所有树的预测，然后投票
        final_predictions = []
        for i in range(len(X_rows)):
            votes = [preds[i] for preds in all_predictions]
            # 多数投票
            counter = Counter(votes)
            final_predictions.append(counter.most_common(1)[0][0])
        
        return final_predictions


