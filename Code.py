import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import confusion_matrix
from sklearn.utils.validation import check_X_y
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import kneighbors_graph
from scipy.sparse import lil_matrix, diags
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def calculate_gmean(y_true, y_pred):
    """
    计算G-Mean
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    return np.sqrt(sensitivity * specificity)


class OverSampler:
    """
    动态过采样模块，使用GMM对少数类别样本进行聚类，然后在每个簇内生成合成样本
    """

    def __init__(self, random_state=42):
        """
        初始化过采样器
        """
        self.random_state = random_state

    def _determine_optimal_clusters(self, X):
        """
        使用BIC确定最佳聚类数量
        """
        min_clusters = 2
        max_clusters = min(10, len(X) - 1)
        best_bic = np.inf
        optimal_clusters = 2

        for n_components in range(min_clusters, max_clusters + 1):
            gmm = GaussianMixture(n_components=n_components, random_state=self.random_state)
            gmm.fit(X)
            bic = gmm.bic(X)
            if bic < best_bic:
                best_bic = bic
                optimal_clusters = n_components

        return optimal_clusters

    def _generate_synthetic_samples(self, minority_data, cluster_labels, n_samples_needed):
        """
        生成新的少数类别样本
        """
        synthetic_samples = []
        random_generator = np.random.default_rng(self.random_state)

        for cluster_id in np.unique(cluster_labels):
            cluster_data = minority_data[cluster_labels == cluster_id]
            if len(cluster_data) < 2:
                continue

            cluster_ratio = len(cluster_data) / len(minority_data)
            n_cluster_samples = int(n_samples_needed * cluster_ratio)

            for _ in range(n_cluster_samples):
                idx1, idx2 = random_generator.choice(len(cluster_data), 2, replace=False)
                alpha = random_generator.uniform()
                new_sample = cluster_data[idx1] + alpha * (cluster_data[idx2] - cluster_data[idx1])
                synthetic_samples.append(new_sample)

        if len(synthetic_samples) == 0:
            return np.empty((0, minority_data.shape[1]))

        return np.array(synthetic_samples)[:n_samples_needed]

    def fit_resample(self, X, y):
        """
        执行动态过采样
        """
        X, y = check_X_y(X, y)
        classes = np.unique(y)
        majority_class = max(classes, key=lambda c: np.sum(y == c))
        minority_class = min(classes, key=lambda c: np.sum(y == c))

        X_minority, X_majority = X[y == minority_class], X[y == majority_class]
        samples_to_generate = len(X_majority) - len(X_minority)

        if samples_to_generate <= 0:
            return X, y

        optimal_clusters = self._determine_optimal_clusters(X_minority)
        gmm = GaussianMixture(n_components=optimal_clusters, random_state=self.random_state)
        cluster_assignments = gmm.fit_predict(X_minority)

        synthetic_features = self._generate_synthetic_samples(X_minority, cluster_assignments, samples_to_generate)

        if len(synthetic_features) == 0:
            return X, y

        synthetic_labels = np.full(len(synthetic_features), minority_class)

        return np.vstack([X, synthetic_features]), np.concatenate([y, synthetic_labels])


def construct_graph_laplacian(X, y):
    """
    构建图拉普拉斯矩阵，用于局部保持投影
    """
    n_samples = len(X)
    adjacency_matrix = lil_matrix((n_samples, n_samples))

    classes = np.unique(y)
    k_neighbors = 5  # K近邻稀疏图的近邻数量
    rho = 1.0  # 高斯核带宽，默认为1
    for class_label in classes:
        class_indices = np.where(y == class_label)[0]
        X_class = X[class_indices]

        if len(class_indices) > 1:
            # 构建K近邻图
            knn_graph = kneighbors_graph(
                X_class, n_neighbors=min(k_neighbors, len(class_indices) - 1),
                mode='distance', include_self=False
            )
            # 应用高斯核函数
            knn_graph.data = np.exp(-(knn_graph.data ** 2) / rho)
            # 对称化邻接矩阵
            symmetric_graph = knn_graph.maximum(knn_graph.T)

            rows, cols = symmetric_graph.nonzero()
            adjacency_matrix[class_indices[rows], class_indices[cols]] = symmetric_graph.data

    adjacency_matrix = adjacency_matrix.tocsr()
    degree_matrix = diags(adjacency_matrix.sum(axis=1).A.ravel(), format='csr')
    laplacian_matrix = degree_matrix - adjacency_matrix

    return adjacency_matrix, laplacian_matrix


def compute_lda_matrices(X, y):
    """
    计算类间散度矩阵和类内散度矩阵，对局部保持投影的目标函数进行类别信息增强
    """
    classes = np.unique(y)
    n_features = X.shape[1]
    between_class_scatter = np.zeros((n_features, n_features))
    within_class_scatter = np.zeros((n_features, n_features))

    overall_mean = np.mean(X, axis=0)

    for class_label in classes:
        X_class = X[y == class_label]
        n_class_samples = X_class.shape[0]
        class_mean = np.mean(X_class, axis=0)

        # 计算类间散度
        between_class_scatter += n_class_samples * np.outer(
            (class_mean - overall_mean), (class_mean - overall_mean)
        )

        # 计算类内散度
        within_class_scatter += (X_class - class_mean).T @ (X_class - class_mean)

    return between_class_scatter, within_class_scatter


def compute_lda_enhanced_projection(X, y, laplacian_matrix):
    """
    计算LDA增强的投影矩阵，结合图拉普拉斯正则化
    """
    between_class_scatter, within_class_scatter = compute_lda_matrices(X, y)

    # 计算图正则化项
    if laplacian_matrix.shape[0] < 1000:
        graph_regularization = X.T @ laplacian_matrix.toarray() @ X
    else:
        graph_regularization = X.T @ (laplacian_matrix @ X)

    # 构建广义特征值问题
    alpha = 0.5  # 样本近邻目标项和类别信息目标项权重相等
    matrix_A = alpha * graph_regularization + (1 - alpha) * within_class_scatter
    matrix_B = alpha * np.eye(X.shape[1]) + (1 - alpha) * between_class_scatter

    # 求解广义特征值问题
    eigenvalues, eigenvectors = np.linalg.eigh(np.linalg.pinv(matrix_A) @ matrix_B)

    # 按特征值降序排序
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]

    # 二分类降至一维
    max_dimensions = len(np.unique(y)) - 1
    return eigenvectors[:, :max_dimensions]


def stump_predict(feature_matrix, dimension, threshold, inequality_direction):
    """
    决策树桩预测函数
    """
    predictions = np.ones(feature_matrix.shape[0])
    if inequality_direction == 'lt':
        predictions[feature_matrix[:, dimension] <= threshold] = -1.0
    else:
        predictions[feature_matrix[:, dimension] > threshold] = -1.0
    return predictions


def build_decision_stump(X, y, sample_weights):
    """
    构建最优决策树桩
    """
    n_samples, n_features = X.shape
    best_stump = {}
    best_predictions = np.zeros(n_samples)
    min_error = np.inf

    # 遍历所有特征和可能的阈值
    for feature_idx in range(n_features): # 遍历所有特征
        for threshold in np.unique(X[:, feature_idx]): # 遍历该特征的所有唯一值作为阈值
            for inequality in ('lt', 'gt'):
                predictions = stump_predict(X, feature_idx, threshold, inequality)
                errors = (predictions != y).astype(float)
                weighted_error = np.dot(sample_weights, errors)

                # 选择误差最小的配置
                if weighted_error < min_error:
                    min_error = weighted_error
                    best_stump = {
                        'feature_index': feature_idx,
                        'threshold': threshold,
                        'inequality': inequality
                    }
                    best_predictions = predictions.copy()

    return best_stump, min_error, best_predictions


def compute_dynamic_group_weights(confidence_scores, current_iteration, total_iterations, eta=1):
    """
    样本分组，重点关注边界组样本
    """
    mean_confidence = np.mean(confidence_scores)
    std_confidence = np.std(confidence_scores)

    lower_bound = max(0, mean_confidence - std_confidence)
    upper_bound = min(1, mean_confidence + std_confidence)

    # 将样本分为三组
    bins = [0, lower_bound, upper_bound, 1.0]
    groups = np.digitize(confidence_scores, bins) - 1
    groups = np.clip(groups, 0, 2)

    # 计算每组的平均置信度
    group_means = np.zeros(3)
    for group_id in range(3):
        group_mask = (groups == group_id)
        if np.any(group_mask):
            group_means[group_id] = confidence_scores[group_mask].mean()

    # 计算动态调整参数
    iteration_ratio = current_iteration / total_iterations
    alpha = np.tan((current_iteration - 1) * np.pi / (2 * total_iterations))
    beta = 1 / (1 + np.exp(-eta * (2 * iteration_ratio - 1)))

    # 计算组调整值
    delta = np.zeros(3)
    for group_id in range(3):
        if (group_means[group_id] < lower_bound) or (group_means[group_id] > upper_bound):
            delta[group_id] = alpha
        else:
            delta[group_id] = beta * alpha

    # 计算最终权重
    weights = 1.0 / (group_means + delta + 1e-8)
    return groups, weights / weights.sum()


def train_dynamic_ada_boost(X, y, n_estimators=30, random_state=42):
    """
    训练AdaBoost
    """
    classes = np.unique(y)
    positive_class, negative_class = classes[0], classes[1]
    y_encoded = np.where(y == positive_class, 1, -1)
    label_mapping = {1: positive_class, -1: negative_class}

    n_samples = X.shape[0]
    aggregated_estimates = np.zeros(n_samples)
    classifiers = []
    classifier_weights = []

    # 计算类别不平衡比率
    minority_class = classes[np.argmin(np.bincount(y))]
    majority_class = classes[np.argmax(np.bincount(y))]
    n_minority = sum(y == minority_class)
    n_majority = sum(y == majority_class)
    imbalance_ratio = n_majority / n_minority

    for iteration in range(1, n_estimators + 1):
        # 1. 计算当前样本的置信度分数
        probabilities = 1 / (1 + np.exp(-aggregated_estimates))
        correct_probs = np.where(y_encoded == 1, probabilities, 1 - probabilities)
        wrong_probs = 1 - correct_probs
        confidence_scores = 1 - (correct_probs - wrong_probs)
        confidence_scores = confidence_scores / 2.0

        # 2. 基于置信度进行动态采样
        groups, normalized_weights = compute_dynamic_group_weights(
            confidence_scores, iteration, n_estimators
        )

        # 确定目标采样数量
        target_samples = int(n_minority * 1.2) if imbalance_ratio > 4 else n_minority

        # 采样多数类样本
        majority_indices = np.where(y_encoded == -1)[0]
        minority_indices = np.where(y_encoded == 1)[0]
        majority_groups = groups[majority_indices]
        sampled_majority = []

        for group_id in range(3):
            group_indices = majority_indices[majority_groups == group_id]
            n_group_samples = int(target_samples * normalized_weights[group_id])

            if n_group_samples > 0 and len(group_indices) > 0:
                sampled = np.random.choice(
                    group_indices, n_group_samples,
                    replace=len(group_indices) < n_group_samples
                )
                sampled_majority.extend(sampled)

        # 处理采样不足的情况
        if len(sampled_majority) < target_samples:
            remaining = np.setdiff1d(majority_indices, sampled_majority)
            sampled_majority.extend(np.random.choice(
                remaining, target_samples - len(sampled_majority),
                replace=True
            ))

        # 3. 构建平衡的训练子集
        X_subset = np.vstack([X[sampled_majority], X[minority_indices]])
        y_subset = np.concatenate([y_encoded[sampled_majority], y_encoded[minority_indices]])

        # 4. 应用过采样技术
        over_sampler = OverSampler(random_state=random_state)
        try:
            X_resampled, y_resampled = over_sampler.fit_resample(X_subset, y_subset)
        except ValueError:
            X_resampled, y_resampled = X_subset, y_subset

        # 构建图和投影矩阵
        adjacency_matrix, laplacian_matrix = construct_graph_laplacian(
            X_resampled, y_resampled
        )

        # 5. 使用图判别性特征投影
        projection_matrix = compute_lda_enhanced_projection(
            X_resampled, y_resampled, laplacian_matrix
        )
        X_projected = X_resampled @ projection_matrix
        X_full_projected = X @ projection_matrix

        # 6. 在投影后的空间中构建决策树桩
        uniform_weights = np.ones(len(y_resampled)) / len(y_resampled)
        stump, error, _ = build_decision_stump(X_projected, y_resampled, uniform_weights)

        # 7. 计算该基学习器的模型权重
        error = max(error, 1e-16)
        beta = 0.5 * np.log((1 - error) / error)

        # 保存分类器信息
        classifiers.append({
            **stump,
            'weight': beta,
            'projection_matrix': projection_matrix
        })
        classifier_weights.append(beta)

        # 更新聚合估计
        predictions = stump_predict(
            X_full_projected,
            stump['feature_index'],
            stump['threshold'],
            stump['inequality']
        )

        # 8. 组合基学习器
        aggregated_estimates += beta * predictions

    return classifiers, classifier_weights, label_mapping


def predict_dynamic_ada_boost(X, classifiers, classifier_weights, label_mapping):
    """
    使用训练好的模型进行预测
    """
    aggregated_score = np.zeros(X.shape[0])

    for classifier in classifiers:
        projection_matrix = classifier['projection_matrix']
        X_projected = X @ projection_matrix
        predictions = stump_predict(
            X_projected,
            classifier['feature_index'],
            classifier['threshold'],
            classifier['inequality']
        )
        aggregated_score += classifier['weight'] * predictions

    predicted_encoded = np.sign(aggregated_score)
    return np.where(predicted_encoded == 1, label_mapping[1], label_mapping[-1])
