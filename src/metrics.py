import numpy as np


# Bagi indeks data latih menjadi n_splits lipatan Stratified K-Fold secara deterministik
def stratified_kfold_split(
    y: np.ndarray, n_splits: int = 5, random_seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.ndim != 1:
        raise ValueError("y harus berupa array 1D")
    if n_splits < 2 or len(y_arr) < n_splits:
        raise ValueError("n_splits harus >= 2 dan tidak melebihi jumlah sampel")

    rng = np.random.default_rng(random_seed)
    classes = np.unique(y_arr)
    fold_val_buckets = [[] for _ in range(n_splits)]

    # Acak indeks tiap kelas lalu bagi merata ke n_splits lipatan
    for c in classes:
        class_indices = np.where(y_arr == c)[0]
        if len(class_indices) < n_splits:
            raise ValueError(f"Jumlah sampel kelas {int(c)} kurang dari n_splits ({n_splits})")
        shuffled_indices = rng.permutation(class_indices)
        chunks = np.array_split(shuffled_indices, n_splits)
        for i in range(n_splits):
            fold_val_buckets[i].append(chunks[i])

    # Susun pasangan indeks latih dan validasi terurut untuk setiap lipatan
    val_folds = [np.sort(np.concatenate(bucket)).astype(np.int64) for bucket in fold_val_buckets]
    folds = []
    for i in range(n_splits):
        val_idx = val_folds[i]
        train_idx = np.sort(
            np.concatenate([val_folds[j] for j in range(n_splits) if j != i])
        ).astype(np.int64)
        folds.append((train_idx, val_idx))

    return folds


# Susun Confusion Matrix berukuran num_classes x num_classes (baris=aktual, kolom=prediksi)
def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4
) -> np.ndarray:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    if num_classes < 1:
        raise ValueError("num_classes harus >= 1")
    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
        raise ValueError("y_true dan y_pred harus berupa array 1D")
    if len(y_true_arr) == 0 or len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true dan y_pred harus tidak kosong dan memiliki panjang sama")
    if np.any((y_true_arr < 0) | (y_true_arr >= num_classes)):
        raise ValueError("Label pada y_true berada di luar rentang kelas yang valid")
    if np.any((y_pred_arr < 0) | (y_pred_arr >= num_classes)):
        raise ValueError("Label pada y_pred berada di luar rentang kelas yang valid")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true_arr, y_pred_arr), 1)
    return cm


# Hitung Accuracy, Precision, Recall, F1 per kelas serta rata-rata makro
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
    labels: list[str] | None = None,
) -> dict:
    if labels is not None and len(labels) != num_classes:
        raise ValueError("Panjang labels harus sama dengan num_classes")

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class = []
    precisions = []
    recalls = []
    f1s = []

    # Hitung TP, FP, FN, Precision, Recall, dan F1 untuk setiap kelas
    for k in range(num_classes):
        tp = int(cm[k, k])
        fp = int(np.sum(cm[:, k]) - tp)
        fn = int(np.sum(cm[k, :]) - tp)
        support = int(np.sum(cm[k, :]))

        precision_k = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall_k = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1_k = (
            float(2.0 * precision_k * recall_k / (precision_k + recall_k))
            if (precision_k + recall_k) > 0
            else 0.0
        )

        precisions.append(precision_k)
        recalls.append(recall_k)
        f1s.append(f1_k)
        per_class.append(
            {
                "class_idx": k,
                "label": labels[k] if labels is not None else str(k),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": support,
                "precision": precision_k,
                "recall": recall_k,
                "f1": f1_k,
            }
        )

    # Hitung rata-rata aritmetika makro untuk seluruh kelas
    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


# Hitung nilai Macro F1 secara langsung untuk seleksi hyperparameter
def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> float:
    return compute_metrics(y_true, y_pred, num_classes=num_classes)["macro_f1"]
