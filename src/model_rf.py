from collections import deque
import numpy as np

# Konstanta baku urutan 4 label instrumen dan 10 titik persentil kandidat ambang
DEFAULT_LABELS = ["Drum", "Guitar", "Piano", "Violin"]
PERCENTILE_POINTS = [100.0 * k / 11.0 for k in range(1, 11)]


# Hitung Entropy berbasis log2 hanya untuk kelas dengan frekuensi > 0
def _entropy_from_counts(counts: np.ndarray, total: int) -> float:
    if total <= 0:
        return 0.0
    nonzero = counts[counts > 0]
    if len(nonzero) <= 1:
        return 0.0
    probs = nonzero / float(total)
    return float(-np.sum(probs * np.log2(probs)))


# Tetapkan simpul sebagai simpul daun sesuai kontrak skema model.json
def _set_leaf(node: dict, leaf_label: int) -> None:
    node.clear()
    node.update(
        {
            "is_leaf": True,
            "leaf_label": int(leaf_label),
            "feature_idx": None,
            "threshold": None,
            "left": None,
            "right": None,
        }
    )


# Implementasi mandiri algoritma Random Forest iteratif berbasis Entropy
class RandomForest:
    # Inisialisasi dan validasi hyperparameter Random Forest
    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 5,
        max_features: int = 6,
        num_classes: int = 4,
        random_seed: int = 42,
    ):
        if n_estimators < 1:
            raise ValueError("n_estimators harus >= 1")
        if max_depth < 1:
            raise ValueError("max_depth harus >= 1")
        if max_features < 1:
            raise ValueError("max_features harus >= 1")
        if num_classes < 2:
            raise ValueError("num_classes harus >= 2")

        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_features = int(max_features)
        self.num_classes = int(num_classes)
        self.random_seed = int(random_seed)
        self.trees: list[dict] = []

    # Latih ansambel pohon keputusan secara iteratif berbasis antrean deque
    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)

        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X harus berupa array 2D yang tidak kosong")
        if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
            raise ValueError("y harus berupa array 1D dengan panjang sama dengan X")
        if np.any((y_arr < 0) | (y_arr >= self.num_classes)):
            raise ValueError("Label y berada di luar rentang 0..num_classes-1")

        n_samples, num_features = X_arr.shape
        if self.max_features > num_features:
            raise ValueError("max_features tidak boleh melebihi jumlah fitur pada X")

        self.trees = []

        # Bangun setiap pohon dengan seed deterministik lokal dan sampel bootstrap
        for t in range(self.n_estimators):
            tree_rng = np.random.default_rng(self.random_seed + t * 10007)
            boot_idx = tree_rng.choice(n_samples, size=n_samples, replace=True)
            root_node: dict = {}
            queue = deque([(root_node, boot_idx, 1)])

            # Ekspansi simpul secara iteratif tanpa rekursi
            while queue:
                node, sample_idx, depth = queue.popleft()
                y_node = y_arr[sample_idx]
                n_node = len(sample_idx)
                parent_counts = np.bincount(y_node, minlength=self.num_classes)
                majority_label = int(np.argmax(parent_counts))
                parent_entropy = _entropy_from_counts(parent_counts, n_node)

                # Hentikan pemecahan jika simpul murni atau mencapai kedalaman maksimum
                if parent_entropy <= 1e-12 or depth >= self.max_depth:
                    _set_leaf(node, majority_label)
                    continue

                # Pilih subset acak max_features fitur tanpa pengembalian
                feat_indices = tree_rng.choice(
                    num_features, size=self.max_features, replace=False
                )
                best_ig = 0.0
                best_feat = None
                best_thresh = None

                # Evaluasi kandidat ambang persentil untuk setiap fitur terpilih
                for feat_idx in feat_indices:
                    col_values = X_arr[sample_idx, feat_idx]
                    thresholds = np.unique(
                        np.percentile(col_values, PERCENTILE_POINTS, method="linear")
                    )
                    for thresh in thresholds:
                        left_mask = col_values <= thresh
                        n_left = int(np.sum(left_mask))
                        n_right = n_node - n_left
                        if n_left == 0 or n_right == 0:
                            continue

                        left_counts = np.bincount(
                            y_node[left_mask], minlength=self.num_classes
                        )
                        right_counts = parent_counts - left_counts
                        weighted_ent = (n_left / n_node) * _entropy_from_counts(
                            left_counts, n_left
                        ) + (n_right / n_node) * _entropy_from_counts(
                            right_counts, n_right
                        )
                        ig = parent_entropy - weighted_ent

                        if ig > best_ig:
                            best_ig = ig
                            best_feat = int(feat_idx)
                            best_thresh = float(thresh)

                # Bentuk simpul daun jika tidak ada pemecahan dengan Information Gain > 0
                if best_ig <= 0.0 or best_feat is None:
                    _set_leaf(node, majority_label)
                    continue

                # Pecah simpul ke anak kiri (<= threshold) dan anak kanan (> threshold)
                left_mask = X_arr[sample_idx, best_feat] <= best_thresh
                left_idx = sample_idx[left_mask]
                right_idx = sample_idx[~left_mask]
                left_node: dict = {}
                right_node: dict = {}

                node.clear()
                node.update(
                    {
                        "is_leaf": False,
                        "leaf_label": None,
                        "feature_idx": int(best_feat),
                        "threshold": float(best_thresh),
                        "left": left_node,
                        "right": right_node,
                    }
                )
                queue.append((left_node, left_idx, depth + 1))
                queue.append((right_node, right_idx, depth + 1))

            self.trees.append(root_node)

        return self

    # Telusuri satu pohon keputusan secara iteratif dari akar hingga daun
    def _traverse_tree(self, tree: dict, x_row: np.ndarray) -> int:
        node = tree
        while not node["is_leaf"]:
            if x_row[node["feature_idx"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return int(node["leaf_label"])

    # Hitung proporsi suara pohon untuk setiap kelas pada masukan 1D atau 2D
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise ValueError("Model belum dilatih atau tidak memiliki pohon")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        elif X_arr.ndim != 2:
            raise ValueError("X harus berupa array 1D atau 2D")

        n_samples = X_arr.shape[0]
        n_trees = len(self.trees)
        votes = np.zeros((n_samples, self.num_classes), dtype=np.float64)

        for i in range(n_samples):
            row = X_arr[i]
            for tree in self.trees:
                pred_class = self._traverse_tree(tree, row)
                votes[i, pred_class] += 1.0

        return votes / float(n_trees)

    # Prediksi indeks kelas mayoritas dengan tie-break indeks kelas terkecil
    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1).astype(np.int64)

    # Prediksi satu sampel beserta label dan skor keyakinan dalam persen
    def predict_with_confidence(
        self, x_row: np.ndarray, labels: list[str] | None = None
    ) -> dict:
        row = np.asarray(x_row, dtype=np.float64)
        if row.ndim != 1:
            raise ValueError("x_row harus berupa vektor fitur 1D")

        label_list = list(DEFAULT_LABELS) if labels is None else list(labels)
        if len(label_list) != self.num_classes:
            raise ValueError("Panjang labels harus sama dengan num_classes")

        proba = self.predict_proba(row)[0]
        pred_idx = int(np.argmax(proba))
        scores_percent = [float(p * 100.0) for p in proba]

        return {
            "pred_idx": pred_idx,
            "pred_label": label_list[pred_idx],
            "confidence_percent": float(scores_percent[pred_idx]),
            "scores_percent": scores_percent,
        }

    # Ekspor komponen operasional model sesuai kontrak skema model.json
    def to_model_dict(
        self, num_features: int, instrument_labels: list[str] | None = None
    ) -> dict:
        if not self.trees:
            raise ValueError("Model belum dilatih atau tidak memiliki pohon")
        if num_features < 1:
            raise ValueError("num_features harus >= 1")

        labels = list(DEFAULT_LABELS) if instrument_labels is None else list(instrument_labels)
        if len(labels) != self.num_classes:
            raise ValueError("Panjang instrument_labels harus sama dengan num_classes")

        return {
            "num_features": int(num_features),
            "instrument_labels": labels,
            "rf_trees": self.trees,
        }

    # Muat kembali instance RandomForest dari dictionary skema model.json
    @classmethod
    def from_model_dict(
        cls, model_dict: dict
    ) -> tuple["RandomForest", int, list[str]]:
        required_keys = {"num_features", "instrument_labels", "rf_trees"}
        if not isinstance(model_dict, dict) or not required_keys.issubset(model_dict.keys()):
            raise ValueError("Skema model_dict harus memuat num_features, instrument_labels, dan rf_trees")

        num_features = int(model_dict["num_features"])
        instrument_labels = list(model_dict["instrument_labels"])
        rf_trees = model_dict["rf_trees"]

        if num_features < 1 or len(instrument_labels) < 2:
            raise ValueError("num_features atau instrument_labels tidak valid")
        if not isinstance(rf_trees, list) or len(rf_trees) == 0:
            raise ValueError("rf_trees harus berupa daftar pohon yang tidak kosong")

        model = cls(
            n_estimators=len(rf_trees),
            max_depth=1,
            max_features=1,
            num_classes=len(instrument_labels),
        )
        model.trees = rf_trees
        return model, num_features, instrument_labels
