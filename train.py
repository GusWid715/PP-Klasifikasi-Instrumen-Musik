import argparse
import ast
import json
from pathlib import Path
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.features import extract_features, get_feature_names
from src.metrics import compute_macro_f1, compute_metrics, stratified_kfold_split
from src.model_rf import RandomForest

# Konstanta jalur dataset, cache fitur, hasil evaluasi, dan model terpilih
TRAIN_AUDIO_DIR = Path("Data/Train_submission/Train_submission")
TEST_AUDIO_DIR = Path("Data/Test_submission/Test_submission")
TRAIN_META_PATH = Path("Data/Metadata_Train.csv")
TEST_META_PATH = Path("Data/Metadata_Test.csv")
CACHE_CSV_PATH = Path("Data/extracted_features.csv")
SKIPPED_LOG_PATH = Path("results/skipped_files.txt")
RESULTS_DIR = Path("results")
MODEL_JSON_PATH = Path("model.json")

# Konstanta pemetaan label baku dan konfigurasi eksperimen Random Forest
INSTRUMENT_LABELS = ["Drum", "Guitar", "Piano", "Violin"]
LABEL_TO_IDX = {"Drum": 0, "Guitar": 1, "Piano": 2, "Violin": 3}
RAW_CLASS_MAP = {
    "Sound_Drum": "Drum",
    "Sound_Guitar": "Guitar",
    "Sound_Guiatr": "Guitar",
    "Sound_Piano": "Piano",
    "Sound_Violin": "Violin",
}
RANDOM_SEED = 42
MAX_FEATURES = 6
GRID_MAX_DEPTH = [5, 10]
GRID_N_ESTIMATORS = [10, 20, 30]
SCENARIOS = [("S1", 40), ("S2", 42)]


# Muat dan rekonsiliasi metadata latih serta uji terhadap berkas audio aktual
def load_and_reconcile_metadata() -> tuple[list[dict], list[dict], dict]:
    # Baca dan validasi metadata latih
    df_train = pd.read_csv(TRAIN_META_PATH)
    if not {"FileName", "Class"}.issubset(df_train.columns):
        raise ValueError("Metadata_Train.csv wajib memiliki kolom FileName dan Class")
    df_train["FileName"] = df_train["FileName"].astype(str).str.strip()
    df_train["Class"] = df_train["Class"].astype(str).str.strip()

    # Indeks berkas .wav aktual pada folder latih
    train_disk_files = {
        p.name: p
        for p in TRAIN_AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    }

    # Rekonsiliasi konflik label latih dengan mempertahankan Sound_Drum
    reconciled_train: dict[str, str] = {}
    conflict_count = 0
    for filename, group in df_train.groupby("FileName", sort=False):
        raw_classes = group["Class"].tolist()
        if len(raw_classes) == 1:
            raw_cls = raw_classes[0]
            if raw_cls not in RAW_CLASS_MAP:
                raise ValueError(f"Label tidak dikenal pada Metadata_Train.csv: {raw_cls}")
            reconciled_train[filename] = RAW_CLASS_MAP[raw_cls]
        else:
            if "Sound_Drum" not in raw_classes:
                raise ValueError(f"Konflik label tanpa Sound_Drum pada berkas: {filename}")
            reconciled_train[filename] = "Drum"
            conflict_count += 1

    # Pastikan seluruh berkas hasil rekonsiliasi tersedia pada disk
    missing_train = sorted(set(reconciled_train.keys()) - set(train_disk_files.keys()))
    if missing_train:
        raise FileNotFoundError(f"Berkas latih hilang di disk: {missing_train[:5]}")

    # Petakan berkas latih yang tidak tercatat di CSV ke kelas Violin
    unlisted_train = sorted(set(train_disk_files.keys()) - set(reconciled_train.keys()))
    for filename in unlisted_train:
        reconciled_train[filename] = "Violin"

    # Susun daftar rekaman latih terurut secara deterministik
    train_records = [
        {
            "split": "train",
            "filename": filename,
            "filepath": train_disk_files[filename],
            "label": label,
            "label_idx": LABEL_TO_IDX[label],
        }
        for filename, label in reconciled_train.items()
    ]
    train_records.sort(key=lambda r: (r["label_idx"], r["filename"]))

    # Baca dan validasi metadata uji
    df_test = pd.read_csv(TEST_META_PATH)
    if not {"FileName", "Class"}.issubset(df_test.columns):
        raise ValueError("Metadata_Test.csv wajib memiliki kolom FileName dan Class")
    df_test["FileName"] = df_test["FileName"].astype(str).str.strip()
    df_test["Class"] = df_test["Class"].astype(str).str.strip()

    test_disk_files = {
        p.name: p
        for p in TEST_AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    }

    if len(df_test) != 80 or df_test["FileName"].nunique() != 80:
        raise ValueError("Metadata_Test.csv harus berisi tepat 80 nama berkas unik")

    # Susun daftar rekaman uji terurut secara deterministik
    test_records = []
    for row in df_test.itertuples(index=False):
        filename = row.FileName
        raw_cls = row.Class
        if filename not in test_disk_files:
            raise FileNotFoundError(f"Berkas uji tidak ditemukan di disk: {filename}")
        if raw_cls not in RAW_CLASS_MAP:
            raise ValueError(f"Label tidak dikenal pada Metadata_Test.csv: {raw_cls}")
        label = RAW_CLASS_MAP[raw_cls]
        test_records.append(
            {
                "split": "test",
                "filename": filename,
                "filepath": test_disk_files[filename],
                "label": label,
                "label_idx": LABEL_TO_IDX[label],
            }
        )
    test_records.sort(key=lambda r: (r["label_idx"], r["filename"]))

    audit_info = {
        "conflict_count": conflict_count,
        "unlisted_train_count": len(unlisted_train),
        "unlisted_train_sample": unlisted_train[:5],
        "loop_16247_label": reconciled_train.get("loop-16247.wav"),
    }

    return train_records, test_records, audit_info


# Ekstrak 42 fitur akustik untuk seluruh dataset atau muat dari cache CSV
def extract_and_cache_features(force: bool = False) -> pd.DataFrame:
    feature_names = get_feature_names(42)
    expected_columns = ["split", "filename", "label", "label_idx"] + feature_names

    # Muat langsung dari cache bila tersedia dan valid
    if not force and CACHE_CSV_PATH.exists():
        df_cached = pd.read_csv(CACHE_CSV_PATH)
        if list(df_cached.columns) != expected_columns:
            raise ValueError("Skema kolom pada Data/extracted_features.csv tidak sesuai")
        feat_matrix = df_cached[feature_names].to_numpy(dtype=np.float64)
        if not np.isfinite(feat_matrix).all():
            raise ValueError("Cache fitur mengandung nilai NaN atau Inf")
        return df_cached

    train_records, test_records, _ = load_and_reconcile_metadata()
    all_records = train_records + test_records
    total = len(all_records)
    rows = []
    skipped = []
    t_start = time.perf_counter()

    # Ekstrak 42 fitur berurutan dan catat berkas bermasalah tanpa menghentikan proses
    for idx, record in enumerate(all_records, start=1):
        try:
            vec = extract_features(record["filepath"], num_features=42)
            if vec.shape != (42,) or not np.isfinite(vec).all():
                raise ValueError("Vektor fitur tidak valid atau mengandung NaN/Inf")
            rows.append(
                [
                    record["split"],
                    record["filename"],
                    record["label"],
                    int(record["label_idx"]),
                    *vec.tolist(),
                ]
            )
        except Exception as exc:
            skipped.append(f"{record['split']} | {record['filename']} | {exc}")

        if idx % 250 == 0 or idx == total:
            elapsed = time.perf_counter() - t_start
            print(
                f"Progres ekstraksi: {idx}/{total} berkas ({elapsed:.1f} detik, dilewati: {len(skipped)})",
                flush=True,
            )

    # Simpan catatan berkas yang dilewati
    SKIPPED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if skipped:
        SKIPPED_LOG_PATH.write_text("\n".join(skipped) + "\n", encoding="utf-8")
    else:
        SKIPPED_LOG_PATH.write_text(
            "Tidak ada berkas yang dilewati (0 gagal).\n", encoding="utf-8"
        )

    # Susun DataFrame berurutan baku dan simpan ke cache CSV
    df_features = pd.DataFrame(rows, columns=expected_columns)
    CACHE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(CACHE_CSV_PATH, index=False)
    return df_features


# Jalankan Grid Search Stratified 5-Fold CV dan pelatihan ulang untuk S1 serta S2
def run_tuning_and_retraining(
    X_train_full: np.ndarray,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, pd.DataFrame, dict]:
    trained_models: dict[str, RandomForest] = {}
    cv_rows: list[dict] = []
    best_hp_summary: dict[str, dict] = {}

    for scenario_name, num_features in SCENARIOS:
        X_train = X_train_full[:, :num_features]
        best_cv_f1 = -1.0
        best_params = None

        print(f"\n--- Grid Search CV Skenario {scenario_name} ({num_features} fitur) ---", flush=True)

        # Iterasi berurutan (max_depth lalu n_estimators) untuk tie-break terkecil
        for max_depth in GRID_MAX_DEPTH:
            for n_estimators in GRID_N_ESTIMATORS:
                t_combo = time.perf_counter()
                fold_f1s = []

                for train_idx, val_idx in folds:
                    model_cv = RandomForest(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        max_features=MAX_FEATURES,
                        num_classes=len(INSTRUMENT_LABELS),
                        random_seed=RANDOM_SEED,
                    )
                    model_cv.fit(X_train[train_idx], y_train[train_idx])
                    y_val_pred = model_cv.predict(X_train[val_idx])
                    fold_f1 = compute_macro_f1(
                        y_train[val_idx], y_val_pred, num_classes=len(INSTRUMENT_LABELS)
                    )
                    fold_f1s.append(fold_f1)

                mean_macro_f1 = float(np.mean(fold_f1s))
                std_macro_f1 = float(np.std(fold_f1s, ddof=0))
                elapsed_combo = time.perf_counter() - t_combo

                cv_rows.append(
                    {
                        "scenario": scenario_name,
                        "num_features": num_features,
                        "max_depth": max_depth,
                        "n_estimators": n_estimators,
                        "fold_1_f1": fold_f1s[0],
                        "fold_2_f1": fold_f1s[1],
                        "fold_3_f1": fold_f1s[2],
                        "fold_4_f1": fold_f1s[3],
                        "fold_5_f1": fold_f1s[4],
                        "mean_macro_f1": mean_macro_f1,
                        "std_macro_f1": std_macro_f1,
                    }
                )

                print(
                    f"  {scenario_name} | max_depth={max_depth:2d}, n_estimators={n_estimators:2d} "
                    f"-> mean_macro_f1={mean_macro_f1:.6f} (std={std_macro_f1:.6f}, {elapsed_combo:.2f} detik)",
                    flush=True,
                )

                # Pembaruan ketat > menjaga tie-break max_depth terkecil lalu n_estimators terkecil
                if mean_macro_f1 > best_cv_f1:
                    best_cv_f1 = mean_macro_f1
                    best_params = {
                        "max_depth": max_depth,
                        "n_estimators": n_estimators,
                        "max_features": MAX_FEATURES,
                    }

        # Latih ulang model terbaik skenario pada seluruh 2.628 data latih
        t_retrain = time.perf_counter()
        final_model = RandomForest(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            max_features=MAX_FEATURES,
            num_classes=len(INSTRUMENT_LABELS),
            random_seed=RANDOM_SEED,
        )
        final_model.fit(X_train, y_train)
        elapsed_retrain = time.perf_counter() - t_retrain

        print(
            f"  Pelatihan ulang {scenario_name} (max_depth={best_params['max_depth']}, "
            f"n_estimators={best_params['n_estimators']}) selesai dalam {elapsed_retrain:.2f} detik.",
            flush=True,
        )

        trained_models[scenario_name] = final_model
        best_hp_summary[scenario_name] = {
            "num_features": num_features,
            "max_depth": best_params["max_depth"],
            "n_estimators": best_params["n_estimators"],
            "max_features": MAX_FEATURES,
            "mean_cv_macro_f1": best_cv_f1,
        }

    df_cv_results = pd.DataFrame(cv_rows)
    return trained_models, df_cv_results, best_hp_summary


# Evaluasi S1 dan S2 pada 80 data uji, pilih model terbaik, dan simpan artefak
def evaluate_and_select_model(
    trained_models: dict,
    best_hp_summary: dict,
    X_uji_full: np.ndarray,
    y_uji: np.ndarray,
) -> tuple[str, dict, pd.DataFrame, pd.DataFrame, dict]:
    test_eval: dict[str, dict] = {}
    per_class_rows: list[dict] = []
    cm_payload: dict[str, object] = {"labels": INSTRUMENT_LABELS}

    # Evaluasi masing-masing skenario pada data uji yang terisolasi
    for scenario_name, num_features in SCENARIOS:
        X_uji = X_uji_full[:, :num_features]
        y_pred = trained_models[scenario_name].predict(X_uji)
        metrics = compute_metrics(
            y_uji, y_pred, num_classes=len(INSTRUMENT_LABELS), labels=INSTRUMENT_LABELS
        )
        test_eval[scenario_name] = {
            "num_features": num_features,
            "y_pred": y_pred,
            "metrics": metrics,
        }
        cm_payload[scenario_name] = metrics["confusion_matrix"].tolist()

        for row in metrics["per_class"]:
            per_class_rows.append({"scenario": scenario_name, **row})

    # Pilih S2 hanya bila Macro F1 uji S2 lebih tinggi secara ketat dibanding S1
    f1_s1 = test_eval["S1"]["metrics"]["macro_f1"]
    f1_s2 = test_eval["S2"]["metrics"]["macro_f1"]
    selected_scenario = "S2" if f1_s2 > f1_s1 else "S1"
    selected_num_features = test_eval[selected_scenario]["num_features"]

    # Susun tabel ringkasan evaluasi uji S1 dan S2
    summary_rows = []
    for scenario_name, num_features in SCENARIOS:
        hp = best_hp_summary[scenario_name]
        m = test_eval[scenario_name]["metrics"]
        summary_rows.append(
            {
                "scenario": scenario_name,
                "num_features": num_features,
                "best_max_depth": hp["max_depth"],
                "best_n_estimators": hp["n_estimators"],
                "cv_macro_f1": hp["mean_cv_macro_f1"],
                "test_accuracy": m["accuracy"],
                "test_macro_precision": m["macro_precision"],
                "test_macro_recall": m["macro_recall"],
                "test_macro_f1": m["macro_f1"],
                "selected": scenario_name == selected_scenario,
            }
        )

    df_test_summary = pd.DataFrame(summary_rows)
    df_per_class = pd.DataFrame(per_class_rows)

    best_hp_payload = {
        "S1": best_hp_summary["S1"],
        "S2": best_hp_summary["S2"],
        "selected_scenario": selected_scenario,
        "selected_num_features": selected_num_features,
    }

    # Simpan seluruh artefak evaluasi ke folder results/
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "best_hyperparameters.json").write_text(
        json.dumps(best_hp_payload, indent=2), encoding="utf-8"
    )
    df_test_summary.to_csv(RESULTS_DIR / "test_evaluation_summary.csv", index=False)
    (RESULTS_DIR / "confusion_matrices.json").write_text(
        json.dumps(cm_payload, indent=2), encoding="utf-8"
    )
    df_per_class.to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)

    # Ekspor model terpilih ke model.json sesuai kontrak skema 3 kunci
    selected_model = trained_models[selected_scenario]
    model_dict = selected_model.to_model_dict(
        num_features=selected_num_features, instrument_labels=INSTRUMENT_LABELS
    )
    MODEL_JSON_PATH.write_text(json.dumps(model_dict), encoding="utf-8")

    return selected_scenario, test_eval, df_test_summary, df_per_class, best_hp_payload


# Buat 4 gambar visualisasi evaluasi beresolusi tinggi (300 DPI) di folder results/
def generate_evaluation_plots() -> list[Path]:
    cm_data = json.loads((RESULTS_DIR / "confusion_matrices.json").read_text(encoding="utf-8"))
    df_summary = pd.read_csv(RESULTS_DIR / "test_evaluation_summary.csv").set_index("scenario")
    df_per_class = pd.read_csv(RESULTS_DIR / "per_class_metrics.csv")
    labels = cm_data["labels"]
    output_paths: list[Path] = []

    # 1 & 2. Heatmap Confusion Matrix 4x4 untuk S1 dan S2
    cm_specs = [
        ("S1", "Skenario S1 (RF - 40 Fitur MFCC)", RESULTS_DIR / "cm_S1.png"),
        ("S2", "Skenario S2 (RF - 42 Fitur MFCC + RMS)", RESULTS_DIR / "cm_S2.png"),
    ]
    for sc, desc, out_path in cm_specs:
        cm = np.asarray(cm_data[sc], dtype=np.int64)
        acc = float(df_summary.loc[sc, "test_accuracy"])
        mf1 = float(df_summary.loc[sc, "test_macro_f1"])

        fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor="white")
        ax.set_facecolor("white")
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("Label Prediksi", fontsize=11, labelpad=8)
        ax.set_ylabel("Label Aktual", fontsize=11, labelpad=8)
        ax.set_title(
            f"Confusion Matrix {desc}\nAccuracy = {acc:.4f} | Macro F1 = {mf1:.4f}",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )

        # Anotasi jumlah sampel absolut di tiap sel dengan kontras adaptif
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                txt_color = "white" if val > thresh else "#0F172A"
                ax.text(
                    j,
                    i,
                    f"{val:d}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=12,
                    fontweight="bold",
                )

        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        output_paths.append(out_path)

    # 3. Grouped bar chart perbandingan 4 metrik makro S1 vs S2
    macro_cols = [
        ("Accuracy", "test_accuracy"),
        ("Macro Precision", "test_macro_precision"),
        ("Macro Recall", "test_macro_recall"),
        ("Macro F1", "test_macro_f1"),
    ]
    metric_names = [m[0] for m in macro_cols]
    vals_s1 = [float(df_summary.loc["S1", col]) for _, col in macro_cols]
    vals_s2 = [float(df_summary.loc["S2", col]) for _, col in macro_cols]

    x_pos = np.arange(len(metric_names))
    bar_width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 5.0), facecolor="white")
    ax.set_facecolor("white")
    bars_s1 = ax.bar(x_pos - bar_width / 2, vals_s1, bar_width, label="S1 (40 Fitur MFCC)", color="#64748B")
    bars_s2 = ax.bar(x_pos + bar_width / 2, vals_s2, bar_width, label="S2 (42 Fitur MFCC + RMS)", color="#2563EB")

    for bars in (bars_s1, bars_s2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Skor Evaluasi", fontsize=11)
    ax.set_title(
        "Perbandingan Metrik Evaluasi Makro S1 vs S2 (80 Data Uji)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    macro_path = RESULTS_DIR / "macro_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(macro_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    output_paths.append(macro_path)

    # 4. Grafik 2 panel berdampingan metrik per kelas untuk S1 dan S2
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True, facecolor="white")
    panel_specs = [
        ("S1", "S1: 40 Fitur MFCC", axes[0]),
        ("S2", "S2: 42 Fitur MFCC + RMS", axes[1]),
    ]
    cls_x = np.arange(len(labels))
    w3 = 0.25
    metric_defs = [
        ("Precision", "precision", "#2563EB"),
        ("Recall", "recall", "#0D9488"),
        ("F1-Score", "f1", "#D97706"),
    ]

    for sc, panel_title, ax in panel_specs:
        ax.set_facecolor("white")
        sub = df_per_class[df_per_class["scenario"] == sc].set_index("label").reindex(labels)
        for idx_m, (m_label, col_name, color_hex) in enumerate(metric_defs):
            offset = (idx_m - 1) * w3
            vals = sub[col_name].to_numpy(dtype=np.float64)
            bars = ax.bar(cls_x + offset, vals, w3, label=m_label, color=color_hex)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#0F172A",
                )

        ax.set_xticks(cls_x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Skor Metrik", fontsize=11)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Perbandingan Precision, Recall, dan F1-Score Per Kelas (80 Data Uji)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    per_class_path = RESULTS_DIR / "per_class_metrics_comparison.png"
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(per_class_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    output_paths.append(per_class_path)

    return output_paths


# Jalankan seluruh 6 pemeriksaan otomatis Definition of Done (Bagian 8 context.md)
def verify_definition_of_done(
    df_features: pd.DataFrame,
    X_train_full: np.ndarray,
    y_train: np.ndarray,
    X_uji_full: np.ndarray,
    y_uji: np.ndarray,
    best_hp_summary: dict,
    selected_scenario: str,
    test_eval: dict,
) -> list[str]:
    checks = []
    feature_cols = get_feature_names(42)

    # Cek 1: Kelengkapan dan validitas cache Data/extracted_features.csv
    df_disk = pd.read_csv(CACHE_CSV_PATH)
    n_train_disk = int((df_disk["split"] == "train").sum())
    n_test_disk = int((df_disk["split"] == "test").sum())
    assert n_train_disk == 2628 and n_test_disk == 80
    assert list(df_disk.columns) == ["split", "filename", "label", "label_idx"] + feature_cols
    assert np.isfinite(df_disk[feature_cols].to_numpy(dtype=np.float64)).all()
    assert len(df_features) == 2708
    checks.append("[PASSED] Cek 1 (Cache Fitur): 2.628 train + 80 test, 42 fitur numerik bebas NaN/Inf")

    # Cek 2: Kelengkapan artefak validasi silang dan evaluasi di results/
    df_cv = pd.read_csv(RESULTS_DIR / "cv_tuning_results.csv")
    best_hp_disk = json.loads((RESULTS_DIR / "best_hyperparameters.json").read_text(encoding="utf-8"))
    df_sum = pd.read_csv(RESULTS_DIR / "test_evaluation_summary.csv")
    cm_disk = json.loads((RESULTS_DIR / "confusion_matrices.json").read_text(encoding="utf-8"))
    assert len(df_cv) == 12
    assert {"S1", "S2", "selected_scenario", "selected_num_features"}.issubset(best_hp_disk.keys())
    assert len(df_sum) == 2
    for sc in ("S1", "S2"):
        cm_mat = np.asarray(cm_disk[sc], dtype=np.int64)
        assert cm_mat.shape == (4, 4) and int(np.sum(cm_mat)) == 80
    checks.append("[PASSED] Cek 2 (Artefak Evaluasi): CV 12 baris, best HP JSON, summary 2 baris, 2 CM 4x4 (total 80)")

    # Cek 3: Validitas skema dan isi berkas model.json
    model_disk = json.loads(MODEL_JSON_PATH.read_text(encoding="utf-8"))
    expected_nf = 40 if selected_scenario == "S1" else 42
    expected_nt = best_hp_summary[selected_scenario]["n_estimators"]
    assert set(model_disk.keys()) == {"num_features", "instrument_labels", "rf_trees"}
    assert model_disk["num_features"] == expected_nf
    assert model_disk["instrument_labels"] == INSTRUMENT_LABELS
    assert len(model_disk["rf_trees"]) == expected_nt
    checks.append(
        f"[PASSED] Cek 3 (model.json): valid 3 kunci, num_features={expected_nf}, "
        f"labels=4, rf_trees={expected_nt}"
    )

    # Cek 4: Uji inferensi 1 sampel dari model.json yang dimuat ulang
    loaded_model, loaded_nf, loaded_labels = RandomForest.from_model_dict(model_disk)
    sample_res = loaded_model.predict_with_confidence(X_uji_full[0, :loaded_nf], labels=loaded_labels)
    total_pct = sum(sample_res["scores_percent"])
    assert abs(total_pct - 100.0) < 1e-4
    assert int(np.argmax(sample_res["scores_percent"])) == sample_res["pred_idx"]
    checks.append(
        f"[PASSED] Cek 4 (Inferensi 1 Sampel): pred={sample_res['pred_label']} ({sample_res['pred_idx']}), "
        f"total_skor={total_pct:.4f}%"
    )

    # Cek 5: Reprodusibilitas pelatihan ulang skenario terpilih dengan random_seed = 42 (KN-02)
    hp_sel = best_hp_summary[selected_scenario]
    X_train_sel = X_train_full[:, :expected_nf]
    X_uji_sel = X_uji_full[:, :expected_nf]
    repro_model = RandomForest(
        n_estimators=hp_sel["n_estimators"],
        max_depth=hp_sel["max_depth"],
        max_features=MAX_FEATURES,
        num_classes=len(INSTRUMENT_LABELS),
        random_seed=RANDOM_SEED,
    )
    repro_model.fit(X_train_sel, y_train)
    y_pred_run1 = test_eval[selected_scenario]["y_pred"]
    y_pred_run2 = repro_model.predict(X_uji_sel)
    f1_run1 = test_eval[selected_scenario]["metrics"]["macro_f1"]
    f1_run2 = compute_macro_f1(y_uji, y_pred_run2, num_classes=len(INSTRUMENT_LABELS))
    assert abs(f1_run1 - f1_run2) == 0.0
    assert np.array_equal(y_pred_run1, y_pred_run2)
    assert json.dumps(model_disk["rf_trees"]) == json.dumps(repro_model.trees)
    checks.append(
        f"[PASSED] Cek 5 (Reprodusibilitas KN-02): f1_run1={f1_run1:.6f} == f1_run2={f1_run2:.6f}, "
        "prediksi & JSON pohon 100% identik"
    )

    # Cek 6: Pemindaian AST seluruh berkas .py proyek bebas impor pustaka ML terlarang
    banned_modules = {"sklearn", "tensorflow", "torch", "xgboost"}
    py_files = sorted(Path(".").glob("*.py")) + sorted(Path("src").rglob("*.py"))
    for py_path in py_files:
        tree_ast = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree_ast):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in banned_modules, f"Impor terlarang {top_mod} di {py_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert top_mod not in banned_modules, f"Impor terlarang {top_mod} di {py_path}"
    checks.append(f"[PASSED] Cek 6 (Larangan Pustaka ML): {len(py_files)} berkas .py bebas pustaka ML")

    return checks


# Titik masuk utama Fase Pembangunan Model Offline (Subbab 3.6 & KN-02)
def main() -> None:
    parser = argparse.ArgumentParser(description="Pelatihan dan evaluasi Random Forest")
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Hasilkan grafik evaluasi PNG dari artefak results/ tanpa melatih ulang",
    )
    args = parser.parse_args()

    # Mode cepat untuk membuat ulang gambar evaluasi dari artefak results/ yang ada
    if args.plots_only:
        plot_paths = generate_evaluation_plots()
        for p in plot_paths:
            print(f"Tersimpan: {p.as_posix()} ({p.stat().st_size:,} bytes)")
        return

    t_total = time.perf_counter()

    # Muat cache fitur tanpa menimpa Data/extracted_features.csv
    df_features = extract_and_cache_features(force=False)
    df_train = df_features[df_features["split"] == "train"].reset_index(drop=True)
    df_test = df_features[df_features["split"] == "test"].reset_index(drop=True)

    feature_cols_42 = get_feature_names(42)
    X_train_full = df_train[feature_cols_42].to_numpy(dtype=np.float64)
    y_train = df_train["label_idx"].to_numpy(dtype=np.int64)
    X_uji_full = df_test[feature_cols_42].to_numpy(dtype=np.float64)
    y_uji = df_test["label_idx"].to_numpy(dtype=np.int64)

    # Bentuk Stratified 5-Fold CV satu kali sebelum perulangan S1 dan S2
    folds = stratified_kfold_split(y_train, n_splits=5, random_seed=RANDOM_SEED)

    # Jalankan Grid Search CV dan pelatihan ulang model S1 serta S2
    trained_models, df_cv_results, best_hp_summary = run_tuning_and_retraining(
        X_train_full, y_train, folds
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_cv_results.to_csv(RESULTS_DIR / "cv_tuning_results.csv", index=False)

    # Evaluasi pada 80 data uji, pilih model terbaik, dan ekspor model.json
    selected_scenario, test_eval, df_test_summary, df_per_class, best_hp_payload = (
        evaluate_and_select_model(trained_models, best_hp_summary, X_uji_full, y_uji)
    )

    # Buat 4 gambar visualisasi evaluasi statis di folder results/
    generate_evaluation_plots()

    # Jalankan 6 pemeriksaan otomatis Definition of Done
    dod_lines = verify_definition_of_done(
        df_features,
        X_train_full,
        y_train,
        X_uji_full,
        y_uji,
        best_hp_summary,
        selected_scenario,
        test_eval,
    )

    total_elapsed = time.perf_counter() - t_total
    model_size = MODEL_JSON_PATH.stat().st_size

    # Susun, cetak, dan simpan ringkasan lengkap Tahap 6
    report_lines = [
        "=== RINGKASAN TAHAP 6: PELATIHAN, EVALUASI, & DEFINITION OF DONE ===",
        "",
        "--- 1. Hasil Grid Search Stratified 5-Fold CV (12 Kombinasi) ---",
        df_cv_results.to_string(index=False),
        "",
        "--- 2. Hyperparameter Terbaik per Skenario ---",
        json.dumps(best_hp_payload, indent=2),
        "",
        "--- 3. Ringkasan Evaluasi pada 80 Data Uji (S1 vs S2) ---",
        df_test_summary.to_string(index=False),
        "",
        "--- 4. Metrik Per Kelas pada 80 Data Uji ---",
        df_per_class.to_string(index=False),
        "",
        "--- 5. Confusion Matrix 4x4 (Baris=Aktual, Kolom=Prediksi) ---",
        f"Label urutan baku: {INSTRUMENT_LABELS}",
        f"S1 (40 fitur):\n{test_eval['S1']['metrics']['confusion_matrix']}",
        f"S2 (42 fitur):\n{test_eval['S2']['metrics']['confusion_matrix']}",
        "",
        "--- 6. Ringkasan Model Terpilih & Waktu Eksekusi ---",
        f"Skenario terpilih : {selected_scenario} ({best_hp_payload['selected_num_features']} fitur)",
        f"Ukuran model.json : {model_size:,} bytes",
        f"Total waktu proses: {total_elapsed:.2f} detik",
        "",
        "--- 7. Verifikasi Definition of Done (6 Pemeriksaan) ---",
        *dod_lines,
        "",
        "STATUS AKHIR: ALL TESTS PASSED",
    ]
    report_text = "\n".join(report_lines) + "\n"
    (RESULTS_DIR / "tahap6_train_check.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    main()
