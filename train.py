from pathlib import Path
import time
import numpy as np
import pandas as pd
from src.features import extract_features, get_feature_names

# Konstanta jalur dataset, cache fitur, log, dan pemetaan label baku
TRAIN_AUDIO_DIR = Path("Data/Train_submission/Train_submission")
TEST_AUDIO_DIR = Path("Data/Test_submission/Test_submission")
TRAIN_META_PATH = Path("Data/Metadata_Train.csv")
TEST_META_PATH = Path("Data/Metadata_Test.csv")
CACHE_CSV_PATH = Path("Data/extracted_features.csv")
SKIPPED_LOG_PATH = Path("results/skipped_files.txt")
INSTRUMENT_LABELS = ["Drum", "Guitar", "Piano", "Violin"]
LABEL_TO_IDX = {"Drum": 0, "Guitar": 1, "Piano": 2, "Violin": 3}
RAW_CLASS_MAP = {
    "Sound_Drum": "Drum",
    "Sound_Guitar": "Guitar",
    "Sound_Guiatr": "Guitar",
    "Sound_Piano": "Piano",
    "Sound_Violin": "Violin",
}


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


# Titik masuk sementara Tahap 5 untuk ekstraksi dataset dan pembuatan cache fitur
def main() -> None:
    t0 = time.perf_counter()
    df = extract_and_cache_features(force=False)
    elapsed = time.perf_counter() - t0

    df_train = df[df["split"] == "train"]
    df_test = df[df["split"] == "test"]
    print(f"\nSelesai dalam {elapsed:.2f} detik.")
    print(f"Total baris cache : {len(df)} (train={len(df_train)}, test={len(df_test)})")
    print("Distribusi train  :", df_train["label"].value_counts().reindex(INSTRUMENT_LABELS, fill_value=0).to_dict())
    print("Distribusi test   :", df_test["label"].value_counts().reindex(INSTRUMENT_LABELS, fill_value=0).to_dict())


if __name__ == "__main__":
    main()
