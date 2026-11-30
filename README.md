# Klasifikasi Instrumen Musik Menggunakan Random Forest Mandiri

## Ringkasan Proyek

Proyek ini merupakan implementasi sistem klasifikasi 4 kelas instrumen musik (`Drum`, `Guitar`, `Piano`, dan `Violin`) dari rekaman audio berformat WAV. Seluruh algoritma inti pembelajaran mesin (Random Forest berbasis kriteria Entropy, pembagian *Stratified 5-Fold Cross-Validation*, dan perhitungan metrik evaluasi) dibangun secara mandiri hanya menggunakan `numpy` dan pustaka standar Python tanpa memakai `scikit-learn` atau pustaka pembelajaran mesin lainnya.

Evaluasi dilakukan dengan membandingkan dua skenario fitur akustik:
- **S1 (40 fitur):** 20 rata-rata MFCC dan 20 simpangan baku MFCC.
- **S2 (42 fitur):** 40 fitur MFCC ditambah 2 fitur energi RMS linier (rata-rata dan simpangan baku).

Model terpilih diekspor ke satu berkas statis `model.json` dan dijalankan melalui aplikasi antarmuka web berbasis Streamlit (`app.py`) dengan pemrosesan audio sepenuhnya di memori (`io.BytesIO`).

---

## Struktur Direktori

```text
program/
├── context.md                          # Spesifikasi sistem dan aturan proyek
├── README.md                           # Dokumentasi proyek
├── requirements.txt                    # Daftar dependensi Python
├── .gitignore                          # Aturan pengecualian Git
├── train.py                            # Pipeline pelatihan offline, evaluasi, plot, dan verifikasi
├── app.py                              # Aplikasi web Streamlit untuk inferensi online
├── model.json                          # Artefak statis model Random Forest terpilih (S2, 30 pohon)
├── src/
│   ├── __init__.py
│   ├── features.py                     # Validasi 4 tahap, prapemrosesan audio, dan ekstraksi 42 fitur
│   ├── model_rf.py                     # Implementasi mandiri RandomForest iteratif berbasis deque
│   └── metrics.py                      # Implementasi mandiri Stratified 5-Fold CV dan metrik evaluasi
├── Data/
│   ├── Train_submission/
│   │   └── Train_submission/           # 2.628 berkas .wav data latih (tidak dilacak Git)
│   ├── Test_submission/
│   │   └── Test_submission/            # 80 berkas .wav data uji (tidak dilacak Git)
│   ├── Metadata_Train.csv              # Metadata bawaan data latih (tidak dilacak Git)
│   ├── Metadata_Test.csv               # Metadata bawaan data uji (tidak dilacak Git)
│   └── extracted_features.csv          # Cache 42 fitur akustik untuk 2.628 latih + 80 uji
└── results/
    ├── cv_tuning_results.csv           # Hasil Grid Search Stratified 5-Fold CV (12 kombinasi)
    ├── best_hyperparameters.json       # Hyperparameter terbaik S1 dan S2 serta skenario terpilih
    ├── test_evaluation_summary.csv     # Ringkasan evaluasi 80 data uji untuk S1 dan S2
    ├── confusion_matrices.json         # Matriks konfusi 4x4 untuk S1 dan S2
    ├── per_class_metrics.csv           # Precision, Recall, dan F1-Score tiap kelas (S1 dan S2)
    ├── skipped_files.txt               # Catatan berkas audio yang gagal diekstraksi (0 gagal)
    ├── cm_S1.png                       # Heatmap Confusion Matrix S1 (300 DPI)
    ├── cm_S2.png                       # Heatmap Confusion Matrix S2 (300 DPI)
    ├── macro_metrics_comparison.png    # Grafik perbandingan metrik makro S1 vs S2 (300 DPI)
    └── per_class_metrics_comparison.png # Grafik perbandingan metrik per kelas S1 vs S2 (300 DPI)
```

---

## Dataset dan Rekonsiliasi Metadata

Dataset menggunakan pembagian bawaan *Musical Instruments Sound Dataset* yang terdiri atas **2.628 berkas latih** dan **80 berkas uji** (20 berkas per kelas). Data uji tidak pernah dilibatkan dalam validasi silang maupun pemilihan hyperparameter.

Urutan baku indeks kelas yang dikunci untuk pemecahan seri (*tie-break*) adalah `["Drum", "Guitar", "Piano", "Violin"]` (indeks `0` sampai `3`). Berdasarkan inspeksi metadata bawaan, diterapkan langkah rekonsiliasi deterministik berikut pada `train.py`:
1. **`Data/Metadata_Train.csv`:** Berkas asli memuat 2.629 baris dengan 700 nama berkas `Sound_Drum` yang tercatat ganda sebagai `Sound_Violin`, serta 1 konflik tambahan pada `loop-16247.wav` yang juga tercatat sebagai `Sound_Piano`. Di sisi lain, terdapat 700 berkas biola aktual pada folder `Data/Train_submission/Train_submission/` yang tidak tercantum di CSV. Baris konflik non-`Sound_Drum` dihapus (mempertahankan label `Drum`) dan 700 berkas yang tidak terdaftar di CSV dipetakan ke kelas `Violin`, sehingga menghasilkan tepat **2.628 berkas unik** (`700 Drum`, `700 Guitar`, `528 Piano`, `700 Violin`).
2. **`Data/Metadata_Test.csv`:** Seluruh 80 nama berkas cocok 100% dengan folder `Data/Test_submission/Test_submission/`. Salah ketik label `Sound_Guiatr` (20 berkas) dinormalisasi menjadi `Guitar` (indeks `1`).

---

## Metodologi Ringkas

1. **Validasi 4 Tahap (`src/features.py`):** Diterapkan berurutan langsung pada buffer memori `io.BytesIO` tanpa menulis audio unggahan ke disk:
   - Cek 1: Ekstensi `.wav`, ukuran > 0 byte, header terbaca sebagai WAV dengan `samplerate > 0`.
   - Cek 2: Jumlah sampel pada header > 0 (`info.frames > 0`).
   - Cek 3: Durasi dari header berada pada rentang `1,0` sampai `130,0` detik.
   - Cek 4: Amplitudo puncak mutlak sinyal asli (skala float `-1,0` sampai `1,0`) `>= 0,001` (tidak senyap).
2. **Prapemrosesan Seragam:** Pembacaan sinyal utuh dalam `float32`, konversi ke `mono` melalui rerata antarsaluran, dan *resampling* ke `22.050 Hz` tanpa pemotongan maupun segmentasi.
3. **Ekstraksi 42 Fitur Akustik:**
   - **Jalur 1 (40 fitur MFCC):** *Pre-emphasis* (`alpha = 0,97`), panjang frame `25 ms` (`551` sampel), pergeseran `10 ms` (`220` sampel), jendela `hamming`, `center = False`, `n_fft = 1024`, `40` filter Mel (`0` sampai `11.025 Hz`, `htk = False`, `power = 1.0`), logaritma, DCT Tipe-II (20 koefisien), lalu agregasi rata-rata dan simpangan baku (`ddof = 0`).
   - **Jalur 2 (2 fitur RMS):** Dihitung langsung pada sinyal hasil prapemrosesan tanpa *pre-emphasis* (`frame_length = 551`, `hop_length = 220`, `center = False`) dalam skala linier tanpa konversi dBFS, lalu diagregasi menjadi rata-rata dan simpangan baku (`ddof = 0`).
4. **Random Forest Mandiri (`src/model_rf.py`):** Pelatihan dan inferensi bersifat iteratif penuh berbasis `collections.deque` (tanpa rekursi), dengan *bootstrap sampling*, `max_features = 6`, 10 kandidat ambang persentil linier per fitur, kriteria *Information Gain* berbasis *Entropy*, seed deterministik per pohon (`random_seed + t * 10007`), dan aturan pemecahan seri memilih indeks kelas terkecil.
5. **Grid Search & Validasi Silang (`src/metrics.py`, `train.py`):** *Stratified 5-Fold CV* (`random_seed = 42`) dibentuk satu kali untuk menguji 6 kombinasi (`max_depth` dalam `[5, 10]` dan `n_estimators` dalam `[10, 20, 30]`) pada S1 dan S2, diikuti pelatihan ulang pada 2.628 data latih dan evaluasi akhir pada 80 data uji.

---

## Ringkasan Hasil Eksperimen

### Perbandingan S1 dan S2 pada 80 Data Uji

| Skenario | Jumlah Fitur | `max_depth` Terbaik | `n_estimators` Terbaik | CV Macro F1 (5-Fold) | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** | 40 (MFCC) | 10 | 30 | 0,9601 | 0,7750 | 0,7737 | 0,7750 | 0,7693 | Pembanding |
| **S2** | 42 (MFCC + RMS) | 10 | 30 | 0,9604 | 0,7875 | 0,7875 | 0,7875 | 0,7845 | **Terpilih** |

### Metrik Per Kelas pada 80 Data Uji (20 Berkas per Kelas)

| Skenario | Kelas | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 | Drum | 17 | 2 | 3 | 0,8947 | 0,8500 | 0,8718 |
| S1 | Guitar | 12 | 4 | 8 | 0,7500 | 0,6000 | 0,6667 |
| S1 | Piano | 13 | 7 | 7 | 0,6500 | 0,6500 | 0,6500 |
| S1 | Violin | 20 | 5 | 0 | 0,8000 | 1,0000 | 0,8889 |
| S2 | Drum | 18 | 2 | 2 | 0,9000 | 0,9000 | 0,9000 |
| S2 | Guitar | 12 | 4 | 8 | 0,7500 | 0,6000 | 0,6667 |
| S2 | Piano | 13 | 9 | 7 | 0,5909 | 0,6500 | 0,6190 |
| S2 | Violin | 20 | 2 | 0 | 0,9091 | 1,0000 | 0,9524 |

**Catatan objektif hasil eksperimen:**
- Berdasarkan aturan seleksi (`Macro F1 S2 > Macro F1 S1`), **S2 (42 fitur)** ditetapkan sebagai model terpilih (`0,7845` dibanding `0,7693`). Meskipun demikian, peningkatan S2 atas S1 bersifat marjinal karena hanya selisih **1 berkas benar** pada 80 data uji (63/80 pada S2 dibanding 62/80 pada S1), dengan perbaikan terutama pada kelas `Drum` dan `Violin` sementara *precision* `Piano` sedikit menurun.
- Terdapat selisih performa yang cukup nyata antara validasi silang pada data latih (`CV Macro F1` sekitar `0,960`) dan evaluasi pada data uji (`Test Macro F1` `0,7693` untuk S1 dan `0,7845` untuk S2). Hal ini mengindikasikan perbedaan karakteristik rekaman antara partisi latih dan uji, terutama tumpang tindih akustik antara `Guitar` dan `Piano`.

---

## Cara Instalasi dan Menjalankan Proyek (Windows PowerShell)

### 1. Menyiapkan Virtual Environment dan Dependensi

```powershell
python -m venv pola
pola\Scripts\python.exe -m pip install --upgrade pip
pola\Scripts\python.exe -m pip install -r requirements.txt
```

Catatan: `librosa` menyertakan `scikit-learn` sebagai dependensi transitif bawaan. Karena modul ekstraksi fitur di proyek ini tidak menggunakan `scikit-learn`, paket transitif tersebut dapat dicopot tanpa mengganggu fungsi `librosa` yang dipakai:

```powershell
pola\Scripts\python.exe -m pip uninstall -y scikit-learn
```

### 2. Menjalankan Pelatihan, Evaluasi, dan Pembuatan Grafik

```powershell
# Menjalankan pipeline pelatihan penuh, evaluasi 80 data uji, ekspor model.json, dan 6 cek otomatis
pola\Scripts\python.exe train.py

# Membuat ulang 4 gambar grafik evaluasi dari artefak results/ yang sudah ada tanpa melatih ulang
pola\Scripts\python.exe train.py --plots-only
```

### 3. Menjalankan Aplikasi Web Inferensi (Streamlit)

```powershell
pola\Scripts\python.exe -m streamlit run app.py
```

---

## Daftar Artefak Keluaran

- **`model.json`:** Berkas statis operasional model Random Forest terpilih yang hanya menyimpan 3 kunci (`num_features`, `instrument_labels`, dan `rf_trees`) untuk dibaca oleh `app.py`.
- **`Data/extracted_features.csv`:** Cache 42 fitur akustik untuk 2.628 berkas latih dan 80 berkas uji (46 kolom total) agar pelatihan ulang tidak perlu mengekstraksi audio dari awal.
- **`results/cv_tuning_results.csv`:** Skor F1 tiap lipatan (fold 1 sampai 5), rata-rata, dan simpangan baku untuk 12 kombinasi Grid Search (S1 dan S2).
- **`results/best_hyperparameters.json`:** Rangkuman hyperparameter terbaik S1 dan S2 beserta skenario dan jumlah fitur terpilih.
- **`results/test_evaluation_summary.csv`:** Tabel perbandingan akurasi dan metrik makro S1 vs S2 pada 80 data uji.
- **`results/confusion_matrices.json`:** Matriks konfusi 4x4 S1 dan S2 dalam format JSON.
- **`results/per_class_metrics.csv`:** Rincian `TP`, `FP`, `FN`, `support`, `precision`, `recall`, dan `f1` per kelas untuk S1 dan S2.
- **`results/skipped_files.txt`:** Log berkas audio yang gagal diekstraksi (berisi `0 gagal`).
- **`results/cm_S1.png`, `results/cm_S2.png`, `results/macro_metrics_comparison.png`, `results/per_class_metrics_comparison.png`:** Empat grafik evaluasi beresolusi 300 DPI berlatar putih untuk keperluan dokumentasi laporan.
