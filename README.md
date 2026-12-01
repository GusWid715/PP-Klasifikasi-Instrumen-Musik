# Klasifikasi Instrumen Musik Menggunakan Random Forest

Repositori ini memuat implementasi sistem klasifikasi 4 instrumen musik (`Drum`, `Guitar`, `Piano`, dan `Violin`) otomatis berbasis pemrosesan sinyal audio dan *Machine Learning* pada *Musical Instruments Sound Dataset*. Seluruh algoritma klasifikasi (*Random Forest* berbasis *Entropy* dan *Information Gain*), prosedur *Stratified 5-Fold Cross Validation*, serta perhitungan metrik evaluasi dibangun secara mandiri (*from scratch*) menggunakan `NumPy` dan pustaka standar Python tanpa pustaka pembelajaran mesin eksternal (`scikit-learn`, `tensorflow`, `pytorch`, atau `xgboost`).

- **Aplikasi Web Aktif (Streamlit Community Cloud):** [https://pp-klasifikasi-instrumen-musik-kelompok3.streamlit.app/](https://pp-klasifikasi-instrumen-musik-kelompok3.streamlit.app/)
- **Spesifikasi Teknis Lengkap:** [context.md](context.md)

Proyek ini disusun untuk memenuhi tugas *Project Team Based* mata kuliah Pengenalan Pola, Program Studi Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Udayana (2026).

---

## Tim Penyusun (Kelompok 3)
**Mata Kuliah:** Pengenalan Pola

**Dosen Pengampu:** Luh Arida Ayu Rahning Putri, S.Kom., M.Cs.

| Nama Mahasiswa | NIM |
| :--- | :---: |
| Gede Nicholas Tejasukmana Putra | 2308561074 |
| Ida Bagus Gede Widiastana Bawaskara | 2308561097 |
| Maria Dorteah Rumpumbo | 2308561143 |

---

## Spesifikasi Utama & Kepatuhan Batasan

1. **Dataset *Musical Instruments Sound Dataset* & Rekonsiliasi Metadata:**
   - Dataset bawaan terdiri atas **2.628 berkas latih** (`700 Drum`, `700 Guitar`, `528 Piano`, `700 Violin`) dan **80 berkas uji** (tepat 20 sampel per kelas). Seluruh **2.708 berkas audio `.wav` valid** berhasil diekstraksi ke [Data/extracted_features.csv](Data/extracted_features.csv) dengan **0 berkas gagal** ([results/skipped_files.txt](results/skipped_files.txt)).
   - Rekonsiliasi deterministik metadata pada [train.py](train.py): `Data/Metadata_Train.csv` (2.629 baris) memuat 700 konflik label `Sound_Drum`/`Sound_Violin` serta 1 konflik tambahan pada `loop-16247.wav` (`Sound_Piano`), sementara 700 berkas biola aktual pada folder latih tidak tercatat di CSV. Baris konflik non-`Sound_Drum` dihapus (mempertahankan label `Drum`) dan 700 berkas tak terdaftar dipetakan ke `Violin` sehingga tepat berjumlah 2.628 berkas unik. Pada `Data/Metadata_Test.csv`, salah ketik `Sound_Guiatr` (20 berkas) dinormalisasi menjadi `Guitar`.
   - Data uji (80 berkas) terisolasi sepenuhnya dan tidak pernah dilibatkan dalam validasi silang maupun pemilihan hyperparameter.

2. **Prapemrosesan & Ekstraksi 42 Fitur Akustik (`22.050 Hz`, Mono, Durasi Utuh):**
   - **Prapemrosesan Seragam ([src/features.py](src/features.py)):** Pembacaan sinyal utuh pada rentang float `-1,0` sampai `1,0`, konversi ke `mono` melalui rerata antarsaluran, dan *resampling* ke `22.050 Hz` tanpa pemotongan durasi maupun segmentasi.
   - **Jalur 1: MFCC (40 fitur):** *Pre-emphasis* `0,97`, panjang *frame* 25 ms (`551` sampel), pergeseran 10 ms (`220` sampel), *Hamming window*, FFT `1.024` titik (`center=False`), 40 *Mel-filterbank* (`0` sampai `11.025 Hz`, `htk=False`, `power=1.0`), logaritma natural, dan DCT Tipe-II ortonormal 20 koefisien yang dirangkum menjadi 20 *mean* dan 20 *std* (`ddof=0`).
   - **Jalur 2: RMS (2 fitur):** Dihitung langsung pada sinyal hasil prapemrosesan tanpa *pre-emphasis* (`frame_length=551`, `hop_length=220`, `center=False`) dalam skala linier tanpa konversi dBFS, lalu dirangkum menjadi *mean* dan *std* (`ddof=0`).

3. **Algoritma Klasifikasi & Evaluasi Mandiri Tanpa `scikit-learn`:**
   - **`RandomForest` ([src/model_rf.py](src/model_rf.py)):** *Bootstrap sampling*, pembangunan pohon dan inferensi secara iteratif penuh berbasis `collections.deque` (tanpa rekursi), kriteria *Entropy* dan *Information Gain*, `max_features = 6`, 10 kandidat ambang berbasis persentil (`method='linear'`), seed deterministik per pohon (`random_seed + t * 10007`), fitur skala asli tanpa standarisasi, serta pemecah seri (*tie-break*) otomatis ke indeks kelas terkecil pada urutan baku `["Drum", "Guitar", "Piano", "Violin"]`.
   - **Validasi Silang & Metrik Evaluasi ([src/metrics.py](src/metrics.py)):** Implementasi mandiri *Stratified 5-Fold Cross Validation* (`random_seed = 42`), *Confusion Matrix* 4x4, *Accuracy*, *Precision*, *Recall*, *F1-Score* per kelas, dan rata-rata makro.

4. **Penyimpanan Statis & Pemrosesan Memori:**
   - Tidak menggunakan basis data; komponen operasional model terpilih (`num_features`, `instrument_labels`, `rf_trees`) diekspor ke berkas statis [model.json](model.json).
   - Pada aplikasi inferensi ([app.py](app.py)), berkas audio yang diunggah pengguna dibaca langsung dari memori (`bytes` / `io.BytesIO`) tanpa disimpan permanen ke disk.

5. **Validasi Berkas Unggahan Berjenjang (4 Tahap):**
   - Cek 1: Validasi ekstensi `.wav`, ukuran `> 0 byte`, keterbacaan header format `WAV`, dan `samplerate > 0`.
   - Cek 2: Validasi jumlah sampel pada header `> 0` (`info.frames > 0`).
   - Cek 3: Validasi durasi aktual langsung dari header pada rentang `1,0` sampai `130,0` detik tanpa memuat sinyal utuh terlebih dahulu.
   - Cek 4: Deteksi audio senyap pada sinyal asli skala float `-1,0` sampai `1,0` dengan syarat amplitudo puncak mutlak `>= 0,001`.
   - Pada pengujian lokal terhadap 5 berkas uji nyata termasuk klip terpanjang `110,23 detik` ([results/tahap8_final_check.txt](results/tahap8_final_check.txt)), waktu respons inferensi tercatat `0,0194 detik` sampai `1,8369 detik` (dengan berkas uji terpanjang `110,23 detik` selesai dalam `0,2623 detik`), seluruhnya memenuhi batas `< 10 detik` pada KN-01.

6. **Antarmuka Web Inferensi (`app.py`) & Peran Dependensi:**
   - **Desain 2 Halaman Adaptif:** Mendukung tema terang maupun gelap dengan navigasi `halaman = "Upload"` dan `halaman = "Hasil"`, serta pemuatan [model.json](model.json) (3 kunci: `num_features`, `instrument_labels`, `rf_trees`) sekali melalui `@st.cache_resource` pada `load_trained_model` berbasis jalur relatif portabel (`BASE_DIR`/`MODEL_PATH`).
   - **Halaman 1 (`Upload`):** Menampilkan info model aktif, info persyaratan dengan urutan baku dinamis `Drum, Guitar, Piano, Violin`, validasi 4 tahap langsung saat berkas diunggah (kotak hijau jika valid atau pesan penolakan spesifik jika gagal), serta tombol `Klasifikasi` yang selalu tampil (status `disabled` bila berkas tidak valid dan memunculkan `st.warning` bila ditekan sebelum ada berkas unggahan).
   - **Halaman 2 (`Hasil`):** Menjalankan `run_inference_pipeline` di memori tanpa menulis berkas unggahan ke disk, menampilkan `Instrumen Prediksi` dan `Skor Keyakinan` (`st.metric`), grafik batang horizontal `matplotlib` (`st.pyplot`) berlatar transparan, panel `Detail proses` (Model, Jumlah fitur diekstraksi, Waktu proses, dan Total distribusi skor), serta tombol `Klasifikasi Instrumen Baru`.
   - **Peran Pustaka ([requirements.txt](requirements.txt)):** `numpy>=1.22.0` untuk seluruh komputasi algoritma inti; `scipy>=1.8.0`, `librosa>=0.10.0`, dan `soundfile>=0.12.0` untuk validasi dan ekstraksi fitur audio; `pandas>=1.4.0` khusus operasi baca dan tulis berkas tabel CSV (`Data/extracted_features.csv` serta artefak evaluasi di `results/`); `matplotlib>=3.5.0` untuk pembuatan 4 gambar grafik evaluasi statis di `results/` serta grafik batang horizontal distribusi skor instrumen di `app.py`; serta `streamlit>=1.30.0` untuk antarmuka web (tanpa `scikit-learn` maupun pustaka ML eksternal lainnya).

---

## Ringkasan Hasil Eksperimen (S1 dan S2)

Evaluasi dilakukan menggunakan *Grid Search* (6 kombinasi: `max_depth` dalam `[5, 10]` dan `n_estimators` dalam `[10, 20, 30]`) dengan *Stratified 5-Fold Cross Validation* pada 2.628 data latih, dilanjutkan pelatihan ulang kombinasi terbaik dan pengujian pada 80 data uji ([results/test_evaluation_summary.csv](results/test_evaluation_summary.csv)).

| Skenario | Model | Fitur | Parameter Terbaik (5-Fold CV) | CV Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Status |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | Random Forest | 40 (MFCC) | `max_depth=10, n_estimators=30` | 0,9601 | 77,50% | 77,37% | 77,50% | 76,93% | Pembanding |
| **S2** | **Random Forest** | **42 (MFCC + RMS)** | **`max_depth=10, n_estimators=30`** | **0,9604** | **78,75%** | **78,75%** | **78,75%** | **78,45%** | **Model Terpilih** |

### Metrik Per Kelas pada 80 Data Uji (20 Berkas per Kelas)

| Skenario | Kelas | TP | FP | FN | Precision | Recall | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 | Drum | 17 | 2 | 3 | 89,47% | 85,00% | 87,18% |
| S1 | Guitar | 12 | 4 | 8 | 75,00% | 60,00% | 66,67% |
| S1 | Piano | 13 | 7 | 7 | 65,00% | 65,00% | 65,00% |
| S1 | Violin | 20 | 5 | 0 | 80,00% | 100,00% | 88,89% |
| S2 | Drum | 18 | 2 | 2 | 90,00% | 90,00% | 90,00% |
| S2 | Guitar | 12 | 4 | 8 | 75,00% | 60,00% | 66,67% |
| S2 | Piano | 13 | 9 | 7 | 59,09% | 65,00% | 61,90% |
| S2 | Violin | 20 | 2 | 0 | 90,91% | 100,00% | 95,24% |

Model terpilih adalah **S2 (Random Forest, 42 fitur MFCC + RMS)** dengan `max_depth=10`, `n_estimators=30`, Accuracy uji `78,75%`, dan Macro F1 uji `78,45%`, yang diekspor ke [model.json](model.json) berukuran `931,79 KB`. Seluruh 6 pemeriksaan otomatis *Definition of Done* tercatat berstatus `PASSED` pada [results/tahap6_train_check.txt](results/tahap6_train_check.txt).

### Catatan Analisis Objektif
- **Pengaruh Penambahan 2 Fitur RMS (S1 ke S2):** Penambahan fitur energi RMS meningkatkan *Macro F1* uji sebesar **+1,52 poin persentase** (`76,93%` ke `78,45%`) dan *Accuracy* sebesar **+1,25 poin persentase** (`77,50%` ke `78,75%`). Peningkatan ini bersifat marjinal (selisih tepat 1 berkas benar: 63/80 pada S2 dibanding 62/80 pada S1), dengan peningkatan utama pada kelas `Drum` dan `Violin`, sedangkan *precision* kelas `Piano` sedikit menurun.
- **Kesenjangan Performa CV dan Data Uji:** Rata-rata *Macro F1* 5-Fold CV pada kedua skenario mencapai sekitar `0,960`, sedangkan pada 80 data uji berada pada kisaran `0,769` sampai `0,785`. Selisih ini mengindikasikan perbedaan karakteristik akustik antara rekaman latih dan uji, terutama tumpang tindih kesalahan klasifikasi antara kelas `Guitar` dan `Piano`.
- **Konsistensi Kelas `Violin`:** Pada kedua skenario, seluruh 20 berkas uji `Violin` terklasifikasi benar (`Recall = 100,00%`), dengan *F1-Score* tertinggi pada S2 sebesar `95,24%`.

Artefak evaluasi lengkap tersedia di folder `results/`, termasuk [results/cv_tuning_results.csv](results/cv_tuning_results.csv), [results/best_hyperparameters.json](results/best_hyperparameters.json), [results/per_class_metrics.csv](results/per_class_metrics.csv), [results/confusion_matrices.json](results/confusion_matrices.json), serta 4 visualisasi 300 DPI ([results/cm_S1.png](results/cm_S1.png), [results/cm_S2.png](results/cm_S2.png), [results/macro_metrics_comparison.png](results/macro_metrics_comparison.png), dan [results/per_class_metrics_comparison.png](results/per_class_metrics_comparison.png)).

---

## Struktur Direktori Proyek

```text
program/
├── context.md                              # Spesifikasi teknis dan acuan sistem
├── README.md                               # Dokumentasi repositori
├── .gitignore                              # Pengecualian env lokal dan audio mentah
├── requirements.txt                        # Daftar dependensi pustaka Python
├── Data/
│   ├── .gitkeep
│   ├── extracted_features.csv              # Cache 42 fitur akustik dari 2.708 berkas valid
│   ├── Metadata_Train.csv                  # Metadata data latih (lokal, diabaikan Git)
│   ├── Metadata_Test.csv                   # Metadata data uji (lokal, diabaikan Git)
│   ├── Train_submission/Train_submission/  # 2.628 berkas .wav latih (lokal, diabaikan Git)
│   └── Test_submission/Test_submission/    # 80 berkas .wav uji (lokal, diabaikan Git)
├── src/
│   ├── __init__.py
│   ├── features.py                         # Validasi 4 tahap, prapemrosesan, & ekstraksi 42 fitur
│   ├── metrics.py                          # Stratified 5-Fold CV & metrik evaluasi mandiri
│   └── model_rf.py                         # Implementasi mandiri RandomForest iteratif
├── results/
│   ├── .gitkeep
│   ├── skipped_files.txt                   # Log berkas dataset yang dilewati (0 gagal)
│   ├── cv_tuning_results.csv               # Hasil Grid Search 5-Fold CV (12 kombinasi)
│   ├── best_hyperparameters.json           # Hyperparameter terbaik S1/S2 & skenario terpilih
│   ├── test_evaluation_summary.csv         # Ringkasan evaluasi S1-S2 pada 80 data uji
│   ├── per_class_metrics.csv               # Precision, Recall, dan F1 per instrumen (8 baris)
│   ├── confusion_matrices.json             # Matriks 4x4 untuk skenario S1 dan S2
│   ├── cm_S1.png                           # Heatmap Confusion Matrix S1 (300 DPI)
│   ├── cm_S2.png                           # Heatmap Confusion Matrix S2 (300 DPI)
│   ├── macro_metrics_comparison.png        # Grafik perbandingan metrik makro S1 vs S2 (300 DPI)
│   ├── per_class_metrics_comparison.png    # Grafik perbandingan metrik per kelas (300 DPI)
│   └── tahap2_features_check.txt ... tahap8_final_check.txt  # Log verifikasi tiap tahap
├── train.py                                # Skrip ekstraksi, pelatihan S1-S2, plot, & ekspor model.json
├── app.py                                  # Aplikasi web Streamlit untuk inferensi online
└── model.json                              # Parameter model terpilih (S2, Random Forest, 931,79 KB)
```

---

## Panduan Menjalankan Secara Lokal

### 1. Membuat Virtual Environment & Memasang Dependensi
Pastikan Python 3.10+ telah terpasang, lalu buat virtual environment bernama `pola` dan pasang pustaka dari [requirements.txt](requirements.txt):

```powershell
python -m venv pola
pola\Scripts\python.exe -m pip install --upgrade pip
pola\Scripts\python.exe -m pip install -r requirements.txt
```

Catatan: `librosa` membawa `scikit-learn` sebagai dependensi transitif bawaan. Karena seluruh pipeline di proyek ini tidak menggunakan `scikit-learn`, paket transitif tersebut dapat dicopot tanpa mengganggu ekstraksi MFCC/RMS:

```powershell
pola\Scripts\python.exe -m pip uninstall -y scikit-learn
```

### 2. Menjalankan Aplikasi Inferensi Secara Langsung
Berkas [model.json](model.json) sudah tersedia di repositori, sehingga aplikasi web dapat langsung dijalankan tanpa pelatihan ulang:

```powershell
pola\Scripts\python.exe -m streamlit run app.py
```

### 3. Menjalankan Pelatihan Ulang Model (*Offline*) & Pembuatan Grafik
- **Menjalankan pelatihan ulang S1/S2, evaluasi 80 data uji, ekspor `model.json`, pembuatan grafik, dan 6 cek otomatis menggunakan cache [Data/extracted_features.csv](Data/extracted_features.csv):**
  ```powershell
  pola\Scripts\python.exe train.py
  ```
- **Membuat ulang 4 gambar grafik evaluasi di `results/` tanpa melatih ulang model:**
  ```powershell
  pola\Scripts\python.exe train.py --plots-only
  ```
  > **Catatan Dataset:** Berkas audio mentah pada `Data/Train_submission/`, `Data/Test_submission/`, serta `Data/Metadata_Train.csv` dan `Data/Metadata_Test.csv` tidak diunggah ke GitHub karena ukurannya besar dan dikecualikan melalui [.gitignore](.gitignore). Jika ingin mengekstraksi fitur ulang dari audio mentah, letakkan kembali struktur dataset bawaan tersebut di dalam folder `Data/` lalu hapus `Data/extracted_features.csv` sebelum menjalankan `train.py`.

---

## Ringkasan Deployment

Aplikasi web dideploy menggunakan **Streamlit Community Cloud** yang terhubung langsung ke repositori GitHub proyek ini:
- **Entry Point:** [app.py](app.py)
- **Dependensi:** [requirements.txt](requirements.txt)
- **Model Inferensi Statis:** [model.json](model.json) (dimuat satu kali menggunakan `@st.cache_resource` pada `load_trained_model` berbasis jalur relatif portabel `BASE_DIR`/`MODEL_PATH`).
- **Tautan Akses Daring:** [https://pp-klasifikasi-instrumen-musik-kelompok3.streamlit.app/](https://pp-klasifikasi-instrumen-musik-kelompok3.streamlit.app/)
