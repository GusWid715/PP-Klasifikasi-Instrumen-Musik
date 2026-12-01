# CONTEXT & SYSTEM SPECIFICATION: KLASIFIKASI INSTRUMEN MUSIK (RANDOM FOREST)

Dokumen ini adalah sumber kebenaran tunggal (Single Source of Truth) yang diselaraskan 100% dengan rancangan sistem pada Bab III.3 laporan akademis yang telah dikunci. AI Assistant wajib membaca dan mematuhi seluruh spesifikasi, rumus matematika, parameter, struktur direktori, dan gaya koding di dalam dokumen ini sebelum menulis atau memodifikasi berkas apa pun.

## 1. ATURAN MUTLAK & GAYA KODING (STRICT GUARDRAILS)

1. **Larangan Pustaka Machine Learning:**
   - **DILARANG KERAS** mengimpor atau menggunakan `scikit-learn` (`sklearn`), `tensorflow`, `pytorch`, `xgboost`, atau pustaka pembelajaran mesin lainnya untuk bagian apa pun (termasuk Random Forest, Stratified 5-Fold CV, maupun metrik evaluasi).
   - Seluruh algoritma klasifikasi Random Forest, pembagian lipatan Stratified 5-Fold CV, dan perhitungan metrik evaluasi **WAJIB** diimplementasikan secara mandiri hanya menggunakan `numpy` dan pustaka standar Python (`collections`, `json`, `math`, dll.).
   - Pustaka `soundfile`, `librosa`, dan `scipy` **HANYA** diizinkan untuk pembacaan header/sinyal berkas audio, validasi audio, prapemrosesan sinyal, serta ekstraksi fitur akustik MFCC dan RMS sesuai parameter di dokumen ini.
   - Pustaka `pandas` **HANYA** diizinkan untuk operasi I/O baca/tulis tabel CSV (`extracted_features.csv` dan hasil evaluasi di `results/`).
   - Pustaka `matplotlib` **HANYA** diizinkan untuk pembuatan grafik evaluasi statis di `results/` serta grafik batang horizontal distribusi skor di `app.py`.

2. **Batasan Penyimpanan:**
   - Sistem tidak menggunakan basis data relasional maupun server basis data.
   - Hasil akhir pemilihan model terbaik wajib disimpan ke dalam satu berkas statis bernama `model.json` di root direktori.
   - Hasil ekstraksi fitur dari dataset disimpan sebagai cache di `Data/extracted_features.csv`.
   - Pada aplikasi inferensi (`app.py`), berkas audio yang diunggah pengguna **DILARANG** disimpan permanen ke disk; proses pembacaan dan validasi wajib menggunakan buffer memori (`io.BytesIO`).

3. **Gaya Koding (Coding Style):**
   - **Komentar Singkat Satu Baris:** Jangan menulis komentar multi-baris atau docstring panjang. Gunakan hanya komentar singkat satu baris (`# komentar singkat`) tepat di atas blok logika penting.
   - Gunakan penamaan variabel yang konsisten dengan laporan: `n_estimators`, `max_depth`, `max_features`, `random_seed`, `X_uji`, `y_uji`.
   - Kode harus modular di dalam folder `src/` agar fungsi prapemrosesan, ekstraksi fitur, dan inferensi yang sama dipanggil oleh `train.py` dan `app.py`.
   - Jangan merombak tata letak visual/UI utama yang sudah ada pada `app.py`; hubungkan logika validasi, ekstraksi fitur, dan inferensi dari `src/` serta pembacaan `model.json`.

4. **Versi Pustaka (`requirements.txt`):**
   - Gunakan `numpy>=1.22.0` (mendukung parameter `method='linear'` pada `np.percentile`), `scipy>=1.8.0`, `librosa>=0.10.0`, `soundfile>=0.12.0`, `pandas>=1.4.0`, `streamlit>=1.30.0`, `matplotlib>=3.5.0`.

---

## 2. STRUKTUR DIREKTORI PROYEK

```text
program/
├── context.md                  # Dokumen spesifikasi sistem (berkas ini)
├── Data/
│   ├── Train_submission/
│   │   └── Train_submission/   # 2.628 berkas .wav data latih bawaan dataset (datar tanpa subfolder kelas)
│   ├── Test_submission/
│   │   └── Test_submission/    # 80 berkas .wav data uji bawaan dataset (datar tanpa subfolder kelas)
│   ├── Metadata_Train.csv      # Metadata nama berkas dan label data latih
│   ├── Metadata_Test.csv       # Metadata nama berkas dan label data uji
│   └── extracted_features.csv  # Cache hasil ekstraksi 42 fitur akustik dari seluruh data latih dan uji
├── src/
│   ├── __init__.py
│   ├── features.py             # Validasi berkas audio (Subbab 3.7.1), prapemrosesan (3.4), & ekstraksi 42 fitur (3.5)
│   ├── model_rf.py             # Implementasi mandiri class RandomForest (Subbab 3.6.1 & inferensi 3.7.2)
│   └── metrics.py              # Implementasi mandiri Stratified 5-Fold CV dan Metrik Evaluasi (Subbab 3.6.2 & 3.6.3)
├── results/                    # Artefak evaluasi: cv_tuning_results.csv, best_hyperparameters.json, test_evaluation_summary.csv, confusion_matrices.json, cm_S1.png, cm_S2.png, macro_metrics_comparison.png, per_class_metrics_comparison.png
├── train.py                    # Skrip utama Fase Pembangunan Model Offline (Subbab 3.6 & KN-02)
├── app.py                      # Aplikasi Streamlit Fase Inferensi Online (Subbab 3.7, 3.8, KN-01, KN-03)
├── model.json                  # Berkas statis model terpilih (Struktur Pohon RF, Konfigurasi Fitur 40/42, Daftar 4 Label)
├── eda_instruments.ipynb       # Notebook eksplorasi dataset (tidak masuk pipeline utama)
├── README.md                   # Dokumentasi ringkas cara menjalankan proyek
├── requirements.txt            # Daftar dependensi proyek
└── .gitignore                  # Mengecualikan virtual environment, __pycache__, dan berkas sementara
```

---

## 3. SPESIFIKASI VALIDASI, PRAPEMROSESAN, & EKSTRAKSI FITUR (`src/features.py`)

### 3.1. Urutan Validasi Berkas Audio (Subbab 3.7.1)
Diterapkan secara berurutan pada buffer berkas unggahan di `app.py` (gagal pada satu tahap langsung mengembalikan pesan penolakan spesifik dan menghentikan proses):
1. **Pemeriksaan Format `.wav` Terbaca:** Periksa ekstensi `.wav` (case-insensitive) dan keterbacaan header menggunakan `soundfile.info(io.BytesIO(audio_bytes))` sekaligus memastikan `samplerate > 0`. Berkas selain `.wav`, berukuran `0 byte`, atau rusak ditolak dengan pesan persis:
   `"Format berkas tidak valid atau tidak dapat dibaca"`
2. **Pemeriksaan Jumlah Sampel pada Header:** Periksa `info.frames > 0`. Jika `<= 0`, tolak dengan pesan persis:
   `"Berkas audio tidak memiliki data sampel"`
3. **Pemeriksaan Durasi dari Header:** Hitung durasi langsung dari header tanpa memuat sinyal utuh: `durasi = info.frames / float(info.samplerate)`. Syarat lolos: `1.0 <= durasi <= 130.0` detik (mengikuti rentang durasi dataset 1,06 sampai 128,06 detik). Jika di luar rentang, tolak dengan pesan persis:
   `"Durasi audio di luar rentang 1 sampai 130 detik"`
4. **Pemeriksaan Audio Senyap:** Muat sinyal pada frekuensi sampel asli dalam skala float `-1.0` sampai `1.0` tanpa resampling dan tanpa konversi mono (`soundfile.read(io.BytesIO(audio_bytes), dtype='float32', always_2d=False)`), lalu hitung amplitudo puncak mutlak `np.max(np.abs(signal))`. Syarat lolos: `>= 0.001`. Jika `< 0.001`, tolak dengan pesan persis:
   `"Audio terdeteksi senyap"`

### 3.2. Prapemrosesan Audio (Subbab 3.4)
Diterapkan secara seragam pada 2.628 data latih, 80 data uji, dan 1 berkas audio unggahan yang lolos validasi:
1. Muat sinyal audio secara utuh dalam nilai numerik desimal (`float32`/`float64`) pada rentang amplitudo `-1.0` sampai `1.0` tanpa pemotongan durasi dan tanpa segmentasi.
2. Konversi ke saluran tunggal (`mono`) melalui rerata amplitudo antar saluran.
3. Lakukan *resampling* ke frekuensi sampel `22050` Hz agar pengubahan frekuensi sampel berjalan pada satu saluran saja.
4. Luaran: sinyal audio 1D seragam (`mono`, `22050` Hz, durasi utuh).

### 3.3. Ekstraksi 42 Fitur Akustik (Subbab 3.5)
Dijalankan melalui dua jalur independen dari sinyal audio 1D seragam `y` yang sama:
1. **Jalur 1: MFCC (40 Fitur):**
   - **Pre-emphasis:** Terapkan $y_{\text{emph}}[n] = y[n] - 0,97 \cdot y[n-1]$ ($\alpha = 0,97$).
   - **Frame Blocking & Windowing:** Panjang frame `25 ms` (`win_length = 551` sampel pada 22.050 Hz), pergeseran `10 ms` (`hop_length = 220` sampel, tumpang tindih sekitar 60%), jendela `window = 'hamming'`, `center = False`.
   - **FFT & Mel Filterbank:** Ukuran FFT `n_fft = 1024`, `n_mels = 40` filter segitiga pada rentang `fmin = 0.0` hingga `fmax = 11025.0` Hz, `htk = False`, spektrum magnitudo (`power = 1.0`).
   - **Logaritma & DCT:** Terapkan logaritma `S_log = np.log(np.maximum(S, 1e-10))`, lalu transformasikan dengan DCT Tipe-II (`scipy.fftpack.dct(S_log, axis=0, type=2, norm='ortho')[:20, :]`) untuk mengambil 20 koefisien pertama.
   - **Agregasi:** Hitung `mfcc_mean = np.mean(mfcc, axis=1)` (20 fitur) dan `mfcc_std = np.std(mfcc, axis=1, ddof=0)` (20 fitur).
2. **Jalur 2: RMS (2 Fitur):**
   - Gunakan sinyal asli hasil prapemrosesan `y` **tanpa pre-emphasis**.
   - **Frame Blocking:** Panjang frame `25 ms` (`frame_length = 551`) dan pergeseran `10 ms` (`hop_length = 220`), `center = False`.
   - **Perhitungan RMS Linier:** Hitung akar rerata kuadrat amplitudo per frame secara linier **tanpa konversi ke desibel (dBFS)**.
   - **Agregasi:** Hitung `rms_mean = np.mean(rms)` (1 fitur) dan `rms_std = np.std(rms, ddof=0)` (1 fitur).
3. **Konkatenasi & Penyusunan Vektor Fitur:**
   - Urutan tetap 42 fitur (`float64`): `[mfcc_mean_0..19, mfcc_std_0..19, rms_mean, rms_std]`.
   - **S1:** 40 fitur pertama (`vektor[:40]`).
   - **S2:** seluruh 42 fitur (`vektor[:42]`).
   - Simpan matriks hasil ekstraksi dataset ke `Data/extracted_features.csv` dengan kolom: `split` (`train` atau `test`), `filename`, `label`, `label_idx`, dan 42 kolom fitur.

---

## 4. SPESIFIKASI ALGORITMA RANDOM FOREST (`src/model_rf.py`)

Urutan baku 4 label instrumen (indeks `0` sampai `3`, urut abjad, dikunci untuk aturan pemecah seri):
`["Drum", "Guitar", "Piano", "Violin"]`

### 4.1. Pelatihan Random Forest (Subbab 3.6.1)
- **Masukan & Parameter:** Matriks fitur `X` pada skala asli (tanpa standardisasi), label `y`, `n_estimators`, `max_depth`, `max_features = 6`, kriteria `Entropy`, dan `random_seed = 42`.
- **Skema Seed Deterministik per Pohon:** Untuk pohon ke-$t$ ($t = 0, \dots, n_{\text{estimators}}-1$), buat generator acak lokal `tree_rng = np.random.default_rng(random_seed + t * 10007)` agar setiap pohon unik namun 100% reprodusibel.
- **Pembangunan Pohon Iteratif berbasis Antrean (`collections.deque`):**
  - Ambil sampel bootstrap sebanyak $n$ data secara acak dengan pengembalian: `boot_idx = tree_rng.choice(n, size=n, replace=True)`.
  - Masukkan simpul akar ke dalam antrean dengan kedalaman awal `d = 1`.
  - **Aturan Simpul Daun (Majority Voting & Tie-Break):** Hitung frekuensi tiap kelas dengan `np.bincount(y_node, minlength=4)` dan tetapkan label dengan `int(np.argmax(counts))` (jika seri, otomatis memilih indeks kelas terkecil).
  - Selama antrean belum kosong, keluarkan satu simpul:
    - Hitung Entropy:
      $$\text{Entropy}(S) = -\sum_{c=0}^{3} p_c \log_2(p_c) \quad (\text{untuk } p_c > 0)$$
    - Jika `Entropy <= 1e-12` ATAU `d >= max_depth`, bentuk **Simpul Daun**.
    - Pilih `max_features = 6` indeks fitur secara acak tanpa pengembalian: `feat_indices = tree_rng.choice(num_features, size=6, replace=False)`.
    - Untuk setiap fitur terpilih:
      - Hitung hingga 10 kandidat ambang batas dari persentil ke-$\frac{100k}{11}$ untuk $k = 1, \dots, 10$ menggunakan interpolasi linier `np.percentile(col_values, [100 * k / 11 for k in range(1, 11)], method='linear')`, lalu hapus duplikat dengan `np.unique(...)`.
      - Untuk setiap kandidat ambang $\theta$, pecah menjadi simpul anak kiri ($\le \theta$) dan simpul anak kanan ($> \theta$). Jika salah satu anak kosong, lewati.
      - Hitung Information Gain:
        $$\text{IG}(S, \theta) = \text{Entropy}(S) - \left( \frac{|S_{\text{kiri}}|}{|S|} \text{Entropy}(S_{\text{kiri}}) + \frac{|S_{\text{kanan}}|}{|S|} \text{Entropy}(S_{\text{kanan}}) \right)$$
    - Ambil pasangan `(best_feat, best_thresh)` dengan `IG` tertinggi.
    - Jika `best_ig <= 0.0` (atau tidak ada pemecahan valid), bentuk **Simpul Daun**.
    - Jika `best_ig > 0.0`, pecah simpul menjadi anak kiri (`<= best_thresh`) dan anak kanan (`> best_thresh`), lalu masukkan keduanya ke antrean dengan kedalaman `d + 1`.

### 4.2. Inferensi & Skor Keyakinan (Subbab 3.6.3 & 3.7.2)
- Setiap pohon menelusuri vektor fitur pada skala asli dari simpul akar hingga simpul daun dan memberikan 1 suara kelas.
- Hitung **Skor Keyakinan** untuk keempat kelas:
  $$P_k = \frac{\text{suara kelas } k}{\text{jumlah pohon}}$$
  (ditampilkan dalam persentase $P_k \times 100\%$ pada antarmuka sehingga total keempat kelas selalu 100%).
- Tetapkan **Instrumen Prediksi** melalui `int(np.argmax(P))` (jika seri, otomatis memilih indeks kelas terkecil) dan petakan ke `Daftar 4 Label`.
- Nilai `Skor Keyakinan` berfungsi sebagai ukuran relatif proporsi suara pohon, bukan probabilitas yang terkalibrasi secara statistik.

---

## 5. VALIDASI SILANG, TUNING, PENGUJIAN, & PEMILIHAN MODEL (`src/metrics.py` & `train.py`)

1. **Pembagian Data Bawaan Dataset:**
   - **Data Latih:** 2.628 berkas `.wav` (700 Guitar, 700 Drum, 700 Violin, 528 Piano).
   - **Data Uji:** 80 berkas `.wav`.
   - Data uji tidak pernah dilibatkan dalam validasi silang maupun pemilihan hyperparameter.
   - **Lokasi Folder Audio Aktual:** Data latih berada di `Data/Train_submission/Train_submission/` (2.628 berkas `.wav` datar tanpa subfolder kelas) dan data uji berada di `Data/Test_submission/Test_submission/` (80 berkas `.wav` datar tanpa subfolder kelas).
   - **Kolom Metadata & Rekonsiliasi Berkas:** Kedua CSV (`Data/Metadata_Train.csv` dan `Data/Metadata_Test.csv`) memakai kolom `FileName` dan `Class`. `Metadata_Test.csv` cocok 100% (80 baris, 20 per kelas); `Metadata_Train.csv` memuat 2.629 baris dengan 700 nama berkas `Sound_Drum` berkonflik sebagai `Sound_Violin` (dan `loop-16247.wav` juga sebagai `Sound_Piano`) sementara 700 berkas violin di folder tidak tercatat di CSV, sehingga baris konflik non-`Sound_Drum` dihapus dan 700 berkas tak terdaftar dipetakan ke `Violin` (total 2.628 berkas unik).
   - **Pemetaan Eksak Label CSV ke Urutan Baku:** `Sound_Drum` -> `"Drum"` (`0`), `Sound_Guitar` dan `Sound_Guiatr` (salah ketik di `Metadata_Test.csv`) -> `"Guitar"` (`1`), `Sound_Piano` -> `"Piano"` (`2`), `Sound_Violin` -> `"Violin"` (`3`).

2. **Stratified 5-Fold CV pada Data Latih (Subbab 3.6.2):**
   - Dibentuk **satu kali** sebelum perulangan skenario S1 dan S2 menggunakan `random_seed = 42` agar kedua skenario dievaluasi pada partisi fold yang identik.
   - Untuk setiap kelas `c = 0..3`, acak indeks data latih kelas tersebut lalu bagi merata ke 5 fold menggunakan `np.array_split(class_indices, 5)`.

3. **Skenario & Ruang Pencarian Grid Search (Subbab 3.6.2):**
   - **S1:** 40 fitur MFCC (`X[:, :40]`).
   - **S2:** 42 fitur gabungan MFCC dan RMS (`X[:, :42]`).
   - **Grid RF (6 kombinasi):** `max_depth` $\in [5, 10]$ dan `n_estimators` $\in [10, 20, 30]$ (`max_features = 6`, `Kriteria = Entropy`).
   - **Seleksi Hyperparameter:** Pilih kombinasi dengan rerata `Macro F1` tertinggi dari 5 fold. Jika seri, pilih **`max_depth` terkecil terlebih dahulu, diikuti `n_estimators` terkecil** (terpenuhi alami dengan iterasi luar `max_depth = [5, 10]`, iterasi dalam `n_estimators = [10, 20, 30]`, dan pembaruan hanya bila `mean_f1 > best_f1`).
   - **Pelatihan Ulang:** Latih ulang Model RF S1 dan Model RF S2 pada keseluruhan 2.628 data latih menggunakan kombinasi hyperparameter terbaik masing-masing.

4. **Pengujian Akhir & Metrik Evaluasi pada 80 Data Uji (Subbab 3.6.3):**
   - Susun `Confusion Matrix` $CM \in \mathbb{Z}^{4 \times 4}$ (baris = label aktual, kolom = label prediksi).
   - `Accuracy = np.trace(CM) / np.sum(CM)`.
   - Untuk setiap kelas $k = 0, \dots, 3$:
     - $TP_k = CM[k, k]$, $FP_k = \sum_{i \neq k} CM[i, k]$, $FN_k = \sum_{j \neq k} CM[k, j]$.
     - $\text{Precision}_k = TP_k / (TP_k + FP_k)$ jika penyebut $> 0$, selain itu `0.0`.
     - $\text{Recall}_k = TP_k / (TP_k + FN_k)$ jika penyebut $> 0$, selain itu `0.0`.
     - $\text{F1}_k = \frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$ jika penyebut $> 0$, selain itu `0.0`.
   - `Macro Precision`, `Macro Recall`, dan `Macro F1` adalah rata-rata aritmetika (`np.mean`) dari keempat nilai kelas tersebut.

5. **Pemilihan Skenario Terbaik & Dokumentasi Evaluasi (Subbab 3.6.3):**
   - Jika `Macro F1 S2 > Macro F1 S1`, tetapkan S2 (42 fitur) beserta Model RF S2 sebagai model terpilih.
   - Jika `Macro F1 S1 >= Macro F1 S2` (S1 unggul atau seri), tetapkan S1 (40 fitur) beserta Model RF S1 demi efisiensi dimensi fitur.
   - Simpan hasil tuning CV, hyperparameter terbaik, metrik evaluasi uji S1 dan S2, serta Confusion Matrix $4 \times 4$ ke folder `results/` sebagai laporan untuk Administrator.

---

## 6. KONTRAK SKEMA `model.json` (Subbab 3.6.3 & 3.7.2)

Sesuai rancangan DFD Level 1 dan Subbab 3.6.3, `model.json` hanya menyimpan komponen operasional yang diperlukan untuk inferensi (tanpa menyimpan skor CV maupun metrik evaluasi):

```json
{
  "num_features": 42,
  "instrument_labels": ["Drum", "Guitar", "Piano", "Violin"],
  "rf_trees": [
    {
      "is_leaf": false,
      "leaf_label": null,
      "feature_idx": 3,
      "threshold": -12.45,
      "left": {"is_leaf": true, "leaf_label": 1, "feature_idx": null, "threshold": null, "left": null, "right": null},
      "right": {"is_leaf": true, "leaf_label": 0, "feature_idx": null, "threshold": null, "left": null, "right": null}
    }
  ]
}
```

---

## 7. SPESIFIKASI ANTARMUKA STREAMLIT (`app.py`, Subbab 3.8)

- Pertahankan desain 2 halaman adaptif tema terang/gelap (`halaman = "Upload"` Pengunggahan Audio, `halaman = "Hasil"` Hasil Klasifikasi).
- Muat `model.json` menggunakan `@st.cache_resource` berbasis path relatif portabel agar tidak dibaca ulang setiap unggahan; tampilkan pesan galat yang aman jika `model.json` belum tersedia.
- **Halaman 1:** Jalankan 4 pemeriksaan validasi dari `src/features.py` saat berkas diunggah. Tampilkan nama berkas, ukuran (koma desimal), pemutar audio, dan kotak hijau `"Berkas valid dan siap diklasifikasi."` jika valid, atau pesan penolakan spesifik jika gagal. Tombol `Klasifikasi` selalu tampil dalam status nonaktif (`disabled`) bila berkas tidak valid dan menampilkan peringatan `st.warning` bila ditekan sebelum berkas diunggah.
- **Halaman 2:** Saat tombol `Klasifikasi` ditekan pada berkas valid, jalankan pipeline inferensi di memori dengan pengukuran waktu (`time.perf_counter()`, target `< 10 detik` sesuai KN-01). Tampilkan `Instrumen Prediksi` dan `Skor Keyakinan` (`st.metric`), grafik batang horizontal `matplotlib` (`st.pyplot`) `Distribusi Skor Instrumen` (4 kelas, latar transparan adaptif tema), panel `Detail proses` (Model: `Random Forest`, Jumlah fitur diekstraksi: `40 (MFCC 40)` atau `42 (MFCC 40 + RMS 2)`, Waktu proses dalam koma desimal, Total distribusi skor), serta tombol `Klasifikasi Instrumen Baru`.

---

## 8. DEFINITION OF DONE (PEMERIKSAAN OTOMATIS WAJIB)

Sebelum fase pembangunan model dinyatakan selesai, `train.py` wajib menjalankan verifikasi otomatis berikut dan mencetak status `PASSED`:
1. **Cek Ekstraksi Fitur:** `Data/extracted_features.csv` terbentuk lengkap memuat 2.628 baris `train` dan 80 baris `test` dengan tepat 42 kolom fitur numerik tanpa nilai `NaN` atau `Inf`.
2. **Cek Validasi Silang & Evaluasi:** Berkas `results/cv_tuning_results.csv` (12 baris: 2 skenario $\times$ 6 kombinasi), `results/best_hyperparameters.json`, `results/test_evaluation_summary.csv` (2 baris: S1 dan S2), dan `results/confusion_matrices.json` (2 matriks $4 \times 4$ yang masing-masing berjumlah total 80) terbentuk lengkap.
3. **Cek `model.json`:** Berkas `model.json` terbentuk di root direktori, valid dibaca `json.load`, memuat tepat kunci `num_features` (`40` atau `42`), `instrument_labels` (panjang 4), dan `rf_trees` (jumlah pohon sesuai `n_estimators` terbaik skenario terpilih).
4. **Cek Inferensi 1 Sampel:** Jumlah persentase distribusi skor keempat instrumen memenuhi `abs(sum(scores_percent) - 100.0) < 1e-4` dan indeks `argmax` sesuai dengan `Instrumen Prediksi`.
5. **Cek Reprodusibilitas (KN-02):** Dua kali eksekusi pelatihan ulang skenario terpilih dengan `random_seed = 42` menghasilkan nilai `Macro F1` pada 80 data uji yang 100% identik (`abs(f1_run1 - f1_run2) == 0.0`).
6. **Cek Larangan Pustaka ML:** Tidak ada pernyataan `import sklearn` atau `from sklearn` di seluruh berkas `.py` di dalam proyek.