import io
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from scipy.fftpack import dct


# Jalankan 4 pemeriksaan validasi audio secara berurutan pada buffer memori
def validate_audio(audio_bytes: bytes, filename: str) -> tuple[bool, str]:
    # Cek 1: Ekstensi .wav, ukuran > 0, header terbaca berformat WAV, dan samplerate > 0
    if not isinstance(filename, str) or not filename.lower().endswith(".wav"):
        return False, "Format berkas tidak valid atau tidak dapat dibaca"
    if not audio_bytes or len(audio_bytes) == 0:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    try:
        info = sf.info(io.BytesIO(audio_bytes))
    except Exception:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    if info.format != "WAV" or info.samplerate <= 0:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    # Cek 2: Jumlah sampel pada header harus lebih dari 0
    if info.frames <= 0:
        return False, "Berkas audio tidak memiliki data sampel"

    # Cek 3: Durasi dari header harus berada pada rentang 1 sampai 130 detik
    duration = info.frames / float(info.samplerate)
    if not (1.0 <= duration <= 130.0):
        return False, "Durasi audio di luar rentang 1 sampai 130 detik"

    # Cek 4: Muat sinyal asli skala [-1, 1] tanpa resampling/mono dan cek ambang senyap
    try:
        signal, _ = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    if signal.size == 0:
        return False, "Berkas audio tidak memiliki data sampel"
    if not np.isfinite(signal).all():
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    peak = float(np.max(np.abs(signal)))
    if peak < 0.001:
        return False, "Audio terdeteksi senyap"

    return True, "Berkas valid dan siap diklasifikasi."


# Prapemrosesan sinyal audio menjadi 1D mono pada frekuensi sampel target secara utuh
def preprocess_audio(audio_source, target_sr: int = 22050) -> np.ndarray:
    # Siapkan sumber pembacaan seragam untuk path disk maupun buffer memori
    if isinstance(audio_source, (bytes, bytearray)):
        src = io.BytesIO(audio_source)
    elif isinstance(audio_source, io.BytesIO):
        audio_source.seek(0)
        src = audio_source
    elif isinstance(audio_source, (str, Path)):
        src = str(audio_source)
    else:
        raise TypeError("audio_source harus berupa path berkas, bytes, atau io.BytesIO")

    # Muat sinyal utuh dalam skala float32 [-1.0, 1.0]
    signal, orig_sr = sf.read(src, dtype="float32", always_2d=False)

    # Konversi ke mono melalui rerata amplitudo antarsaluran bila multi-saluran
    if signal.ndim > 1:
        y = np.mean(signal, axis=1)
    else:
        y = signal

    # Lakukan resampling ke target_sr bila frekuensi sampel asal berbeda
    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)

    return np.asarray(y, dtype=np.float32)


# Ekstraksi 40 fitur MFCC (Jalur 1) dan 2 fitur RMS (Jalur 2) dari sinyal 1D seragam
def extract_features_from_signal(y: np.ndarray, sr: int = 22050, num_features: int = 42) -> np.ndarray:
    if num_features not in (40, 42):
        raise ValueError("num_features harus bernilai 40 atau 42")

    y = np.asarray(y, dtype=np.float32)

    # Jalur 1: Pre-emphasis dengan alpha = 0.97 sebelum ekstraksi MFCC
    y_emph = np.empty_like(y)
    y_emph[0] = y[0]
    y_emph[1:] = y[1:] - 0.97 * y[:-1]

    # Jalur 1: Mel spectrogram magnitudo dengan parameter baku 25 ms / 10 ms
    S = librosa.feature.melspectrogram(
        y=y_emph,
        sr=sr,
        n_fft=1024,
        hop_length=220,
        win_length=551,
        window="hamming",
        center=False,
        n_mels=40,
        fmin=0.0,
        fmax=11025.0,
        htk=False,
        power=1.0,
    )

    # Jalur 1: Logaritma, DCT Tipe-II (20 koefisien), dan agregasi mean + std
    S_log = np.log(np.maximum(S, 1e-10))
    mfcc = dct(S_log, axis=0, type=2, norm="ortho")[:20, :]
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1, ddof=0)

    # Jalur 2: RMS linier pada sinyal asli y tanpa pre-emphasis dan agregasi mean + std
    rms = librosa.feature.rms(y=y, frame_length=551, hop_length=220, center=False)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms, ddof=0))

    # Konkatenasi vektor fitur dalam urutan tetap float64
    features = np.concatenate(
        [mfcc_mean, mfcc_std, np.array([rms_mean, rms_std], dtype=np.float64)]
    ).astype(np.float64)

    return features[:num_features]


# Jalankan prapemrosesan lalu ekstraksi fitur dari path berkas atau buffer memori
def extract_features(audio_source, num_features: int = 42) -> np.ndarray:
    y = preprocess_audio(audio_source, target_sr=22050)
    return extract_features_from_signal(y, sr=22050, num_features=num_features)


# Kembalikan daftar nama kolom fitur sesuai urutan tetap S1 (40) atau S2 (42)
def get_feature_names(num_features: int = 42) -> list[str]:
    if num_features not in (40, 42):
        raise ValueError("num_features harus bernilai 40 atau 42")

    names = [f"mfcc_mean_{i}" for i in range(20)] + [f"mfcc_std_{i}" for i in range(20)] + ["rms_mean", "rms_std"]
    return names[:num_features]
