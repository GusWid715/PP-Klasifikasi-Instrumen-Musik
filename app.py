import json
import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from src.features import extract_features, validate_audio
from src.model_rf import RandomForest

# Jalur portabel ke berkas statis model terpilih
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.json")

# CSS adaptif untuk tema terang dan gelap
APP_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
div.stButton > button {
    background-color: #3B82F6;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    padding: 0.5rem 1.25rem;
}
div.stButton > button:hover {
    background-color: #2563EB;
    color: #FFFFFF;
}
div.stButton > button:disabled {
    background-color: #93C5FD;
    color: #E2E8F0;
    opacity: 0.6;
}
[data-testid="stMetric"] {
    text-align: center;
    padding: 0.5rem 0.25rem;
}
[data-testid="stMetricValue"] {
    color: #3B82F6;
    font-weight: 700;
}
</style>
"""


# Format ukuran berkas dalam KB dengan pemisah ribuan titik dan koma desimal
def format_size_kb(size_bytes: int) -> str:
    size_kb = size_bytes / 1024.0
    formatted = f"{size_kb:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{formatted} KB"


# Format nilai persentase dengan 2 angka di belakang koma
def format_percent(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + "%"


# Format durasi waktu proses dengan 2 angka di belakang koma
def format_seconds(seconds: float) -> str:
    return f"{seconds:.2f}".replace(".", ",") + " detik"


# Muat model Random Forest terlatih satu kali dari model.json ke cache resource
@st.cache_resource
def load_trained_model(model_path: str = MODEL_PATH) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {model_path}")

    with open(model_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    required_keys = {"num_features", "instrument_labels", "rf_trees"}
    if not isinstance(payload, dict) or set(payload.keys()) != required_keys:
        raise ValueError("Skema model.json harus memuat tepat kunci num_features, instrument_labels, dan rf_trees")

    model, num_features, instrument_labels = RandomForest.from_model_dict(payload)
    return {
        "model": model,
        "num_features": int(num_features),
        "instrument_labels": list(instrument_labels),
        "n_estimators": len(model.trees),
    }


# Jalankan pipeline validasi, ekstraksi fitur, dan inferensi murni di memori
def run_inference_pipeline(raw_bytes: bytes, filename: str, model_bundle: dict) -> dict:
    t0 = time.perf_counter()
    is_valid, message = validate_audio(raw_bytes, filename)
    if not is_valid:
        return {
            "ok": False,
            "message": message,
            "elapsed_sec": float(time.perf_counter() - t0),
        }

    try:
        feat_vec = extract_features(raw_bytes, num_features=model_bundle["num_features"])
        labels = model_bundle["instrument_labels"]
        pred = model_bundle["model"].predict_with_confidence(feat_vec, labels=labels)
        scores_percent = pred["scores_percent"]
        scores_by_instrument = {
            labels[i]: float(scores_percent[i]) for i in range(len(labels))
        }
        return {
            "ok": True,
            "message": "Klasifikasi berhasil.",
            "predicted_instrument": pred["pred_label"],
            "predicted_idx": int(pred["pred_idx"]),
            "confidence_percent": float(pred["confidence_percent"]),
            "scores_percent": scores_percent,
            "scores_by_instrument": scores_by_instrument,
            "elapsed_sec": float(time.perf_counter() - t0),
            "num_features": int(model_bundle["num_features"]),
            "n_estimators": int(model_bundle["n_estimators"]),
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Gagal memproses klasifikasi audio: {exc}",
            "elapsed_sec": float(time.perf_counter() - t0),
        }


# Bangun grafik batang horizontal distribusi skor instrumen adaptif tema terang/gelap
def create_score_chart(
    scores_by_instrument: dict,
    predicted_instrument: str,
    instrument_order: list[str] | None = None,
):
    order_list = (
        list(instrument_order)
        if instrument_order is not None
        else list(scores_by_instrument.keys())
    )
    idx_map = {name: i for i, name in enumerate(order_list)}

    # Urutkan menaik agar instrumen pemenang selalu tampil pada batang paling atas
    sorted_items = sorted(
        scores_by_instrument.items(),
        key=lambda item: (
            float(item[1]),
            item[0] == predicted_instrument,
            -idx_map.get(item[0], len(order_list)),
        ),
    )

    labels = [item[0] for item in sorted_items]
    values = [float(item[1]) for item in sorted_items]
    colors = [
        "#2563EB" if lbl == predicted_instrument else "#60A5FA" for lbl in labels
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, color="#64748B")

    max_val = max(values) if values else 0.0
    ax.set_xlim(0.0, max(35.0, max_val + 18.0))
    ticks = [t for t in ax.get_xticks() if 0.0 <= t <= 100.0]
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", colors="#64748B")
    ax.tick_params(axis="y", colors="#64748B")
    ax.set_xlabel("Skor Keyakinan (%)", fontsize=10, color="#64748B")

    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    # Tampilkan label persentase di ujung kanan setiap batang
    for i, (lbl, val) in enumerate(zip(labels, values)):
        is_winner = lbl == predicted_instrument
        ax.text(
            val + 1.0,
            i,
            format_percent(val),
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if is_winner else "normal",
            color="#3B82F6" if is_winner else "#64748B",
        )

    fig.tight_layout()
    return fig


# Render Halaman 1 untuk unggah berkas audio, validasi, dan pemicu klasifikasi
def halaman_upload(model_bundle: dict) -> None:
    st.markdown(
        "<h1 style='text-align: center; font-size: 32px;'>Klasifikasi Instrumen Musik</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center;'>Unggah klip audio berformat WAV untuk memprediksi instrumen musiknya secara otomatis menggunakan Random Forest.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown(
        f"**Model aktif:** Random Forest ({model_bundle['num_features']} fitur, {model_bundle['n_estimators']} pohon)"
    )

    # Terima semua ekstensi agar berkas non-WAV tetap ditangani validasi spesifik
    uploaded_file = st.file_uploader(
        "Pilih Berkas Audio",
        type=None,
        key=f"audio_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )

    st.caption(
        f"**Info:** Format WAV | Durasi klip 1 sampai 130 detik | 4 Instrumen yang dikenali: {', '.join(model_bundle['instrument_labels'])}"
    )

    raw_bytes = None
    is_valid = False

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        st.write(f"**Nama berkas:** `{uploaded_file.name}` ({format_size_kb(len(raw_bytes))})")
        is_valid, val_msg = validate_audio(raw_bytes, uploaded_file.name)
        if is_valid:
            st.audio(raw_bytes, format="audio/wav")
            st.success(val_msg)
        else:
            st.session_state.pop("hasil", None)
            st.error(val_msg)

    # Tampilkan tombol Klasifikasi selalu aktif saat kosong dan nonaktif bila berkas tidak valid
    if st.button("Klasifikasi", disabled=(uploaded_file is not None and not is_valid)):
        if uploaded_file is None:
            st.session_state.pop("hasil", None)
            st.warning(
                "Harap unggah berkas audio .wav terlebih dahulu sebelum menekan tombol Klasifikasi."
            )
            return

        with st.spinner("Memvalidasi dan mengklasifikasi audio..."):
            try:
                result = run_inference_pipeline(raw_bytes, uploaded_file.name, model_bundle)
            except Exception as exc:
                result = {"ok": False, "message": f"Terjadi kesalahan saat memproses audio: {exc}"}

        if not result.get("ok"):
            st.session_state.pop("hasil", None)
            st.error(result["message"])
            return

        result["file_name"] = uploaded_file.name
        result["file_bytes"] = raw_bytes
        st.session_state.hasil = result
        st.session_state.halaman = "Hasil"
        st.rerun()


# Render Halaman 2 untuk menampilkan hasil prediksi, grafik distribusi, dan detail proses
def halaman_hasil(model_bundle: dict) -> None:
    if "hasil" not in st.session_state:
        st.session_state.halaman = "Upload"
        st.rerun()

    hasil = st.session_state.hasil

    st.markdown("<h1 style='text-align: center;'>Hasil Klasifikasi</h1>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown(f"**Menganalisis berkas:** `{hasil['file_name']}`")
    st.audio(hasil["file_bytes"], format="audio/wav")

    # Kartu sorotan metrik prediksi dan skor keyakinan
    with st.container(border=True):
        col1, col2 = st.columns(2)
        col1.metric("Instrumen Prediksi", hasil["predicted_instrument"])
        col2.metric("Skor Keyakinan", format_percent(hasil["confidence_percent"]))

    st.markdown("### Distribusi Skor Instrumen")
    fig = create_score_chart(
        hasil["scores_by_instrument"],
        hasil["predicted_instrument"],
        model_bundle["instrument_labels"],
    )
    st.pyplot(fig)
    plt.close(fig)

    # Panel detail proses inferensi
    fitur_desc = "40 (MFCC 40)" if hasil["num_features"] == 40 else "42 (MFCC 40 + RMS 2)"
    total_dist = sum(hasil["scores_percent"])
    with st.expander("Detail proses", expanded=True):
        st.markdown(
            f"""
            - **Model:** Random Forest
            - **Jumlah fitur diekstraksi:** {fitur_desc}
            - **Waktu proses:** {format_seconds(hasil["elapsed_sec"])}
            - **Total distribusi skor:** {format_percent(total_dist)}
            """
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    if st.button("Klasifikasi Instrumen Baru"):
        st.session_state.pop("hasil", None)
        st.session_state.halaman = "Upload"
        st.session_state.uploader_key += 1
        st.rerun()


# Titik masuk utama aplikasi web Streamlit
def main() -> None:
    st.set_page_config(page_title="Klasifikasi Instrumen Musik", layout="centered")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    try:
        model_bundle = load_trained_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Model klasifikasi gagal dimuat dari model.json: {exc}")
        return

    # Inisialisasi state navigasi 2 halaman dan kunci reset uploader
    if "halaman" not in st.session_state:
        st.session_state.halaman = "Upload"
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    if st.session_state.halaman == "Upload":
        halaman_upload(model_bundle)
    else:
        halaman_hasil(model_bundle)


if __name__ == "__main__":
    main()
