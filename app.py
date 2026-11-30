import json
from pathlib import Path
import time
import altair as alt
import pandas as pd
import streamlit as st
from src.features import extract_features, validate_audio
from src.model_rf import RandomForest

# Konfigurasi halaman utama aplikasi Streamlit
st.set_page_config(page_title="Klasifikasi Instrumen Musik", layout="centered")

# Sembunyikan menu, header, dan footer bawaan Streamlit
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# Muat model Random Forest dari model.json sekali dan simpan pada cache resource
@st.cache_resource
def load_rf_model(model_path: str = "model.json") -> tuple[RandomForest, int, list[str]]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {model_path}")
    model_dict = json.loads(path.read_text(encoding="utf-8"))
    return RandomForest.from_model_dict(model_dict)


# Format ukuran berkas dalam KB dengan pemisah ribuan titik dan koma desimal
def format_size_kb(size_bytes: int) -> str:
    size_kb = size_bytes / 1024.0
    formatted = f"{size_kb:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{formatted} KB"


# Format skor persentase dengan koma desimal 2 angka di belakang koma
def format_percent(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + "%"


# Format durasi waktu proses dengan koma desimal 2 angka di belakang koma
def format_seconds(seconds: float) -> str:
    return f"{seconds:.2f}".replace(".", ",") + " detik"


# Inisialisasi session state untuk alur navigasi 2 halaman dan reset uploader
if "page" not in st.session_state:
    st.session_state.page = 1
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "result" not in st.session_state:
    st.session_state.result = None
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "filename" not in st.session_state:
    st.session_state.filename = None

# Muat model operasional secara aman sebelum memproses unggahan pengguna (KN-03)
try:
    rf_model, model_num_features, instrument_labels = load_rf_model("model.json")
except Exception as exc:
    st.error(f"Model klasifikasi gagal dimuat dari model.json: {exc}")
    st.stop()

# Halaman 1: Pengunggahan Audio dan Validasi 4 Tahap
if st.session_state.page == 1:
    st.markdown(
        "<h1 style='text-align: center; font-size: 32px; white-space: nowrap;'>Klasifikasi Instrumen Musik</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center;'>Unggah klip audio berformat WAV untuk memprediksi instrumen musiknya secara otomatis<br>menggunakan Machine Learning.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Terima semua ekstensi agar berkas non-WAV tetap ditangani validasi spesifik
    uploaded_file = st.file_uploader(
        "Pilih Berkas Audio",
        type=None,
        key=f"audio_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )

    st.caption(
        "Info: Format WAV | Durasi klip 1 sampai 130 detik | 4 Instrumen yang dikenali: Guitar, Drum, Violin, Piano"
    )

    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
        st.write(f"**Nama berkas:** `{filename}` ({format_size_kb(len(audio_bytes))})")

        is_valid, message = validate_audio(audio_bytes, filename)
        if not is_valid:
            st.error(message)
        else:
            st.audio(audio_bytes, format="audio/wav")
            st.success(message)

            if st.button("Klasifikasi", type="primary"):
                with st.spinner("Memproses klasifikasi..."):
                    try:
                        # Ukur total waktu validasi ulang, ekstraksi fitur, dan inferensi (KN-01)
                        t0 = time.perf_counter()
                        recheck_valid, recheck_msg = validate_audio(audio_bytes, filename)
                        if not recheck_valid:
                            st.error(recheck_msg)
                        else:
                            feat_vec = extract_features(
                                audio_bytes, num_features=model_num_features
                            )
                            pred = rf_model.predict_with_confidence(
                                feat_vec, labels=instrument_labels
                            )
                            elapsed_sec = time.perf_counter() - t0

                            st.session_state.audio_bytes = audio_bytes
                            st.session_state.filename = filename
                            st.session_state.result = {
                                "pred": pred,
                                "elapsed_sec": elapsed_sec,
                                "num_features": model_num_features,
                                "filename": filename,
                                "audio_bytes": audio_bytes,
                            }
                            st.session_state.page = 2
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat memproses audio: {exc}")

# Halaman 2: Hasil Klasifikasi dan Distribusi Skor Instrumen
elif st.session_state.page == 2:
    if st.session_state.result is None:
        st.session_state.page = 1
        st.rerun()

    res = st.session_state.result
    pred = res["pred"]
    elapsed_sec = res["elapsed_sec"]
    used_features = res["num_features"]
    filename = res["filename"]
    audio_bytes = res["audio_bytes"]

    st.markdown("<h1 style='text-align: center;'>Hasil Klasifikasi</h1>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown(f"**Menganalisis berkas:** `{filename}`")
    st.audio(audio_bytes, format="audio/wav")

    # Panel sorotan Instrumen Prediksi dan Skor Keyakinan
    pred_label = pred["pred_label"]
    conf_text = format_percent(pred["confidence_percent"])
    st.markdown(
        f"""
        <div style="border: 1px solid #2d3748; border-radius: 8px; padding: 10px; display: flex; gap: 10px; margin-bottom: 1rem;">
            <div style="flex: 1; background-color: #121826; border: 1px solid #2d3748; border-radius: 6px; padding: 15px;">
                <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 10px;">Instrumen Prediksi</div>
                <div style="color: #3b82f6; font-size: 2.5rem; font-weight: bold; text-align: center;">{pred_label}</div>
            </div>
            <div style="flex: 1; background-color: #121826; border: 1px solid #2d3748; border-radius: 6px; padding: 15px;">
                <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 10px;">Skor Keyakinan</div>
                <div style="color: #3b82f6; font-size: 2.5rem; font-weight: bold; text-align: center;">{conf_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Distribusi Skor Instrumen")

    # Susun DataFrame distribusi skor terurut dari tertinggi ke terendah
    df_scores = pd.DataFrame(
        {
            "Instrumen": instrument_labels,
            "Skor (%)": pred["scores_percent"],
        }
    ).sort_values(by="Skor (%)", ascending=False, kind="mergesort")
    df_scores["Label"] = [format_percent(v) for v in df_scores["Skor (%)"]]
    sorted_order = df_scores["Instrumen"].tolist()

    # Grafik batang horizontal Altair bertema gelap tanpa legenda berlebihan
    bars = (
        alt.Chart(df_scores)
        .mark_bar(color="#3b82f6")
        .encode(
            y=alt.Y(
                "Instrumen:N",
                sort=sorted_order,
                title=None,
                axis=alt.Axis(labelColor="#E2E8F0", tickColor="#2D3748", domainColor="#2D3748"),
            ),
            x=alt.X(
                "Skor (%):Q",
                title=None,
                scale=alt.Scale(domain=[0, 114]),
                axis=alt.Axis(
                    values=list(range(0, 101, 10)),
                    labelColor="#E2E8F0",
                    gridColor="#2D3748",
                    tickColor="#2D3748",
                    domainColor="#2D3748",
                ),
            ),
            tooltip=["Instrumen", alt.Tooltip("Label:N", title="Skor")],
        )
    )

    # Label persentase putih terang di ujung kanan batang
    text = bars.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        color="#FFFFFF",
        fontSize=12,
    ).encode(text="Label:N")

    chart = (
        (bars + text)
        .properties(background="transparent")
        .configure_view(stroke=None, fill="transparent")
        .configure_axis(labelColor="#E2E8F0", gridColor="#2D3748")
    )

    st.altair_chart(chart, width="stretch", theme=None)

    # Panel detail proses inferensi
    fitur_desc = "40 (MFCC 40)" if used_features == 40 else "42 (MFCC 40 + RMS 2)"
    with st.expander("Detail proses", expanded=True):
        st.markdown(
            f"""
            - **Model:** Random Forest
            - **Jumlah fitur diekstraksi:** {fitur_desc}
            - **Waktu proses:** {format_seconds(elapsed_sec)}
            """
        )

    st.markdown("---")

    # Tombol kembali ke Halaman 1 dengan mereset state dan kunci uploader
    if st.button("Klasifikasi Instrumen Baru", type="primary"):
        st.session_state.page = 1
        st.session_state.result = None
        st.session_state.audio_bytes = None
        st.session_state.filename = None
        st.session_state.uploader_key += 1
        st.rerun()
