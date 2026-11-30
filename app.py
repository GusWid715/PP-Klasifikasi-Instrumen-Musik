import io
import time
import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

# Konfigurasi halaman utama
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

# Inisialisasi session state untuk navigasi 2 halaman
if "page" not in st.session_state:
    st.session_state.page = 1
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None
if "file_name" not in st.session_state:
    st.session_state.file_name = None


# Format ukuran berkas dalam KB dengan pemisah ribuan titik dan koma desimal
def format_size_kb(size_bytes):
    size_kb = size_bytes / 1024
    return f"{size_kb:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


# Jalankan 4 pemeriksaan validasi audio secara berurutan
def validate_audio(file_name, audio_bytes):
    # Cek 1: Ekstensi .wav, header terbaca, dan sampling_rate > 0
    if not file_name.lower().endswith(".wav") or not audio_bytes:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    try:
        with sf.SoundFile(io.BytesIO(audio_bytes)) as audio:
            if audio.format not in ("WAV", "WAVEX") or audio.samplerate <= 0:
                return False, "Format berkas tidak valid atau tidak dapat dibaca"

            # Cek 2: Jumlah sampel pada header > 0
            if audio.frames <= 0:
                return False, "Berkas audio tidak memiliki data sampel"

            # Cek 3: Durasi dari header berada pada rentang 1 sampai 130 detik
            duration = audio.frames / audio.samplerate
            if not (1 <= duration <= 130):
                return False, "Durasi audio di luar rentang 1 sampai 130 detik"

            # Cek 4: Muat sinyal asli [-1, 1] dan pastikan tidak senyap
            signal = audio.read(dtype="float32")
            if signal.size == 0:
                return False, "Berkas audio tidak memiliki data sampel"
            if not np.isfinite(signal).all():
                return False, "Format berkas tidak valid atau tidak dapat dibaca"
            if float(np.max(np.abs(signal))) < 0.001:
                return False, "Audio terdeteksi senyap"
    except Exception:
        return False, "Format berkas tidak valid atau tidak dapat dibaca"

    return True, None


# Halaman 1: Unggah Audio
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

    # Terima beberapa ekstensi agar validasi berkas non-WAV tetap dapat diuji
    uploaded_file = st.file_uploader(
        "Pilih Berkas Audio",
        type=["wav", "mp3", "ogg", "flac", "m4a"],
        label_visibility="collapsed",
    )

    st.caption(
        "Info: Format WAV | Durasi klip 1 sampai 130 detik | 4 Instrumen yang dikenali: Guitar, Drum, Violin, Piano"
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name
        audio_bytes = uploaded_file.getvalue()
        is_valid, error_message = validate_audio(file_name, audio_bytes)

        if not is_valid:
            st.error(error_message)
        else:
            st.write(f"**Nama berkas:** {file_name} ({format_size_kb(len(audio_bytes))} KB)")
            st.audio(audio_bytes, format="audio/wav")
            st.success("Berkas valid dan siap diklasifikasi.")

            if st.button("Klasifikasi", type="primary"):
                st.session_state.uploaded_file = audio_bytes
                st.session_state.file_name = file_name
                with st.spinner("Memproses klasifikasi..."):
                    time.sleep(1)
                st.session_state.page = 2
                st.rerun()

# Halaman 2: Hasil Klasifikasi
elif st.session_state.page == 2:
    st.markdown("<h1 style='text-align: center;'>Hasil Klasifikasi</h1>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown(f"**Menganalisis berkas:** `{st.session_state.file_name}`")
    st.audio(st.session_state.uploaded_file, format="audio/wav")

    # Sorotan metrik ilustrasi (mockup)
    st.markdown(
        """
        <div style="border: 1px solid #2d3748; border-radius: 8px; padding: 10px; display: flex; gap: 10px; margin-bottom: 1rem;">
            <div style="flex: 1; background-color: #121826; border: 1px solid #2d3748; border-radius: 6px; padding: 15px;">
                <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 10px;">Instrumen Prediksi</div>
                <div style="color: #3b82f6; font-size: 2.5rem; font-weight: bold; text-align: center;">Guitar</div>
            </div>
            <div style="flex: 1; background-color: #121826; border: 1px solid #2d3748; border-radius: 6px; padding: 15px;">
                <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 10px;">Skor Keyakinan</div>
                <div style="color: #3b82f6; font-size: 2.5rem; font-weight: bold; text-align: center;">70%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Distribusi Skor Instrumen")

    # Data ilustrasi tetap (mockup)
    df_scores = pd.DataFrame(
        {
            "Instrumen": ["Guitar", "Piano", "Violin", "Drum"],
            "Skor (%)": [70, 20, 10, 0],
        }
    )
    df_scores["Label"] = df_scores["Skor (%)"].astype(str) + "%"

    # Grafik batang horizontal Altair
    bars = (
        alt.Chart(df_scores)
        .mark_bar(color="#3b82f6")
        .encode(
            y=alt.Y(
                "Instrumen:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelColor="#E2E8F0", tickColor="#2D3748", domainColor="#2D3748"),
            ),
            x=alt.X(
                "Skor (%):Q",
                title=None,
                scale=alt.Scale(domain=[0, 110]),
                axis=alt.Axis(
                    values=list(range(0, 101, 10)),
                    labelColor="#E2E8F0",
                    gridColor="#2D3748",
                    tickColor="#2D3748",
                    domainColor="#2D3748",
                ),
            ),
            tooltip=["Instrumen", "Skor (%)"],
        )
    )

    # Label persentase di ujung batang agar jelas di tema gelap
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

    # Panel detail proses
    with st.expander("Detail proses", expanded=True):
        st.markdown(
            """
            - **Model:** Random Forest
            - **Jumlah fitur diekstraksi:** 42 (MFCC 40 + RMS 2)
            - **Waktu proses:** 1,20 detik
            """
        )

    st.markdown("---")

    # Tombol kembali ke halaman unggah audio
    if st.button("Klasifikasi Instrumen Baru", type="primary"):
        st.session_state.page = 1
        st.session_state.uploaded_file = None
        st.session_state.file_name = None
        st.rerun()
