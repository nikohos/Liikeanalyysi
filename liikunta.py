import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import radians, cos, sin, asin, sqrt
import folium
from streamlit_folium import st_folium

ACC_URL = "https://raw.githubusercontent.com/nikohos/Liikeanalyysi/main/Linear%20Acceleration.csv"
LOC_URL = "https://raw.githubusercontent.com/nikohos/Liikeanalyysi/main/Location.csv"

# --- FUNKTIOT ---

def haversine(lon1, lat1, lon2, lat2):
    """Laskee kahden pisteen välisen etäisyyden maapallolla metreinä"""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Maapallon säde kilometreissä
    return c * r * 1000 # Palautetaan metreinä

# --- KÄYTTÖLIITTYMÄ ---

st.set_page_config(page_title="Urheilusovellus - Liikeanalyysi", layout="wide")
st.title("Urheilusovellus - Liikeanalyysi")
st.markdown("""
Tämä sovellus analysoi kiihtyvyys- ja GPS-dataa. 
""")

# --- TIEDOSTOJEN LATAUS SIVUPALKKIIN ---

st.sidebar.header("Lataa mittausdata")
acc_file = st.sidebar.file_uploader("Valitse Linear Acceleration.csv", type="csv")
loc_file = st.sidebar.file_uploader("Valitse Location.csv", type="csv")

if acc_file is not None and loc_file is not None:
    # Luetaan data
    acc_df = pd.read_csv(acc_file)
    loc_df = pd.read_csv(loc_file)
    
    # --- GPS-ANALYYSI ---
    loc_df['dist'] = 0.0
    for i in range(len(loc_df)-1):
        loc_df.loc[i, 'dist'] = haversine(loc_df['Longitude (°)'][i], loc_df['Latitude (°)'][i], 
                                          loc_df['Longitude (°)'][i+1], loc_df['Latitude (°)'][i+1])

    total_distance = loc_df['dist'].sum()
    total_time = loc_df['Time (s)'].iloc[-1] - loc_df['Time (s)'].iloc[0]
    avg_velocity = total_distance / total_time if total_time > 0 else 0

    # --- KIIHTYVYYSANALYYSI ---
    
    # Valitse komponentti
    acc_col = 'Linear Acceleration y (m/s^2)'
    f_raw = acc_df[acc_col].values
    t = acc_df['Time (s)'].values
    N = len(f_raw)
    dt = t[1] - t[0]

    # 1. Poistetaan keskiarvo (DC-offset), jotta nollataajuus ei dominoi PSD-kuvaajaa
    f = f_raw - np.mean(f_raw)

    # Fourier-analyysi
    fourier = np.fft.fft(f, N)
    psd = (fourier * np.conj(fourier) / N).real
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, np.floor(N/2), dtype='int')

    # 2. Etsitään askeleet loogiselta taajuusväliltä
    relevant_indices = np.where((freq > 0.5) & (freq < 4.0))[0]
    
    if len(relevant_indices) > 0:
        max_psd_idx = relevant_indices[np.argmax(psd[relevant_indices])]
        step_freq = freq[max_psd_idx]
        steps_fourier = step_freq * (t[-1] - t[0])
    else:
        step_freq = 0
        steps_fourier = 0

    # 3. Suodatus taajuustasossa (Kaistanpäästö 0.5 - 3.5 Hz)
    fourier_filt = fourier.copy()
    fourier_filt[np.abs(freq) > 3.5] = 0  # Poistaa tärinän
    fourier_filt[np.abs(freq) < 0.5] = 0  # Poistaa hitaan huojunnan
    
    signal_filt = np.fft.ifft(fourier_filt).real
    # Varmistetaan nollan ympärillä heiluminen askellaskentaa varten
    signal_filt = signal_filt - np.mean(signal_filt)

    # Askelmäärä suodatetusta datasta (nollanylitykset)
    steps_filtered = 0
    for i in range(len(signal_filt)-1):
        if signal_filt[i] < 0 and signal_filt[i+1] > 0:
            steps_filtered += 1
    
    # KORJAUS: nollanylitykset = vain toisen jalan askeleet → kerrotaan kahdella
    steps_filtered_corrected = steps_filtered * 2

    # Askelpituus
    step_length = total_distance / steps_filtered_corrected if steps_filtered_corrected > 10 else 0

    # --- LUKUARVOJEN ESITYS ---
    
    st.header("Analyysin tulokset")
    m1, m2, m3 = st.columns(3)
    m1.metric("Kuljettu matka", f"{total_distance:.1f} m")
    m2.metric("Keskinopeus", f"{avg_velocity:.2f} m/s")
    m3.metric("Askelpituus", f"{step_length:.2f} m")

    m4, m5 = st.columns(2)
    m4.metric("Askelmäärä (Suodatus)", int(steps_filtered_corrected))
    m4.caption("Laskettu nollanylityksistä")
    m5.metric("Askelmäärä (Fourier)", int(steps_fourier))
    m5.caption(f"Päätaajuus: {step_freq:.2f} Hz")

    # --- VISUALISOINNIT ---
    
    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Suodatettu kiihtyvyysdata")
        fig1, ax1 = plt.subplots()
        ax1.plot(t, signal_filt, color='blue', lw=0.7)
        ax1.set_xlabel("Aika (s)")
        ax1.set_ylabel("Kiihtyvyys (m/s²)")
        st.pyplot(fig1)

    with col_right:
        st.subheader("Tehospektritiheys (PSD)")
        fig2, ax2 = plt.subplots()
        ax2.plot(freq[L], psd[L], color='red')
        ax2.set_xlim(0, 5) 
        ax2.set_xlabel("Taajuus (Hz)")
        ax2.set_ylabel("Teho")
        st.pyplot(fig2)

    st.subheader("Reitti kartalla")
    start_lat = loc_df['Latitude (°)'].mean()
    start_long = loc_df['Longitude (°)'].mean()
    m = folium.Map(location=[start_lat, start_long], zoom_start=16)
    points = loc_df[['Latitude (°)', 'Longitude (°)']].values.tolist()
    folium.PolyLine(points, color="blue", weight=5).add_to(m)
    st_folium(m, width=1000, height=500)

else:
    st.info("Lataa CSV-tiedostot sivupalkista.")