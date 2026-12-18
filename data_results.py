import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, filtfilt
from math import radians, sin, cos, sqrt, atan2

# Datan lataus
url_acc = "https://raw.githubusercontent.com/vSipila/Fysiikan_teht-v-_vs/refs/heads/main/Linear%20Acceleration.csv"
url_loc = "https://raw.githubusercontent.com/vSipila/Fysiikan_teht-v-_vs/refs/heads/main/Location.csv"

df_acc = pd.read_csv(url_acc)
df_loc = pd.read_csv(url_loc)


alku = 298.2
loppu = 851.3
df_acc = df_acc[(df_acc['Time (s)'] > alku) & (df_acc['Time (s)'] < loppu)]
df_loc = df_loc[(df_loc['Time (s)'] > alku) & (df_loc['Time (s)'] < loppu)]
df_loc = df_loc.dropna(subset=['Latitude (°)', 'Longitude (°)'])

t = df_acc['Time (s)'].values
z = df_acc['Linear Acceleration z (m/s^2)'].values

# Näytteenottotaajuus
fs = len(t) / (t[-1] - t[0])


# suodatin
def butter_lowpass_filter(data, cutoff, fs, order):
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data)


z_suod = butter_lowpass_filter(z, 4, fs, 4)


nollat = 0
for i in range(len(z_suod) - 1):
    if z_suod[i] * z_suod[i + 1] < 0:
        nollat = nollat + 1
askeleet = nollat / 2

# Fourier-analyysi
N = len(z)
fourier = np.fft.fft(z, N)
psd = np.abs(fourier) ** 2 / N
freq = np.fft.fftfreq(N, 1 / fs)
L = N // 2


askeleet_fourier = 0
aika = t[0]
while aika < t[-1]:
    pala = z[(t >= aika) & (t < aika + 30)]
    f_pala = np.fft.rfftfreq(len(pala), 1 / fs)
    p_pala = np.abs(np.fft.rfft(pala)) ** 2
    valit = (f_pala > 0.5) & (f_pala < 4)
    f_max = f_pala[valit][np.argmax(p_pala[valit])]
    askeleet_fourier = askeleet_fourier + f_max * len(pala) / fs
    aika = aika + 30



def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


lat = df_loc['Latitude (°)'].values
lon = df_loc['Longitude (°)'].values

matka = 0
for i in range(len(lat) - 1):
    matka = matka + haversine(lat[i], lon[i], lat[i + 1], lon[i + 1])

aika_yht = df_loc['Time (s)'].values[-1] - df_loc['Time (s)'].values[0]
nopeus = matka / aika_yht
askelpituus = matka / askeleet

# Tulokset
st.title("Kävelyn ja juoksun analyysi")

st.write("Askelmäärä suodatetusta datasta:", round(askeleet))
st.write("Askelmäärä Fourier-analyysistä:", round(askeleet_fourier))
st.write("Keskinopeus:", round(nopeus, 2), "m/s (", round(nopeus * 3.6, 1), "km/h)")
st.write("Kokonaismatka:", round(matka / 1000, 2), "km")
st.write("Askelpituus:", round(askelpituus * 100), "cm")

# Tehospektri
st.subheader("Tehospektritiheys z-komponentti")
fig, ax = plt.subplots()
ax.plot(freq[:L], psd[:L])
ax.set_xlim(0, 6)
ax.set_xlabel("Taajuus (Hz)")
ax.set_ylabel("Teho")
st.pyplot(fig)

# Kartta
st.subheader("Reitti")
keski_lat = df_loc['Latitude (°)'].mean()
keski_lon = df_loc['Longitude (°)'].mean()
kartta = folium.Map(location=[keski_lat, keski_lon], zoom_start=15)
reitti = df_loc[['Latitude (°)', 'Longitude (°)']].values.tolist()
folium.PolyLine(reitti, color="red", weight=4).add_to(kartta)
st_folium(kartta, width=700, height=500)

# Kiihtyvyys
st.subheader("Kiihtyvyyden z-komponentti")
st.line_chart(df_acc, x='Time (s)', y='Linear Acceleration z (m/s^2)')
