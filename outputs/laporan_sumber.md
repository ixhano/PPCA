**Identifikasi Pola Dinamika Upwelling dengan PCA dan PPCA**

**Laporan Analisis Data Harian Perairan Selatan Jawa 2024–2025**

| | |
|:---|:---|
| Nama | Ihsan Muhammad Akbar |
| NIM | M0503261058 |
| Program Studi | Magister Ilmu Komputer, IPB University |
| Mata Kuliah | Pengenalan Pola |
| Dataset | `upwelling_daily.csv` (731 observasi harian, 1 Januari 2024 – 31 Desember 2025) |
| Berkas pendukung | `notebook.ipynb`, `outputs/figures/` (12 gambar, 300 DPI) |

**Ringkasan**

Laporan ini menyajikan peringkasan 12 variabel fisik, kimia, dan biologi perairan selatan Jawa menjadi beberapa komponen laten melalui Analisis Komponen Utama (PCA) dan Probabilistic Principal Component Analysis (PPCA). Data dibagi secara temporal menjadi 366 hari latih (2024) dan 365 hari uji (2025). Kovarians dihitung dengan pembagi $N$, standardisasi memakai parameter data latih, dan seluruh model dilatih hanya pada data 2024. Hasil menunjukkan bahwa tiga komponen menjelaskan 86,796% variansi latih, sedangkan satu komponen menjelaskan 73,903%. Solusi maximum likelihood PPCA menghasilkan $\sigma^{2}=0{,}176050$ untuk $k=3$ dan $\sigma^{2}=0{,}284699$ untuk $k=1$, dengan seluruh eigenvalue yang dipertahankan bernilai lebih besar daripada $\sigma^{2}$. Korelasi antara skor PC1 dan mean posterior laten pertama pada data uji bernilai 1,000000, sedangkan RMSE rekonstruksi skala baku PCA sebesar 0,355207 dan PPCA sebesar 0,366506 pada $k=3$. Pola yang konsisten dengan upwelling teridentifikasi pada Juli 2024 serta Agustus–September 2025, dengan jeda respons klorofil-a sekitar lima hari.

**1. Pendahuluan**

**1.1 Skenario Permasalahan**

Pemantauan harian perairan selatan Jawa menghasilkan 12 variabel yang berbeda satuan, saling berkorelasi, mengandung derau, dan berubah menurut musim. Upwelling pesisir terjadi ketika transport Ekman membawa air permukaan menjauhi pantai sehingga air lapisan bawah yang relatif dingin dan kaya nutrien naik ke permukaan. Respons biologis berupa peningkatan klorofil-a muncul setelah jeda waktu. Intensitas upwelling tidak diukur secara langsung, sehingga pola dominan diturunkan dari struktur multivariat data.

Permasalahan utama yang diselesaikan adalah sejauh mana 12 dimensi data dapat diringkas menjadi sedikit komponen tanpa kehilangan variansi secara berlebihan, serta informasi tambahan apa yang diberikan PPCA dibandingkan PCA dalam memahami ketidakpastian representasi laten.

**1.2 Tujuan**

Tujuan analisis meliputi penjelasan hubungan antarvariabel dan pola temporal melalui eksplorasi data, implementasi PCA beserta pemilihan jumlah komponen dan interpretasi loading, skor, serta galat rekonstruksi, implementasi PPCA melalui solusi maximum likelihood analitis dan perhitungan posterior laten, serta perbandingan kedua metode pada data uji yang sama dalam konteks oseanografi.

**2. Data dan Metode**

**2.1 Dataset**

Dataset terdiri atas 731 observasi harian dan 13 kolom, yaitu satu kolom tanggal dan 12 fitur numerik. Kolom `date` hanya digunakan untuk pengurutan, pembagian data, analisis lag, dan visualisasi. Kolom tersebut tidak pernah menjadi masukan model. Seluruh data merupakan hasil simulasi, bukan observasi satelit atau sensor nyata, dan tidak tersedia label kelas upwelling.

| Kolom | Satuan | Kecenderungan simulasi |
|:---|:---|:---|
| `sst_c` | °C | Menurun saat upwelling |
| `chlorophyll_mg_m3` | mg/m³ | Meningkat dengan jeda |
| `wind_alongshore_m_s` | m/s | Menguat, mendukung upwelling |
| `current_offshore_m_s` | m/s | Positif menuju lepas pantai |
| `salinity_psu` | PSU | Cenderung meningkat |
| `sea_level_anomaly_m` | m | Menurun |
| `nitrate_umol_l` | µmol/L | Meningkat |
| `phosphate_umol_l` | µmol/L | Meningkat |
| `dissolved_oxygen_mg_l` | mg/L | Respons kompleks |
| `mixed_layer_depth_m` | m | Cenderung berkurang |
| `thermocline_depth_m` | m | Semakin dangkal |
| `solar_radiation_w_m2` | W/m² | Dipengaruhi musim dan faktor lain |

**2.2 Pembagian Data dan Standardisasi**

Data latih mencakup tahun 2024 sebanyak 366 hari dan data uji mencakup tahun 2025 sebanyak 365 hari. Pembagian dilakukan berdasarkan tahun, tanpa pengacakan, karena observasi berkorelasi secara temporal. Mean dan simpangan baku dihitung hanya dari data latih dengan pembagi $N$ agar konsisten dengan solusi maximum likelihood PPCA, kemudian parameter tersebut diterapkan pada data uji. Data baku untuk observasi ke-$n$ dan fitur ke-$j$ dinyatakan sebagai

$$y_{nj}=\frac{x_{nj}-\mu_{j}}{\sigma_{j}},\qquad \mu_{j}=\frac{1}{N}\sum_{n=1}^{N}x_{nj},\qquad \sigma_{j}=\sqrt{\frac{1}{N}\sum_{n=1}^{N}\left(x_{nj}-\mu_{j}\right)^{2}}$$

dengan $N=366$. Matriks data baku dinotasikan $Y\in\mathbb{R}^{N\times d}$ dan $d=12$.

**2.3 Analisis Komponen Utama**

Matriks kovarians sampel dihitung dengan pembagi $N$, kemudian didekomposisi secara eigen menggunakan NumPy.

$$S=\frac{1}{N}Y^{\top}Y,\qquad Sv_{i}=\lambda_{i}v_{i}$$

Eigenvalue diurutkan menurun sehingga $\lambda_{1}\ge\lambda_{2}\ge\cdots\ge\lambda_{d}$. Matriks loading untuk $k$ komponen dibentuk sebagai $V_{k}=\left[v_{1},\dots,v_{k}\right]$, sedangkan skor dan rekonstruksi dinyatakan sebagai

$$T=YV_{k},\qquad \hat{Y}=TV_{k}^{\top}$$

Jumlah komponen optimum $k_{\mathrm{opt}}$ dipilih sebagai nilai terkecil yang memenuhi variansi kumulatif minimal 85%, dan satu nilai alternatif $k_{\mathrm{alt}}$ ditetapkan sebesar 1 karena $k_{\mathrm{opt}}>1$. Pasangan nilai $k$ yang sama digunakan pada PCA dan PPCA.

**2.4 Probabilistic Principal Component Analysis**

Model generatif PPCA untuk data baku dinyatakan sebagai

$$y=Wz+\mu+\epsilon,\qquad z\sim\mathcal{N}\left(0,I_{k}\right),\qquad \epsilon\sim\mathcal{N}\left(0,\sigma^{2}I_{d}\right)$$

dengan $z$ dan $\epsilon$ saling independen. Distribusi marginalnya adalah $p\left(y\right)=\mathcal{N}\left(\mu,C\right)$ dengan $C=WW^{\top}+\sigma^{2}I_{d}$. Solusi maximum likelihood analitis dengan rotasi identitas $R=I_{k}$ diberikan oleh

$$\sigma^{2}=\frac{1}{d-k}\sum_{j=k+1}^{d}\lambda_{j},\qquad W=V_{k}\left(\Lambda_{k}-\sigma^{2}I_{k}\right)^{1/2}$$

$$\sigma^{2}>0,\qquad \lambda_{j}>\sigma^{2}\quad \text{untuk } j=1,\dots,k$$

Matriks posterior dan mean posterior dihitung melalui penyelesaian sistem linear, bukan melalui invers eksplisit.

$$M=W^{\top}W+\sigma^{2}I_{k},\qquad m\left(y\right)=M^{-1}W^{\top}\left(y-\mu\right),\qquad P=\sigma^{2}M^{-1}$$

Rekonstruksi mean sinyal untuk PPCA adalah

$$\hat{y}=\mu+W\,m\left(y\right)$$

dengan $p\left(z\mid y\right)=\mathcal{N}\left(m\left(y\right),P\right)$. Seluruh operasi $M^{-1}$ diimplementasikan menggunakan fungsi `np.linalg.solve`.

**2.5 Metrik Evaluasi**

Galat rekonstruksi pada data uji diukur dengan akar rata-rata kuadrat galat pada skala baku,

$$\mathrm{RMSE}=\sqrt{\frac{1}{N_{\mathrm{uji}}d}\sum_{n=1}^{N_{\mathrm{uji}}}\sum_{j=1}^{d}\left(y_{nj}-\hat{y}_{nj}\right)^{2}}$$

dengan $N_{\mathrm{uji}}=365$ dan $d=12$. Nilai rekonstruksi `sst_c` dan `chlorophyll_mg_m3` dikembalikan ke satuan asli menggunakan $\mu_{j}$ dan $\sigma_{j}$ data latih sebelum RMSE masing-masing fitur dihitung.

**3. Hasil dan Pembahasan**

**3.1 Eksplorasi dan Praproses Data**

**3.1.1 Kualitas Data dan Statistik Deskriptif**

Pemeriksaan menunjukkan bahwa tanggal bersifat monoton naik dengan selisih tepat satu hari, tidak terdapat duplikasi baris maupun duplikasi tanggal, dan tidak terdapat nilai hilang. Jumlah baris tahun 2024 adalah 366 dan tahun 2025 adalah 365. Rentang satuan antarf tur sangat lebar, yaitu radiasi matahari 120,9828–268,9581 W/m² dibandingkan arus lepas pantai −0,0427–0,3999 m/s, sehingga kovarians data mentah berpotensi didominasi fitur bersatuan besar.

| Fitur | Mean | Std | Min | Maks |
|:---|---:|---:|---:|---:|
| `sst_c` | 27,7412 | 1,0227 | 25,3172 | 29,9737 |
| `chlorophyll_mg_m3` | 0,7917 | 0,3491 | 0,0721 | 1,5940 |
| `wind_alongshore_m_s` | 5,2638 | 2,0903 | 0,4235 | 10,4451 |
| `current_offshore_m_s` | 0,1637 | 0,0916 | −0,0427 | 0,3999 |
| `salinity_psu` | 33,8314 | 0,3271 | 33,0644 | 34,6628 |
| `sea_level_anomaly_m` | −0,0239 | 0,0800 | −0,2262 | 0,1465 |
| `nitrate_umol_l` | 3,6135 | 1,8511 | 0,0100 | 7,8186 |
| `phosphate_umol_l` | 0,4251 | 0,1890 | 0,0100 | 0,8720 |
| `dissolved_oxygen_mg_l` | 6,2284 | 0,2319 | 5,5884 | 6,9873 |
| `mixed_layer_depth_m` | 18,4895 | 3,1488 | 10,6194 | 28,4054 |
| `thermocline_depth_m` | 63,1148 | 13,8951 | 31,0848 | 98,6570 |
| `solar_radiation_w_m2` | 202,1738 | 21,2832 | 120,9828 | 268,9581 |

Setelah standardisasi menggunakan parameter data latih, mean data baku bernilai $2{,}11\times10^{-14}$ dan simpangan bakunya menyimpang dari satu sebesar $1{,}11\times10^{-16}$, sehingga proses standardisasi terverifikasi secara numerik. Data uji 2025 memiliki mean bergeser antara −0,2148 dan +0,2766 serta simpangan baku antara 0,9394 dan 1,0777. Pergeseran tersebut tidak dikoreksi karena parameter latih diterapkan apa adanya, sehingga tidak terjadi kebocoran informasi dari data uji.

**3.1.2 Pola Temporal Variabel Kunci**

![Deret waktu harian SST, klorofil-a, angin sepanjang pantai, dan nitrat pada 2024–2025. Area jingga menandai Juli–September dan garis putus-putus menandai batas tahun.](figures/fig_A1_timeseries.png){width=15.5cm}

Keempat panel bergerak sinkron secara musiman. SST menurun dari sekitar 29 °C pada awal tahun menuju 26,5 °C pada pertengahan tahun, angin sepanjang pantai menguat dari sekitar 2,5 m/s menjadi 7,7–8,1 m/s, nitrat meningkat dari sekitar 1,2 µmol/L menjadi 5,7–6,1 µmol/L, dan klorofil-a naik dari sekitar 0,3 mg/m³ menuju 1,2–1,4 mg/m³. Puncak klorofil-a muncul setelah puncak fisik, sedangkan suhu minimum bertepatan dengan angin maksimum dan nitrat maksimum.

**3.1.3 Struktur Korelasi Antarvariabel**

![Matriks korelasi Pearson 12 fitur pada data latih 2024 dengan anotasi koefisien.](figures/fig_A2_corr_heatmap.png){width=14.5cm}

Lima pasangan dengan korelasi negatif terkuat adalah `sst_c`–`nitrate_umol_l` ($r=-0{,}9325$), `sst_c`–`wind_alongshore_m_s` ($r=-0{,}9279$), `wind_alongshore_m_s`–`thermocline_depth_m` ($r=-0{,}9228$), `nitrate_umol_l`–`thermocline_depth_m` ($r=-0{,}9186$), dan `sst_c`–`phosphate_umol_l` ($r=-0{,}9109$). Lima pasangan dengan korelasi positif terkuat adalah `sst_c`–`thermocline_depth_m` ($r=+0{,}9330$), `wind_alongshore_m_s`–`nitrate_umol_l` ($r=+0{,}9256$), `nitrate_umol_l`–`phosphate_umol_l` ($r=+0{,}9089$), `sea_level_anomaly_m`–`thermocline_depth_m` ($r=+0{,}9047$), dan `wind_alongshore_m_s`–`phosphate_umol_l` ($r=+0{,}9016$). Tingginya korelasi pada banyak pasangan menunjukkan redundansi kuat, sehingga sebagian besar variabel merangkum satu siklus musiman yang sama.

**3.1.4 Hubungan SST dan Klorofil-a**

![Sebaran SST terhadap klorofil-a yang diwarnai berdasarkan bulan untuk data latih 2024 dan data uji 2025.](figures/fig_A3_sst_chl_scatter.png){width=13.5cm}

Korelasi antara SST dan klorofil-a bernilai $-0{,}8538$ pada 2024 dan $-0{,}8303$ pada 2025. Sebaran membentuk lintasan musiman dengan bulan pertengahan tahun berada pada kuadran SST rendah dan klorofil tinggi, sedangkan awal serta akhir tahun berada pada SST tinggi dan klorofil rendah. Selisih nilai absolut korelasi antartahun hanya 0,0235, sehingga hubungan negatif tersebut stabil.

**3.1.5 Korelasi Lag Angin terhadap Klorofil-a**

![Korelasi antara angin hari t dan klorofil-a hari t+ℓ untuk ℓ = 0 sampai 14 pada data latih 2024.](figures/fig_A4_lag_correlation.png){width=13.5cm}

Korelasi meningkat dari 0,8305 pada lag 0 menuju puncak 0,9127 pada lag 5, kemudian menurun menjadi 0,8943 pada lag 6, 0,8834 pada lag 7, dan 0,7739 pada lag 14. Jumlah pasangan tanggal yang valid menurun dari 366 pada lag 0 menjadi 352 pada lag 14. Kenaikan sebesar 0,0822 dari lag 0 ke lag 5 menunjukkan adanya jeda respons, bukan sekadar kesamaan pola musiman.

**3.1.6 Jawaban Pertanyaan Analisis Bagian A**

**A.1 Bulan puncak upwelling dan keberulangannya pada 2025.** Indikasi upwelling paling kuat terjadi pada Juli–Agustus, dengan puncak fisik pada Juli 2024 dan Agustus 2025. SST mencapai minimum tahunan pada Juli 2024 sebesar 26,549 °C dan pada Agustus 2025 sebesar 26,454 °C. Angin sepanjang pantai mencapai maksimum pada Juli 2024 sebesar 7,663 m/s dan pada Agustus 2025 sebesar 8,143 m/s. Nitrat mencapai maksimum pada Juli 2024 sebesar 5,701 µmol/L dan pada September 2025 sebesar 6,055 µmol/L. Klorofil-a memuncak pada September 2024 sebesar 1,177 mg/m³ dan pada September 2025 sebesar 1,249 mg/m³, yaitu setelah puncak fisik. Pola tersebut berulang pada 2025 dengan pergeseran waktu kecil, karena puncak angin, SST dingin, dan nitrat bergeser dari Juli ke Agustus, sedangkan puncak klorofil tetap pada September. Korelasi profil rata-rata bulanan PC1 antara 2024 dan 2025 sebesar 0,9662 menegaskan konsistensi musiman antartahun.

**A.2 Pasangan korelasi terkuat, makna oseanografis, dan redundansi.** Pasangan negatif terkuat adalah `sst_c`–`nitrate_umol_l` dengan $r=-0{,}9325$. Ketika air permukaan mendingin, nitrat meningkat, sehingga pola tersebut konsisten dengan naiknya massa air bawah yang dingin dan kaya nutrien. Pasangan positif terkuat adalah `sst_c`–`thermocline_depth_m` dengan $r=+0{,}9330$. Ketika termoklin dalam, kolom air bagian atas lebih hangat, dan ketika termoklin dangkal, air dingin lebih mudah mencapai permukaan. Redundansi bersifat tinggi karena banyak pasangan memiliki $\left|r\right|>0{,}9$ akibat pengaruh satu siklus musiman yang sama. Konsekuensinya, informasi 12 fitur tidak benar-benar menempati 12 dimensi bebas, sehingga satu komponen dominan wajar ditemukan oleh PCA maupun PPCA.

**A.3 Urgensi standardisasi dan risiko perbandingan skala mentah.** Standardisasi dibutuhkan karena fitur memiliki satuan dan orde berbeda, yaitu radiasi matahari sekitar 200 W/m², SST sekitar 27 °C, arus lepas pantai sekitar 0,16 m/s, dan fosfat sekitar 0,43 µmol/L. Pada kovarians mentah, radiasi matahari mendominasi variansi semata-mata karena skalanya besar, bukan karena perannya paling penting secara oseanografis, sedangkan arus lepas pantai yang bervariansi kecil berpotensi tampak tidak penting meskipun merupakan proses kunci. Tanpa standardisasi, komponen utama menjadi indeks satuan terbesar, loading tidak dapat dibandingkan, dan klaim mengenai proses fisik menjadi bias.

**A.4 Analisis lag dan batas interpretasi kausal.** Puncak korelasi pada lag 5 hari sebesar 0,9127 menunjukkan jeda respons biologi yang konsisten dengan mekanisme angin yang mendorong upwelling, nutrien yang naik, dan fitoplankton yang merespons beberapa hari kemudian. Korelasi tersebut tidak membuktikan kausalitas karena kedua variabel dipengaruhi siklus musiman bersama sebagai variabel pengganggu, autokorelasi kuat menurunkan jumlah sampel efektif di bawah 366, lag 5 berpotensi merupakan gabungan respons biologis dan memori sistem, dan tidak tersedia intervensi acak. Korelasi pada lag yang lebih tinggi tetap tinggi karena kedua sinyal memiliki komponen musiman lambat. Bukti kausal menuntut model dinamik, pengendalian variabel lain, atau observasi independen.

**3.2 Analisis Komponen Utama**

**3.2.1 Spektrum Eigenvalue dan Pemilihan Dimensi**

Dekomposisi eigen menghasilkan $\mathrm{tr}\left(S\right)=12{,}0000000000$, galat ortogonalitas $\max\left|U^{\top}U-I\right|=6{,}66\times10^{-16}$, dan galat rekonstruksi kovarians $\max\left|U\Lambda U^{\top}-S\right|=1{,}89\times10^{-15}$.

| Komponen | Eigenvalue | Proporsi (%) | Kumulatif (%) |
|:---|---:|---:|---:|
| PC1 | 8,868316 | 73,9026 | 73,9026 |
| PC2 | 0,951419 | 7,9285 | 81,8311 |
| PC3 | 0,595813 | 4,9651 | 86,7962 |
| PC4 | 0,502738 | 4,1895 | 90,9857 |
| PC5 | 0,329739 | 2,7478 | 93,7335 |
| PC6 | 0,193730 | 1,6144 | 95,3480 |
| PC7 | 0,138370 | 1,1531 | 96,5010 |
| PC8 | 0,116187 | 0,9682 | 97,4693 |
| PC9 | 0,093422 | 0,7785 | 98,2478 |
| PC10 | 0,077587 | 0,6466 | 98,8943 |
| PC11 | 0,072474 | 0,6040 | 99,4983 |
| PC12 | 0,060206 | 0,5017 | 100,0000 |

![Scree plot eigenvalue dan kurva variansi kumulatif pada data latih 2024 dengan ambang 85%.](figures/fig_B1_scree_cumulative.png){width=14.5cm}

Ambang 85% terpenuhi pertama kali oleh PC3, sehingga $k_{\mathrm{opt}}=3$ dengan variansi kumulatif 86,7962%, dan nilai alternatif ditetapkan $k_{\mathrm{alt}}=1$ dengan variansi kumulatif 73,9026%. Rasio $\lambda_{1}/\lambda_{2}$ sebesar 9,32 menandakan adanya satu mode dominan.

**3.2.2 Loading Komponen Utama**

| Fitur | PC1 | PC2 | PC3 |
|:---|---:|---:|---:|
| `sst_c` | −0,3250 | −0,0095 | −0,0597 |
| `chlorophyll_mg_m3` | 0,2957 | 0,1758 | 0,2526 |
| `wind_alongshore_m_s` | 0,3215 | 0,0024 | 0,0343 |
| `current_offshore_m_s` | 0,3111 | 0,0372 | 0,0778 |
| `salinity_psu` | 0,2665 | −0,3117 | 0,2235 |
| `sea_level_anomaly_m` | −0,3154 | 0,0705 | −0,1177 |
| `nitrate_umol_l` | 0,3223 | 0,0500 | 0,0324 |
| `phosphate_umol_l` | 0,3157 | 0,0072 | 0,0464 |
| `dissolved_oxygen_mg_l` | −0,1945 | 0,5831 | 0,7350 |
| `mixed_layer_depth_m` | −0,2457 | −0,0757 | 0,1535 |
| `thermocline_depth_m` | −0,3223 | 0,0358 | −0,0738 |
| `solar_radiation_w_m2` | 0,1752 | 0,7183 | −0,5377 |

![Koefisien eigenvector PC1 dan PC2 pada 12 fitur terstandardisasi.](figures/fig_B2_loadings_pc1_pc2.png){width=14.5cm}

**3.2.3 Skor dan Dinamika Temporal**

![Sebaran skor PC1 dan PC2 pada data latih 2024 serta data uji 2025 yang diwarnai berdasarkan bulan.](figures/fig_B3_pc1_pc2_scatter.png){width=15.5cm}

![Skor PC1 harian sepanjang 2024–2025 beserta rata-rata bergerak 15 hari.](figures/fig_B4_pc1_timeseries.png){width=15.5cm}

Rata-rata bulanan skor PC1 bernilai −3,720 pada Januari 2024 dan +3,603 pada Juli 2024, sedangkan pada 2025 bernilai −2,855 pada Januari dan +4,174 pada September. Korelasi profil bulanan antara kedua tahun sebesar 0,9662. Skor PC1 latih memiliki mean 0,0000 dan simpangan baku 2,9780, sedangkan skor PC1 uji memiliki mean 0,5413 dan simpangan baku 2,8668.

**3.2.4 Variansi Residual dan Galat Rekonstruksi**

| $k$ | Kumulatif (%) | Variansi residual | Residual (%) | RMSE latih |
|:---|---:|---:|---:|---:|
| 1 | 73,9026 | 3,1317 | 26,0974 | 0,5109 |
| 2 | 81,8311 | 2,1803 | 18,1689 | 0,4262 |
| 3 | 86,7962 | 1,5845 | 13,2038 | 0,3634 |

**3.2.5 Jawaban Pertanyaan Analisis Bagian B**

**B.1 Jumlah komponen untuk ambang 85% dan variansi yang dipertahankan.** Ambang 85% membutuhkan tiga komponen dengan variansi kumulatif 86,7962%, karena dua komponen hanya mempertahankan 81,8311%. PC1 mempertahankan 73,9026% dan PC1 bersama PC2 mempertahankan 81,8311%.

**B.2 Fitur dengan koefisien absolut terbesar dan makna tanda.** Pada PC1, koefisien absolut terbesar dimiliki oleh `sst_c` (−0,3250), `thermocline_depth_m` (−0,3223), `nitrate_umol_l` (+0,3223), `wind_alongshore_m_s` (+0,3215), `phosphate_umol_l` (+0,3157), dan `sea_level_anomaly_m` (−0,3154). Tanda negatif pada SST, termoklin, dan anomali tinggi muka laut berlawanan dengan tanda positif pada angin, nitrat, fosfat, salinitas, dan klorofil, sehingga satu mode fisik yang koheren terbentuk, yaitu permukaan yang mendingin disertai pengangkatan lapisan bawah yang membawa nutrien. Pada PC2, koefisien absolut terbesar dimiliki oleh `solar_radiation_w_m2` (+0,7183), `dissolved_oxygen_mg_l` (+0,5831), dan `salinity_psu` (−0,3117), sehingga komponen ini lebih mencerminkan musim radiasi dan kimia air. Tanda eigenvector bersifat arbitrer karena $S\left(-v\right)=\lambda\left(-v\right)$ juga terpenuhi. Penggantian $v$ menjadi $-v$ membalik tanda skor, tetapi tidak mengubah rekonstruksi $TV^{\top}$ maupun eigenvalue, sehingga tanda hanya bermakna setelah konvensi ditetapkan. Konvensi yang dipakai menetapkan loading SST bernilai negatif agar skor PC1 positif bersesuaian dengan kondisi mirip upwelling.

**B.3 Asosiasi PC1 dengan SST rendah dan nutrien tinggi.** Loading PC1 bernilai negatif untuk SST dan positif untuk nitrat serta fosfat, sehingga skor PC1 tinggi bersesuaian dengan SST rendah dan nutrien tinggi. PC1 tidak dinyatakan sebagai intensitas upwelling terukur karena komponen ini juga memuat salinitas, oksigen terlarut, dan radiasi matahari, serta besarannya bergantung pada standardisasi dan konvensi tanda. Pola 2025 serupa dengan 2024 dengan korelasi profil bulanan 0,9662, yaitu negatif pada Januari–April dan positif pada Juni–Oktober. Perbedaannya, 2025 memiliki puncak lebih tinggi pada Agustus (+4,111) dan September (+4,174) dibandingkan 2024 (+3,551 dan +3,009), serta musim positif yang lebih lebar karena November 2025 masih bernilai +0,379.

**B.4 Informasi yang hilang bila hanya PC1 dipertahankan.** Dengan PC1 saja, variansi residual sebesar 3,1317 dari total 12 atau 26,0974% tidak terwakili, dan RMSE rekonstruksi latih bernilai 0,5109 satuan baku. Informasi yang hilang merupakan variasi ortogonal terhadap mode upwelling, yaitu radiasi matahari dan oksigen terlarut pada PC2 serta variasi sekunder salinitas dan klorofil pada PC3. Pada $k=3$, residual masih sebesar 1,5845 atau 13,2038% dan terkonsentrasi pada `mixed_layer_depth_m` (0,4451), `salinity_psu` (0,2480), serta `chlorophyll_mg_m3` (0,1569). Fitur dengan loading kecil, seperti radiasi matahari sebesar 0,1752 dan oksigen terlarut sebesar −0,1945, direkonstruksi mendekati nilai rata-rata, sehingga anomali nonmusiman pada fitur tersebut tidak tertangkap.

**3.3 Probabilistic Principal Component Analysis**

**3.3.1 Estimasi Parameter dan Stabilitas Numerik**

| Besaran | $k_{\mathrm{opt}}=3$ | $k_{\mathrm{alt}}=1$ |
|:---|---:|---:|
| $\sigma^{2}$ | 0,176050 | 0,284699 |
| Pemeriksaan $\sigma^{2}>0$ | terpenuhi | terpenuhi |
| $\lambda_{j}$ yang dipertahankan | 8,868316; 0,951419; 0,595813 | 8,868316 |
| $\min\left(\lambda_{j}-\sigma^{2}\right)$ | +0,419763 | +8,583617 |
| Pemeriksaan $\lambda_{j}>\sigma^{2}$ | terpenuhi | terpenuhi |
| Ukuran $W$ | 12 × 3 | 12 × 1 |
| Galat cek $M=W^{\top}W+\sigma^{2}I$ | 0,00 | 0,00 |
| Elemen off-diagonal $M$ terbesar | $2{,}21\times10^{-16}$ | 0,00 |
| $\mathrm{diag}\left(P\right)$ | 0,019852; 0,185040; 0,295479 | 0,032103 |

Seluruh eigenvalue yang dipertahankan bernilai lebih besar daripada $\sigma^{2}$, sehingga akar pada $W$ bersifat real dan tidak ditemukan masalah numerik. Matriks $M$ bersifat diagonal hingga presisi mesin karena eigenvector bersifat ortogonal.

**3.3.2 Posterior Laten pada Data Uji 2025**

![Mean posterior komponen laten pertama pada data uji 2025 beserta pita ketidakpastian 95%.](figures/fig_C1_ppca_posterior_2025.png){width=15.5cm}

Untuk $k=3$ diperoleh $P_{11}=0{,}019852$, $\sigma=\sqrt{P_{11}}=0{,}140896$, dan lebar pita 95% sebesar $\pm0{,}276156$. Nilai $m_{1}$ berkisar antara −1,5945 dan +2,1250 dengan mean 0,1799 dan simpangan baku 0,9531. Untuk $k=1$ diperoleh $P_{11}=0{,}032103$ dan lebar pita 95% sebesar $\pm0{,}351179$. Pita tersebut berlebar konstan sepanjang tahun karena $P$ tidak bergantung pada observasi.

**3.3.3 Geometri PCA dan PPCA pada Bidang SST–Klorofil-a**

![Ilustrasi geometri PCA dan PPCA pada bidang SST dan klorofil-a terstandardisasi dengan k = 1.](figures/fig_C2_geometry_2d.png){width=11.5cm}

Model dua fitur menghasilkan $\lambda=\left[1{,}853797;\ 0{,}146203\right]$ dan $\sigma^{2}=0{,}146203$. Vektor laten bernilai $W=\left[-0{,}924012;\ +0{,}924012\right]$ dengan panjang 1,306750, dan kovarians marginalnya adalah

$$C=WW^{\top}+\sigma^{2}I_{2}=\begin{bmatrix}1 & -0{,}853797\\ -0{,}853797 & 1\end{bmatrix}$$

Elips marginal 95% memiliki panjang sumbu 3,3326 dan 0,9359. Arah PCA dan $W$ berimpit karena keduanya diturunkan dari eigenvector pertama, sedangkan perbedaannya terletak pada panjang vektor.

**3.3.4 Jawaban Pertanyaan Analisis Bagian C**

**C.1 Arti $W$, $z$, dan $\sigma^{2}$.** Matriks $W$ berukuran $d\times k$ merupakan matriks loading yang memetakan komponen laten ke ruang fitur, sehingga kolom ke-$j$ menunjukkan arah dan kekuatan pengaruh faktor laten $z_{j}$ terhadap 12 variabel teramati. Vektor $z$ berukuran $k$ merupakan variabel laten tak teramati per hari yang merangkum kondisi oseanografis, dengan prior $\mathcal{N}\left(0,I_{k}\right)$ yang menetapkan skalanya. Parameter $\sigma^{2}$ merupakan variansi derau isotropik yang tidak dijelaskan oleh $k$ faktor dan bernilai sama untuk semua fitur. Nilai $\sigma^{2}$ bukan ukuran langsung kesalahan sensor karena parameter tersebut menyerap seluruh deviasi model, meliputi dinamika yang tidak tertangkap $k$ faktor, ketidaklinearan, heteroskedastisitas, kesalahan spesifikasi, dan variasi alami yang tidak relevan. Karena dipaksakan identik untuk 12 fitur dengan satuan berbeda setelah standardisasi, nilai $\sigma^{2}=0{,}176050$ tidak dapat diterjemahkan menjadi akurasi fisik SST, klorofil-a, atau arus.

**C.2 Perbedaan skor PCA dan mean posterior PPCA.** Skor PCA merupakan proyeksi ortogonal $t=V_{k}^{\top}y$ yang memaksimalkan variansi dan meminimalkan galat kuadrat. Mean posterior PPCA merupakan estimasi Bayes di bawah prior $z\sim\mathcal{N}\left(0,I_{k}\right)$ dan derau $\sigma^{2}I_{d}$. Pada solusi analitis ini, matriks $M$ bersifat diagonal sehingga

$$m_{j}\left(y\right)=\frac{\sqrt{\lambda_{j}-\sigma^{2}}}{\lambda_{j}}\,t_{j}=\sqrt{\frac{\lambda_{j}-\sigma^{2}}{\lambda_{j}^{2}}}\;t_{j}$$

Setiap skor PCA dikalikan faktor lebih kecil daripada satu, yaitu 0,332449 untuk $j=1$ pada $k=3$ dan 0,330365 pada $k=1$. Faktor tersebut merupakan efek shrinkage karena prior menekan nilai laten yang jauh dari nol, sehingga estimasi menjadi lebih stabil dengan sedikit bias menuju nol. Shrinkage menguat ketika $\sigma^{2}$ relatif besar terhadap $\lambda_{j}$.

**C.3 Lebar pita posterior yang konstan.** Pada model PPCA standar dengan fitur lengkap dan derau isotropik, kovarians posterior $P=\sigma^{2}\left(W^{\top}W+\sigma^{2}I\right)^{-1}$ hanya bergantung pada parameter model dan tidak bergantung pada $y$. Akibatnya $P_{11}$ serta lebar pita $2\times1{,}96\sqrt{P_{11}}=0{,}552311$ bernilai konstan untuk semua hari. Pita tersebut menyatakan ketidakpastian posterior komponen laten $z_{1}$ diberikan observasi $y$, bukan interval prediksi SST dan bukan ketidakpastian parameter populasi. Interval prediksi SST menuntut penambahan variansi derau $\sigma^{2}$ serta ketidakpastian parameter, sedangkan ketidakpastian parameter populasi mengecil seiring bertambahnya $N$. Nilai $P$ di sini merupakan variansi posterior per observasi yang tidak menyusut hanya karena jumlah sampel bertambah.

**C.4 Kaitan pola laten pertama dengan indikasi upwelling.** Nilai $m_{1}\left(y\right)$ bernilai negatif pada awal tahun dan positif pada Juli–September, sama seperti PC1. Korelasi antara PC1 dan $m_{1}$ pada data uji bernilai 1,000000000000 untuk kedua nilai $k$, dengan kemiringan regresi 0,33244924 pada $k=3$ dan 0,33036500 pada $k=1$, serta intersep nol hingga orde $10^{-15}$. Kesamaan tersebut merupakan konsekuensi aljabar karena $W=V_{k}\left(\Lambda_{k}-\sigma^{2}I\right)^{1/2}$ dan $V_{k}^{\top}V_{k}=I$ menghasilkan $M=\Lambda_{k}$, sehingga

$$m_{1}\left(y\right)=\sqrt{\frac{\lambda_{1}-\sigma^{2}}{\lambda_{1}^{2}}}\;\mathrm{PC1}$$

Dengan demikian $m_{1}$ identik dengan PC1 hingga faktor skala positif dan tanda, sehingga mewarisi interpretasi PC1 sebagai indeks pola upwelling, tetapi tetap bukan pengukuran intensitas upwelling secara langsung.

**C.5 Keterbatasan asumsi derau isotropik.** Asumsi $\sigma^{2}I_{d}$ menyatakan bahwa semua variabel memiliki varians sisa yang sama dan tidak saling berkorelasi setelah komponen laten diperhitungkan. Pada data oseanografi, asumsi tersebut jarang realistis karena skala galat SST satelit, produk klorofil-a, dan arus tidak sama, sisa variasi berkorelasi secara spasial dan temporal melalui front, eddy, dan autokorelasi harian, heteroskedastisitas musiman berpotensi muncul pada musim peralihan, dan beberapa variabel merupakan turunan dari proses yang sama sehingga deraunya tidak independen. Konsekuensinya, $\sigma^{2}$ menyerap misfit terstruktur, pita posterior berpotensi terlalu optimistis atau terlalu lebar secara seragam, dan faktor laten dapat terdistorsi oleh fitur berderau besar. Model dengan matriks derau diagonal per fitur atau factor analysis dengan $\Psi$ diagonal tidak seragam bersifat lebih realistis, tetapi berada di luar cakupan laporan ini.

**3.4 Evaluasi dan Perbandingan Metode**

**3.4.1 Galat Rekonstruksi pada Skala Baku**

| $k$ | PCA | PPCA | Selisih |
|:---|---:|---:|---:|
| 3 | 0,355207 | 0,366506 | +0,011299 |
| 1 | 0,521394 | 0,522094 | +0,000700 |

![Perbandingan RMSE rekonstruksi skala baku antara PCA dan PPCA pada dua nilai k.](figures/fig_D2_rmse_comparison.png){width=12.5cm}

**3.4.2 Galat Rekonstruksi pada Satuan Asli**

| Fitur | $k$ | PCA | PPCA |
|:---|---:|---:|---:|
| `sst_c` (°C) | 3 | 0,252858 | 0,253700 |
| `sst_c` (°C) | 1 | 0,256021 | 0,258198 |
| `chlorophyll_mg_m3` (mg/m³) | 3 | 0,138361 | 0,141400 |
| `chlorophyll_mg_m3` (mg/m³) | 1 | 0,173023 | 0,173311 |

Korelasi antara nilai aktual dan rekonstruksi pada $k=3$ bernilai 0,967647 untuk SST dan 0,916051 untuk klorofil-a pada PCA, serta 0,967646 dan 0,912634 pada PPCA.

**3.4.3 Perbandingan Nilai Asli dan Rekonstruksi**

![Perbandingan nilai aktual dan rekonstruksi PCA serta PPCA pada data uji 2025 untuk SST dan klorofil-a.](figures/fig_D1_reconstruction_timeseries.png){width=15.5cm}

Kedua metode menangkap siklus musiman dengan baik, tetapi keduanya menghaluskan puncak dan lembah harian serta tidak menangkap fluktuasi skala pendek. Rekonstruksi PCA dan PPCA hampir berimpit, dengan PPCA sedikit lebih halus akibat shrinkage terutama pada nilai ekstrem.

**3.4.4 Jawaban Pertanyaan Analisis Bagian D**

**D.1 Metode dengan galat lebih kecil dan batas kesimpulannya.** PCA menghasilkan RMSE lebih kecil pada kedua nilai $k$, yaitu 0,355207 berbanding 0,366506 pada $k=3$ dan 0,521394 berbanding 0,522094 pada $k=1$. Pada satuan asli untuk $k=3$, RMSE SST bernilai 0,252858 °C pada PCA dan 0,253700 °C pada PPCA, sedangkan RMSE klorofil-a bernilai 0,138361 mg/m³ dan 0,141400 mg/m³. Galat yang lebih kecil tidak otomatis berarti model lebih unggul untuk semua tujuan karena PCA dioptimalkan tepat untuk meminimalkan galat rekonstruksi kuadrat sesuai sifat Eckart–Young, sehingga keunggulan tersebut bersifat konstruktif. PPCA mengoptimalkan likelihood marginal dan menghasilkan distribusi posterior, sehingga mengorbankan sebagian kecocokan rekonstruksi melalui shrinkage untuk memperoleh estimasi laten yang lebih stabil, ketidakpastian eksplisit, dan penanganan data hilang secara probabilistik. Untuk rekonstruksi sinyal murni, PCA lebih sesuai, sedangkan untuk inferensi laten, deteksi anomali, atau penggabungan prior, PPCA lebih kaya.

**D.2 Pengaruh perubahan $k$ terhadap galat dan kompleksitas.** Perubahan dari $k=1$ ke $k=3$ menurunkan RMSE PCA dari 0,521394 menjadi 0,355207 atau 31,9%, dan menurunkan RMSE PPCA dari 0,522094 menjadi 0,366506 atau 29,8%. Manfaat marginal mengecil karena PC2 dan PC3 bersama hanya menambah 12,893 poin persentase variansi. Kompleksitas representasi meningkat seiring bertambahnya jumlah parameter loading sebesar $12k$, bertambahnya kesulitan interpretasi, dan meningkatnya risiko overfitting pada data uji. Nilai $k=3$ merupakan kompromi sesuai ambang 85%, sedangkan $k=1$ jauh lebih sederhana dengan 73,9026% variansi, tetapi menyisakan galat lebih besar terutama pada klorofil-a (0,4932 berbanding 0,3944 satuan baku) dan radiasi matahari (0,9208 berbanding 0,2318 satuan baku).

**D.3 Korelasi PC1 dengan $m_{1}$ dan pembuktian kesamaannya.** Korelasi pada data uji bernilai 1,000000000000 untuk $k=3$ dan $k=1$. Pembuktian dilakukan melalui $W=V_{k}\left(\Lambda_{k}-\sigma^{2}I_{k}\right)^{1/2}$ dan $V_{k}^{\top}V_{k}=I_{k}$, sehingga

$$M=W^{\top}W+\sigma^{2}I_{k}=\left(\Lambda_{k}-\sigma^{2}I_{k}\right)+\sigma^{2}I_{k}=\Lambda_{k}$$

Akibatnya $m\left(y\right)=\Lambda_{k}^{-1}\left(\Lambda_{k}-\sigma^{2}I_{k}\right)^{1/2}V_{k}^{\top}\left(y-\mu\right)$, sehingga komponen pertama berbentuk

$$m_{1}\left(y\right)=\sqrt{\frac{\lambda_{1}-\sigma^{2}}{\lambda_{1}^{2}}}\;\mathrm{PC1}$$

Faktor skala bernilai positif, yaitu 0,332449 pada $k=3$ dan 0,330365 pada $k=1$, sehingga korelasi bernilai tepat satu. Pembalikan tanda eigenvector mengubah faktor menjadi negatif dan korelasi menjadi −1, tetapi makna substantifnya tetap sama.

**D.4 Keunggulan PPCA dan keterbatasan kedua metode pada data deret waktu.** PPCA menyediakan kerangka probabilistik dengan likelihood yang dapat digunakan untuk memilih $k$ dan membandingkan model, memberikan distribusi posterior laten sebagai ukuran ketidakpastian per observasi, memungkinkan penanganan nilai hilang dan data baru secara prinsipil, memisahkan variansi laten dari derau sehingga loading tidak dipaksa menjelaskan seluruh variansi, dan menyediakan model generatif untuk simulasi data baru. Kedua metode memiliki keterbatasan bersama karena keduanya memodelkan setiap hari secara independen sebagai vektor fitur tanpa struktur waktu, autokorelasi, lag, maupun transisi. Kemulusan skor laten muncul karena fitur masukan berkorelasi musiman, bukan karena model mempelajari dinamika. Keduanya juga bersifat linear dan Gaussian, sehingga tidak menangkap ketidaklinearan, rezim ekstrem, atau interaksi musiman yang kompleks. Untuk tujuan peramalan atau inferensi dinamik, model state-space, dynamic factor model, atau model rekuren bersifat lebih sesuai.

**D.5 Kesimpulan sintesis.** Data 2024–2025 mendukung adanya pola yang konsisten dengan upwelling, yaitu SST yang menurun, angin sepanjang pantai yang menguat, termoklin yang dangkal, nitrat dan fosfat yang meningkat, serta klorofil-a yang meningkat dengan lag sekitar lima hari. Pola tersebut berulang pada 2025 dengan korelasi profil bulanan PC1 sebesar 0,9662. PC1 menjelaskan 73,9026% variansi dengan arah loading yang koheren terhadap mekanisme upwelling. Kesimpulan tersebut memiliki batas karena data merupakan simulasi sehingga struktur yang ditemukan mencerminkan asumsi generator, tidak tersedia pengukuran langsung intensitas upwelling sehingga PC1 dan $m_{1}$ bersifat indeks statistik multivariat dan bukan transport Ekman terukur, korelasi dan lag tidak membuktikan kausalitas, serta asumsi model yang linear, Gaussian, berderau isotropik, dan independen secara temporal membatasi generalisasi. Validasi independen dibutuhkan melalui data satelit SST dan klorofil, mooring angin dan arus, pengukuran CTD nutrien pada lokasi dan periode berbeda, serta pembandingan dengan coastal upwelling index berbasis transport Ekman. Hasil analisis paling tepat dibaca sebagai bukti eksploratif bahwa 12 variabel dapat diringkas menjadi beberapa mode yang konsisten dengan dinamika upwelling, bukan sebagai konfirmasi empiris final.

**4. Kesimpulan**

Tiga komponen utama menjelaskan 86,7962% variansi data latih, dengan PC1 menjelaskan 73,9026% dan PC1 bersama PC2 menjelaskan 81,8311%. Loading PC1 membentuk pola koheren berupa SST, termoklin, dan anomali tinggi muka laut yang bernilai negatif berpasangan dengan angin, nitrat, fosfat, salinitas, dan klorofil yang bernilai positif. Solusi maximum likelihood PPCA menghasilkan $\sigma^{2}=0{,}176050$ pada $k=3$ dan $\sigma^{2}=0{,}284699$ pada $k=1$ dengan seluruh eigenvalue yang dipertahankan lebih besar daripada $\sigma^{2}$. Mean posterior laten pertama identik dengan skor PC1 hingga faktor skala 0,332449 dan 0,330365, sehingga korelasi keduanya bernilai satu. PCA menghasilkan galat rekonstruksi lebih kecil karena dioptimalkan untuk kriteria tersebut, sedangkan PPCA memberikan representasi probabilistik dengan ketidakpastian eksplisit. Pola musiman yang konsisten dengan upwelling teridentifikasi pada Juli 2024 serta Agustus–September 2025 dengan jeda respons klorofil-a sekitar lima hari, dan pola tersebut berulang pada 2025.

**Daftar Gambar**

| Nomor | Judul | Berkas |
|:---|:---|:---|
| 1 | Deret waktu empat variabel kunci | `fig_A1_timeseries.png` |
| 2 | Matriks korelasi 12 fitur | `fig_A2_corr_heatmap.png` |
| 3 | Sebaran SST terhadap klorofil-a | `fig_A3_sst_chl_scatter.png` |
| 4 | Korelasi lag angin terhadap klorofil-a | `fig_A4_lag_correlation.png` |
| 5 | Scree plot dan variansi kumulatif | `fig_B1_scree_cumulative.png` |
| 6 | Loading PC1 dan PC2 | `fig_B2_loadings_pc1_pc2.png` |
| 7 | Skor PC1–PC2 latih dan uji | `fig_B3_pc1_pc2_scatter.png` |
| 8 | Skor PC1 sepanjang 2024–2025 | `fig_B4_pc1_timeseries.png` |
| 9 | Posterior laten pertama 2025 | `fig_C1_ppca_posterior_2025.png` |
| 10 | Geometri PCA dan PPCA | `fig_C2_geometry_2d.png` |
| 11 | Aktual dan rekonstruksi 2025 | `fig_D1_reconstruction_timeseries.png` |
| 12 | Perbandingan RMSE skala baku | `fig_D2_rmse_comparison.png` |

**Lampiran A. RMSE per Fitur pada Skala Baku**

| Fitur | $k=3$ PCA | $k=3$ PPCA | $k=1$ PCA | $k=1$ PPCA |
|:---|---:|---:|---:|---:|
| `sst_c` | 0,2443 | 0,2451 | 0,2473 | 0,2494 |
| `chlorophyll_mg_m3` | 0,3944 | 0,4030 | 0,4932 | 0,4940 |
| `wind_alongshore_m_s` | 0,2743 | 0,2753 | 0,2802 | 0,2800 |
| `current_offshore_m_s` | 0,3508 | 0,3508 | 0,3504 | 0,3533 |
| `salinity_psu` | 0,4787 | 0,4925 | 0,6408 | 0,6410 |
| `sea_level_anomaly_m` | 0,2986 | 0,3034 | 0,3286 | 0,3319 |
| `nitrate_umol_l` | 0,2684 | 0,2693 | 0,2712 | 0,2742 |
| `phosphate_umol_l` | 0,3283 | 0,3290 | 0,3359 | 0,3347 |
| `dissolved_oxygen_mg_l` | 0,1521 | 0,2468 | 0,8118 | 0,8110 |
| `mixed_layer_depth_m` | 0,6716 | 0,6714 | 0,6838 | 0,6841 |
| `thermocline_depth_m` | 0,2729 | 0,2715 | 0,2774 | 0,2770 |
| `solar_radiation_w_m2` | 0,2318 | 0,2997 | 0,9208 | 0,9224 |

**Lampiran B. Variansi Residual per Fitur pada $k=3$**

| Fitur | Variansi residual | Pangsa (%) |
|:---|---:|---:|
| `mixed_layer_depth_m` | 0,4451 | 28,09 |
| `salinity_psu` | 0,2480 | 15,65 |
| `chlorophyll_mg_m3` | 0,1569 | 9,90 |
| `current_offshore_m_s` | 0,1369 | 8,64 |
| `phosphate_umol_l` | 0,1148 | 7,24 |
| `sea_level_anomaly_m` | 0,1049 | 6,62 |
| `wind_alongshore_m_s` | 0,0825 | 5,21 |
| `nitrate_umol_l` | 0,0760 | 4,80 |
| `thermocline_depth_m` | 0,0744 | 4,70 |
| `solar_radiation_w_m2` | 0,0647 | 4,08 |
| `sst_c` | 0,0610 | 3,85 |
| `dissolved_oxygen_mg_l` | 0,0192 | 1,21 |
