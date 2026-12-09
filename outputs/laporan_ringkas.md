**Identifikasi Pola Dinamika Upwelling dengan PCA dan PPCA**

**Laporan Analisis Data Harian Perairan Selatan Jawa 2024–2025**

Nama: Ihsan Muhammad Akbar. NIM: M0503261058. Program Studi: Magister Ilmu Komputer, IPB University. Mata Kuliah: Pengenalan Pola. Dataset: `upwelling_daily.csv` dengan 731 observasi harian pada 2024–2025. Berkas pendukung: `notebook.ipynb` dan `outputs/figures/` yang memuat 12 gambar beresolusi 300 DPI.

**Ringkasan**

Peringkasan 12 variabel perairan selatan Jawa dilakukan dengan Analisis Komponen Utama (PCA) dan Probabilistic Principal Component Analysis (PPCA). Data dibagi secara temporal menjadi 366 hari latih pada 2024 dan 365 hari uji pada 2025, kovarians dihitung dengan pembagi $N$, dan standardisasi memakai parameter data latih. Tiga komponen menjelaskan 86,796% variansi latih, sedangkan satu komponen menjelaskan 73,903%. Solusi maximum likelihood PPCA menghasilkan $\sigma^{2}=0{,}176050$ pada $k=3$ dan $\sigma^{2}=0{,}284699$ pada $k=1$. Korelasi skor PC1 dengan mean posterior laten pertama pada data uji bernilai 1,000000, sedangkan RMSE rekonstruksi skala baku PCA sebesar 0,355207 dan PPCA sebesar 0,366506 pada $k=3$. Pola yang konsisten dengan upwelling teridentifikasi pada Juli 2024 serta Agustus–September 2025 dengan jeda respons klorofil-a sekitar lima hari.

**1. Pendahuluan**

Pemantauan harian perairan selatan Jawa menghasilkan 12 variabel fisik, kimia, dan biologi yang berbeda satuan, saling berkorelasi, mengandung derau, dan berubah menurut musim. Upwelling pesisir terjadi ketika transport Ekman membawa air permukaan menjauhi pantai sehingga air lapisan bawah yang relatif dingin dan kaya nutrien naik ke permukaan, sedangkan respons biologis berupa peningkatan klorofil-a muncul setelah jeda waktu. Intensitas upwelling tidak diukur secara langsung, sehingga pola dominan diturunkan dari struktur multivariat data. Permasalahan yang diselesaikan adalah sejauh mana 12 dimensi dapat diringkas menjadi sedikit komponen tanpa kehilangan variansi secara berlebihan, serta informasi tambahan yang diberikan PPCA dibandingkan PCA mengenai ketidakpastian representasi laten. Analisis bertujuan menjelaskan hubungan antarvariabel dan pola temporal, mengimplementasikan PCA beserta pemilihan komponen dan interpretasi loading, skor, serta galat rekonstruksi, mengimplementasikan PPCA melalui solusi maximum likelihood analitis dan posterior laten, dan membandingkan kedua metode pada data uji yang sama dalam konteks oseanografi.

**2. Data dan Metode**

**2.1 Data dan Pembagian Temporal**

Dataset memuat 731 observasi harian dengan satu kolom tanggal dan 12 fitur numerik. Kolom `date` hanya dipakai untuk pengurutan, pembagian data, analisis lag, dan visualisasi, sehingga tidak pernah menjadi masukan model. Data merupakan hasil simulasi tanpa label kelas upwelling. Pemeriksaan menunjukkan tanggal bersifat monoton naik dengan selisih tepat satu hari, tanpa duplikasi baris, duplikasi tanggal, maupun nilai hilang. Data latih mencakup 366 hari pada 2024 dan data uji mencakup 365 hari pada 2025, tanpa pengacakan karena observasi berkorelasi secara temporal.

**2.2 Standardisasi**

Mean dan simpangan baku dihitung hanya dari data latih dengan pembagi $N$ agar konsisten dengan solusi maximum likelihood PPCA, kemudian parameter tersebut diterapkan pada data uji.

$$y_{nj}=\frac{x_{nj}-\mu_{j}}{\sigma_{j}},\qquad \mu_{j}=\frac{1}{N}\sum_{n=1}^{N}x_{nj},\qquad \sigma_{j}=\sqrt{\frac{1}{N}\sum_{n=1}^{N}\left(x_{nj}-\mu_{j}\right)^{2}}$$

Matriks data baku dinotasikan $Y\in\mathbb{R}^{N\times d}$ dengan $N=366$ dan $d=12$. Verifikasi menghasilkan $\max\left|\bar{y}\right|=2{,}11\times10^{-14}$ dan simpangan baku yang menyimpang dari satu sebesar $1{,}11\times10^{-16}$.

**2.3 Analisis Komponen Utama**

Kovarians sampel dihitung dengan pembagi $N$ dan didekomposisi secara eigen menggunakan NumPy.

$$S=\frac{1}{N}Y^{\top}Y,\qquad Sv_{i}=\lambda_{i}v_{i},\qquad \lambda_{1}\ge\lambda_{2}\ge\cdots\ge\lambda_{d}$$

Skor dan rekonstruksi untuk $V_{k}=\left[v_{1},\dots,v_{k}\right]$ berbentuk $T=YV_{k}$ dan $\hat{Y}=TV_{k}^{\top}$. Nilai $k_{\mathrm{opt}}$ dipilih sebagai bilangan terkecil yang memenuhi variansi kumulatif minimal 85%, sedangkan $k_{\mathrm{alt}}$ ditetapkan sebesar 1 karena $k_{\mathrm{opt}}>1$.

**2.4 Probabilistic Principal Component Analysis**

Model generatif PPCA untuk data baku adalah

$$y=Wz+\mu+\epsilon,\qquad z\sim\mathcal{N}\left(0,I_{k}\right),\qquad \epsilon\sim\mathcal{N}\left(0,\sigma^{2}I_{d}\right)$$

dengan $z$ dan $\epsilon$ independen serta $p\left(y\right)=\mathcal{N}\left(\mu,C\right)$ dan $C=WW^{\top}+\sigma^{2}I_{d}$. Solusi maximum likelihood analitis dengan rotasi identitas $R=I_{k}$ adalah

$$\sigma^{2}=\frac{1}{d-k}\sum_{j=k+1}^{d}\lambda_{j},\qquad W=V_{k}\left(\Lambda_{k}-\sigma^{2}I_{k}\right)^{1/2}$$

dengan syarat $\sigma^{2}>0$ dan $\lambda_{j}>\sigma^{2}$ untuk $j=1,\dots,k$. Posterior laten dan rekonstruksi mean sinyal dihitung melalui penyelesaian sistem linear, bukan invers eksplisit.

$$M=W^{\top}W+\sigma^{2}I_{k},\qquad m\left(y\right)=M^{-1}W^{\top}\left(y-\mu\right),\qquad P=\sigma^{2}M^{-1},\qquad \hat{y}=\mu+W\,m\left(y\right)$$

Seluruh operasi $M^{-1}$ diimplementasikan dengan fungsi `np.linalg.solve`.

**2.5 Metrik Evaluasi**

Galat rekonstruksi data uji diukur pada skala baku dengan $N_{\mathrm{uji}}=365$,

$$\mathrm{RMSE}=\sqrt{\frac{1}{N_{\mathrm{uji}}d}\sum_{n=1}^{N_{\mathrm{uji}}}\sum_{j=1}^{d}\left(y_{nj}-\hat{y}_{nj}\right)^{2}}$$

Rekonstruksi `sst_c` dan `chlorophyll_mg_m3` dikembalikan ke satuan asli memakai $\mu_{j}$ dan $\sigma_{j}$ data latih sebelum RMSE masing-masing fitur dihitung. PPCA memakai rekonstruksi mean posterior.

**3. Hasil dan Pembahasan**

**3.1 Eksplorasi dan Praproses Data**

Rentang satuan antarf tur sangat lebar, yaitu radiasi matahari 120,9828–268,9581 W/m² dibandingkan arus lepas pantai −0,0427–0,3999 m/s. Tanpa standardisasi, kovarians mentah didominasi fitur bersatuan besar, sehingga radiasi matahari tampak paling penting semata-mata karena skalanya, sedangkan arus lepas pantai yang bervariansi kecil berpotensi tampak tidak penting meskipun merupakan proses kunci. Standardisasi menempatkan setiap fitur pada skala sebanding sehingga PCA mencerminkan struktur korelasi. Data uji 2025 memiliki mean bergeser antara −0,2148 dan +0,2766 serta simpangan baku antara 0,9394 dan 1,0777, dan pergeseran tersebut tidak dikoreksi karena parameter latih diterapkan apa adanya.

![Deret waktu harian SST (a), klorofil-a (b), angin sepanjang pantai (c), dan nitrat (d) pada 2024–2025; area jingga menandai Juli–September dan garis putus-putus menandai batas tahun.](figures_laporan/g1_deret_waktu.png){width=14.6cm}

Keempat panel deret waktu bergerak sinkron secara musiman. SST menurun dari sekitar 29 °C pada awal tahun menuju 26,5 °C pada pertengahan tahun, angin sepanjang pantai menguat dari sekitar 2,5 m/s menjadi 7,7–8,1 m/s, nitrat meningkat dari sekitar 1,2 µmol/L menjadi 5,7–6,1 µmol/L, dan klorofil-a naik dari sekitar 0,3 mg/m³ menuju 1,2–1,4 mg/m³. Suhu minimum bertepatan dengan angin maksimum dan nitrat maksimum, sedangkan puncak klorofil-a muncul setelah puncak fisik.

Lima pasangan dengan korelasi negatif terkuat adalah `sst_c`–`nitrate_umol_l` ($r=-0{,}9325$), `sst_c`–`wind_alongshore_m_s` ($r=-0{,}9279$), `wind_alongshore_m_s`–`thermocline_depth_m` ($r=-0{,}9228$), `nitrate_umol_l`–`thermocline_depth_m` ($r=-0{,}9186$), dan `sst_c`–`phosphate_umol_l` ($r=-0{,}9109$). Lima pasangan dengan korelasi positif terkuat adalah `sst_c`–`thermocline_depth_m` ($r=+0{,}9330$), `wind_alongshore_m_s`–`nitrate_umol_l` ($r=+0{,}9256$), `nitrate_umol_l`–`phosphate_umol_l` ($r=+0{,}9089$), `sea_level_anomaly_m`–`thermocline_depth_m` ($r=+0{,}9047$), dan `wind_alongshore_m_s`–`phosphate_umol_l` ($r=+0{,}9016$). Pasangan negatif terkuat menunjukkan bahwa pendinginan permukaan berjalan bersama peningkatan nitrat, sedangkan pasangan positif terkuat menunjukkan bahwa termoklin yang dalam berjalan bersama permukaan yang lebih hangat. Redundansi bersifat tinggi karena banyak pasangan memiliki $\left|r\right|>0{,}9$ akibat pengaruh satu siklus musiman yang sama, sehingga informasi 12 fitur tidak menempati 12 dimensi bebas dan satu komponen dominan wajar ditemukan. Matriks korelasi lengkap disajikan pada Gambar A1.

![Sebaran SST terhadap klorofil-a yang diwarnai berdasarkan bulan untuk data latih 2024 dan data uji 2025 (a), serta korelasi angin hari $t$ dengan klorofil-a hari $t+\ell$ pada data latih 2024 (b).](figures_laporan/g2_eda_hubungan.png){width=14.6cm}

Korelasi SST dengan klorofil-a bernilai $-0{,}8538$ pada 2024 dan $-0{,}8303$ pada 2025. Sebaran membentuk lintasan musiman dengan bulan pertengahan tahun berada pada kuadran SST rendah dan klorofil tinggi, sedangkan awal serta akhir tahun berada pada SST tinggi dan klorofil rendah. Selisih nilai absolut korelasi antartahun hanya 0,0235, sehingga hubungan negatif tersebut stabil.

Korelasi angin dan klorofil meningkat dari 0,8305 pada lag 0 menuju puncak 0,9127 pada lag 5, kemudian menurun menjadi 0,8943 pada lag 6, 0,8834 pada lag 7, dan 0,7739 pada lag 14, dengan jumlah pasangan tanggal valid menurun dari 366 menjadi 352. Kenaikan sebesar 0,0822 dari lag 0 ke lag 5 menunjukkan adanya jeda respons yang konsisten dengan mekanisme angin yang mendorong upwelling, nutrien yang naik, dan fitoplankton yang merespons beberapa hari kemudian. Korelasi tidak membuktikan kausalitas karena kedua variabel dipengaruhi siklus musiman bersama sebagai variabel pengganggu, autokorelasi kuat menurunkan jumlah sampel efektif di bawah 366, lag 5 berpotensi merupakan gabungan respons biologis dan memori sistem, dan tidak tersedia intervensi acak.

Indikasi upwelling paling kuat terjadi pada Juli–Agustus, dengan puncak fisik pada Juli 2024 dan Agustus 2025. SST mencapai minimum tahunan sebesar 26,549 °C pada Juli 2024 dan 26,454 °C pada Agustus 2025, angin sepanjang pantai mencapai maksimum 7,663 m/s dan 8,143 m/s, serta nitrat mencapai maksimum 5,701 µmol/L pada Juli 2024 dan 6,055 µmol/L pada September 2025. Klorofil-a memuncak pada September 2024 sebesar 1,177 mg/m³ dan pada September 2025 sebesar 1,249 mg/m³. Pola tersebut berulang pada 2025 dengan pergeseran waktu kecil karena puncak angin, SST dingin, dan nitrat bergeser dari Juli ke Agustus, sedangkan puncak klorofil tetap pada September. Korelasi profil rata-rata bulanan PC1 antara 2024 dan 2025 sebesar 0,9662 menegaskan konsistensi musiman antartahun.

**3.2 Analisis Komponen Utama**

Dekomposisi eigen menghasilkan $\mathrm{tr}\left(S\right)=12{,}0000000000$, galat ortogonalitas $\max\left|U^{\top}U-I\right|=6{,}66\times10^{-16}$, dan galat rekonstruksi kovarians $\max\left|U\Lambda U^{\top}-S\right|=1{,}89\times10^{-15}$. Spektrum eigenvalue disajikan pada Tabel 1, sedangkan spektrum lengkap dan loading seluruh komponen berada pada Lampiran A dan Lampiran B.

| Komponen | Eigenvalue | Proporsi (%) | Kumulatif (%) |
|:---|---:|---:|---:|
| PC1 | 8,868316 | 73,9026 | 73,9026 |
| PC2 | 0,951419 | 7,9285 | 81,8311 |
| PC3 | 0,595813 | 4,9651 | 86,7962 |
| PC4 | 0,502738 | 4,1895 | 90,9857 |
| PC5 | 0,329739 | 2,7478 | 93,7335 |
| PC6–PC12 | 0,193730–0,060206 | 6,2665 | 100,0000 |

Ambang 85% terpenuhi pertama kali oleh PC3, sehingga $k_{\mathrm{opt}}=3$ dengan variansi kumulatif 86,7962% dan $k_{\mathrm{alt}}=1$ dengan variansi kumulatif 73,9026%. Rasio $\lambda_{1}/\lambda_{2}$ sebesar 9,32 menandakan adanya satu mode dominan. Dengan PC1 saja, variansi residual sebesar 3,1317 dari total 12 atau 26,0974% tidak terwakili dan RMSE rekonstruksi latih bernilai 0,5109 satuan baku, sedangkan pada $k=2$ dan $k=3$ residual turun menjadi 2,1803 dan 1,5845 dengan RMSE 0,4262 dan 0,3634. Pada $k=3$ residual terkonsentrasi pada `mixed_layer_depth_m` (0,4451), `salinity_psu` (0,2480), dan `chlorophyll_mg_m3` (0,1569), sehingga informasi yang hilang berupa variasi ortogonal terhadap mode upwelling, yaitu musim radiasi dan oksigen terlarut pada PC2 serta variasi sekunder salinitas dan klorofil pada PC3. Fitur dengan loading kecil, seperti radiasi matahari sebesar 0,1752 dan oksigen terlarut sebesar −0,1945, direkonstruksi mendekati nilai rata-rata sehingga anomali nonmusiman pada fitur tersebut tidak tertangkap.

![Scree plot eigenvalue dan kurva variansi kumulatif dengan ambang 85% pada data latih 2024 (a), serta koefisien eigenvector PC1 dan PC2 pada 12 fitur terstandardisasi (b).](figures_laporan/g3_pca_komponen.png){width=14.6cm}

Pada PC1, koefisien absolut terbesar dimiliki oleh `sst_c` (−0,3250), `thermocline_depth_m` (−0,3223), `nitrate_umol_l` (+0,3223), `wind_alongshore_m_s` (+0,3215), `phosphate_umol_l` (+0,3157), dan `sea_level_anomaly_m` (−0,3154). Tanda negatif pada SST, termoklin, dan anomali tinggi muka laut berlawanan dengan tanda positif pada angin, nitrat, fosfat, salinitas, dan klorofil, sehingga terbentuk satu mode fisik yang koheren berupa permukaan yang mendingin disertai pengangkatan lapisan bawah yang membawa nutrien. Pada PC2, koefisien absolut terbesar dimiliki oleh `solar_radiation_w_m2` (+0,7183), `dissolved_oxygen_mg_l` (+0,5831), dan `salinity_psu` (−0,3117), sehingga komponen ini lebih mencerminkan musim radiasi dan kimia air. Tanda eigenvector bersifat arbitrer karena $S\left(-v\right)=\lambda\left(-v\right)$ juga terpenuhi, sehingga penggantian $v$ menjadi $-v$ membalik tanda skor tanpa mengubah rekonstruksi $TV^{\top}$ maupun eigenvalue. Konvensi yang dipakai menetapkan loading SST bernilai negatif agar skor PC1 positif bersesuaian dengan kondisi mirip upwelling.

![Sebaran skor PC1 dan PC2 pada data latih 2024 serta data uji 2025 yang diwarnai berdasarkan bulan (a), serta skor PC1 harian 2024–2025 beserta rata-rata bergerak 15 hari (b).](figures_laporan/g4_pca_skor.png){width=14.6cm}

Loading PC1 bernilai negatif untuk SST dan positif untuk nitrat serta fosfat, sehingga skor PC1 tinggi bersesuaian dengan SST rendah dan nutrien tinggi. PC1 tidak dinyatakan sebagai intensitas upwelling terukur karena komponen ini juga memuat salinitas, oksigen terlarut, dan radiasi matahari, serta besarannya bergantung pada standardisasi dan konvensi tanda. Rata-rata bulanan skor PC1 bernilai −3,720 pada Januari 2024 dan +3,603 pada Juli 2024, sedangkan pada 2025 bernilai −2,855 pada Januari dan +4,174 pada September. Pola 2025 serupa dengan 2024 dengan korelasi profil bulanan 0,9662, yaitu negatif pada Januari–April dan positif pada Juni–Oktober, tetapi 2025 memiliki puncak lebih tinggi pada Agustus (+4,111) dan September (+4,174) dibandingkan 2024 (+3,551 dan +3,009) serta musim positif yang lebih lebar karena November 2025 masih bernilai +0,379. Skor PC1 latih memiliki mean 0,0000 dan simpangan baku 2,9780, sedangkan skor PC1 uji memiliki mean 0,5413 dan simpangan baku 2,8668.

**3.3 Probabilistic Principal Component Analysis**

| Besaran | $k_{\mathrm{opt}}=3$ | $k_{\mathrm{alt}}=1$ |
|:---|---:|---:|
| $\sigma^{2}$ | 0,176050 | 0,284699 |
| $\lambda_{j}$ yang dipertahankan | 8,868316; 0,951419; 0,595813 | 8,868316 |
| $\min\left(\lambda_{j}-\sigma^{2}\right)$ | +0,419763 | +8,583617 |
| Ukuran $W$ | 12 × 3 | 12 × 1 |
| Elemen off-diagonal $M$ terbesar | $2{,}21\times10^{-16}$ | 0,00 |
| $\mathrm{diag}\left(P\right)$ | 0,019852; 0,185040; 0,295479 | 0,032103 |

Seluruh eigenvalue yang dipertahankan bernilai lebih besar daripada $\sigma^{2}$ dan $\sigma^{2}>0$, sehingga akar pada $W$ bersifat real dan tidak ditemukan masalah numerik. Matriks $M$ bersifat diagonal hingga presisi mesin karena eigenvector bersifat ortogonal.

![Mean posterior komponen laten pertama pada data uji 2025 beserta pita ketidakpastian 95% (a), serta geometri PCA dan PPCA pada bidang SST dan klorofil-a terstandardisasi dengan $k=1$ (b).](figures_laporan/g5_ppca.png){width=14.6cm}

Untuk $k=3$ diperoleh $P_{11}=0{,}019852$ dan lebar pita 95% sebesar $\pm0{,}276156$, sedangkan untuk $k=1$ diperoleh $P_{11}=0{,}032103$ dan lebar pita sebesar $\pm0{,}351179$. Nilai $m_{1}$ pada $k=3$ berkisar antara −1,5945 dan +2,1250 dengan mean 0,1799 dan simpangan baku 0,9531, serta berlebar pita konstan sepanjang tahun karena $P$ tidak bergantung pada observasi.

Model dua fitur menghasilkan $\lambda=\left[1{,}853797;\ 0{,}146203\right]$ dan $\sigma^{2}=0{,}146203$, dengan $W=\left[-0{,}924012;\ +0{,}924012\right]$, panjang vektor 1,306750, dan kovarians marginal

$$C=WW^{\top}+\sigma^{2}I_{2}=\begin{bmatrix}1 & -0{,}853797\\ -0{,}853797 & 1\end{bmatrix}$$

Elips marginal 95% memiliki panjang sumbu 3,3326 dan 0,9359. Arah PCA dan $W$ berimpit karena keduanya diturunkan dari eigenvector pertama, sedangkan perbedaannya terletak pada panjang vektor.

Matriks $W$ berukuran $d\times k$ merupakan matriks loading yang memetakan komponen laten ke ruang fitur, sehingga kolom ke-$j$ menunjukkan arah dan kekuatan pengaruh faktor laten $z_{j}$ terhadap 12 variabel teramati. Vektor $z$ berukuran $k$ merupakan variabel laten tak teramati per hari yang merangkum kondisi oseanografis, dengan prior $\mathcal{N}\left(0,I_{k}\right)$ yang menetapkan skalanya. Parameter $\sigma^{2}$ merupakan variansi derau isotropik yang tidak dijelaskan oleh $k$ faktor dan bernilai sama untuk semua fitur. Nilai $\sigma^{2}$ bukan ukuran langsung kesalahan sensor karena parameter tersebut menyerap seluruh deviasi model, meliputi dinamika yang tidak tertangkap $k$ faktor, ketidaklinearan, heteroskedastisitas, kesalahan spesifikasi, dan variasi alami yang tidak relevan, sehingga tidak dapat diterjemahkan menjadi akurasi fisik SST, klorofil-a, atau arus.

Skor PCA merupakan proyeksi ortogonal $t=V_{k}^{\top}y$ yang memaksimalkan variansi dan meminimalkan galat kuadrat, sedangkan mean posterior PPCA merupakan estimasi Bayes di bawah prior $z\sim\mathcal{N}\left(0,I_{k}\right)$ dan derau $\sigma^{2}I_{d}$. Pada solusi analitis ini matriks $M$ bersifat diagonal sehingga

$$m_{j}\left(y\right)=\frac{\sqrt{\lambda_{j}-\sigma^{2}}}{\lambda_{j}}\,t_{j}=\sqrt{\frac{\lambda_{j}-\sigma^{2}}{\lambda_{j}^{2}}}\;t_{j}$$

Setiap skor PCA dikalikan faktor lebih kecil daripada satu, yaitu 0,332449 untuk $j=1$ pada $k=3$ dan 0,330365 pada $k=1$. Faktor tersebut merupakan efek shrinkage karena prior menekan nilai laten yang jauh dari nol, sehingga estimasi menjadi lebih stabil dengan sedikit bias menuju nol, dan pengaruhnya menguat ketika $\sigma^{2}$ relatif besar terhadap $\lambda_{j}$.

Kovarians posterior $P=\sigma^{2}\left(W^{\top}W+\sigma^{2}I\right)^{-1}$ hanya bergantung pada parameter model, sehingga $P_{11}$ dan lebar pita bernilai konstan untuk semua hari. Pita tersebut menyatakan ketidakpastian posterior komponen laten $z_{1}$ diberikan observasi $y$, bukan interval prediksi SST maupun ketidakpastian parameter populasi, karena interval prediksi menuntut penambahan variansi derau $\sigma^{2}$ dan ketidakpastian parameter yang mengecil seiring bertambahnya $N$.

Nilai $m_{1}\left(y\right)$ bernilai negatif pada awal tahun dan positif pada Juli–September, sama seperti PC1. Korelasi antara PC1 dan $m_{1}$ pada data uji bernilai 1,000000000000 untuk kedua nilai $k$, dengan kemiringan regresi 0,33244924 pada $k=3$ dan 0,33036500 pada $k=1$ serta intersep nol hingga orde $10^{-15}$. Kesamaan tersebut merupakan konsekuensi aljabar karena $W=V_{k}\left(\Lambda_{k}-\sigma^{2}I\right)^{1/2}$ dan $V_{k}^{\top}V_{k}=I$ menghasilkan $M=\Lambda_{k}$, sehingga $m_{1}\left(y\right)=\sqrt{\left(\lambda_{1}-\sigma^{2}\right)/\lambda_{1}^{2}}\;\mathrm{PC1}$. Dengan demikian $m_{1}$ identik dengan PC1 hingga faktor skala positif dan tanda, sehingga mewarisi interpretasi PC1 sebagai indeks pola upwelling, tetapi tetap bukan pengukuran intensitas upwelling secara langsung.

Asumsi $\sigma^{2}I_{d}$ menyatakan bahwa semua variabel memiliki varians sisa yang sama dan tidak saling berkorelasi setelah komponen laten diperhitungkan. Pada data oseanografi asumsi tersebut jarang realistis karena skala galat SST satelit, produk klorofil-a, dan arus tidak sama, sisa variasi berkorelasi melalui front, eddy, dan autokorelasi harian, dan beberapa variabel berasal dari proses yang sama. Konsekuensinya, $\sigma^{2}$ menyerap misfit terstruktur, pita posterior berpotensi terlalu optimistis atau terlalu lebar secara seragam, dan faktor laten dapat terdistorsi oleh fitur berderau besar.

**3.4 Evaluasi dan Perbandingan Metode**

![Nilai aktual dan rekonstruksi PCA serta PPCA pada data uji 2025 untuk SST dan klorofil-a (a), serta RMSE rekonstruksi skala baku pada kedua nilai $k$ (b).](figures_laporan/g6_evaluasi.png){width=14.6cm}

Kedua metode menangkap siklus musiman dengan baik, tetapi keduanya menghaluskan puncak dan lembah harian sehingga fluktuasi skala pendek tidak tertangkap. Rekonstruksi PCA dan PPCA hampir berimpit, dengan PPCA sedikit lebih halus akibat shrinkage pada nilai ekstrem.

| $k$ | RMSE baku PCA | RMSE baku PPCA | RMSE SST PCA (°C) | RMSE SST PPCA (°C) | RMSE klorofil PCA (mg/m³) | RMSE klorofil PPCA (mg/m³) |
|:---|---:|---:|---:|---:|---:|---:|
| 3 | 0,355207 | 0,366506 | 0,252858 | 0,253700 | 0,138361 | 0,141400 |
| 1 | 0,521394 | 0,522094 | 0,256021 | 0,258198 | 0,173023 | 0,173311 |

PCA menghasilkan RMSE lebih kecil pada kedua nilai $k$, yaitu 0,355207 berbanding 0,366506 pada $k=3$ dan 0,521394 berbanding 0,522094 pada $k=1$. Galat yang lebih kecil tidak otomatis berarti model lebih unggul untuk semua tujuan karena PCA dioptimalkan tepat untuk meminimalkan galat rekonstruksi kuadrat sesuai sifat Eckart–Young, sehingga keunggulan tersebut bersifat konstruktif. PPCA mengoptimalkan likelihood marginal dan menghasilkan distribusi posterior, sehingga mengorbankan sebagian kecocokan rekonstruksi melalui shrinkage untuk memperoleh estimasi laten yang lebih stabil, ketidakpastian eksplisit, dan penanganan data hilang secara probabilistik. Korelasi nilai aktual dan rekonstruksi pada $k=3$ bernilai 0,967647 untuk SST dan 0,916051 untuk klorofil-a pada PCA, serta 0,967646 dan 0,912634 pada PPCA.

Perubahan dari $k=1$ ke $k=3$ menurunkan RMSE PCA sebesar 31,9% dan RMSE PPCA sebesar 29,8%, dengan manfaat marginal yang mengecil karena PC2 dan PC3 bersama hanya menambah 12,893 poin persentase variansi, sementara jumlah parameter loading bertambah sebesar $12k$ dan risiko overfitting pada data uji meningkat. Nilai $k=3$ merupakan kompromi sesuai ambang 85%, sedangkan $k=1$ lebih sederhana dengan 73,9026% variansi tetapi menyisakan galat lebih besar terutama pada klorofil-a (0,4932 berbanding 0,3944 satuan baku) dan radiasi matahari (0,9208 berbanding 0,2318 satuan baku).

Korelasi PC1 dengan $m_{1}$ pada data uji bernilai 1,000000000000 untuk kedua nilai $k$ karena $m_{1}$ identik dengan PC1 hingga faktor skala positif 0,332449 pada $k=3$ dan 0,330365 pada $k=1$, sehingga pembalikan tanda eigenvector hanya mengubah korelasi menjadi −1 tanpa mengubah makna substantif.

PPCA menyediakan kerangka probabilistik dengan likelihood yang dapat dipakai untuk memilih $k$, distribusi posterior laten sebagai ukuran ketidakpastian per observasi, pemisahan variansi laten dari derau, dan model generatif untuk simulasi data baru. Kedua metode memiliki keterbatasan bersama karena memodelkan setiap hari secara independen tanpa struktur waktu, autokorelasi, lag, maupun transisi, sehingga kemulusan skor laten muncul karena fitur masukan berkorelasi musiman dan bukan karena model mempelajari dinamika. Keduanya juga bersifat linear dan Gaussian sehingga tidak menangkap ketidaklinearan, rezim ekstrem, atau interaksi musiman yang kompleks, dan model state-space atau dynamic factor model bersifat lebih sesuai untuk tujuan peramalan.

**4. Kesimpulan**

Tiga komponen utama menjelaskan 86,7962% variansi data latih, dengan PC1 menjelaskan 73,9026% dan PC1 bersama PC2 menjelaskan 81,8311%. Loading PC1 membentuk pola koheren berupa SST, termoklin, dan anomali tinggi muka laut yang negatif berpasangan dengan angin, nitrat, fosfat, dan klorofil yang positif. Solusi maximum likelihood PPCA menghasilkan $\sigma^{2}=0{,}176050$ pada $k=3$ dan $0{,}284699$ pada $k=1$ dengan seluruh eigenvalue yang dipertahankan lebih besar daripada $\sigma^{2}$, sedangkan mean posterior laten pertama identik dengan skor PC1 hingga faktor skala 0,332449 dan 0,330365. PCA menghasilkan galat rekonstruksi lebih kecil karena dioptimalkan untuk kriteria tersebut, sedangkan PPCA memberikan representasi probabilistik dengan ketidakpastian eksplisit.

Data 2024–2025 mendukung adanya pola yang konsisten dengan upwelling, yaitu pendinginan SST, penguatan angin sepanjang pantai, pendangkalan termoklin, peningkatan nitrat dan fosfat, serta kenaikan klorofil-a dengan lag sekitar lima hari, dan pola tersebut berulang pada 2025 dengan korelasi profil bulanan PC1 sebesar 0,9662. Kesimpulan tersebut memiliki batas karena data merupakan simulasi, PC1 dan $m_{1}$ hanya indeks statistik multivariat dan bukan ukuran upwelling terukur, korelasi dan lag tidak membuktikan kausalitas, serta asumsi linear, Gaussian, berderau isotropik, dan independen secara temporal membatasi generalisasi. Validasi independen dibutuhkan melalui data satelit, mooring, dan coastal upwelling index, sehingga hasil analisis dibaca sebagai bukti eksploratif.

**Lampiran A. Spektrum Eigenvalue dan Matriks Korelasi**

![Matriks korelasi Pearson 12 fitur pada data latih 2024 dengan anotasi koefisien.](figures_laporan/gA1_korelasi.png){width=11.5cm}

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

**Lampiran B. Koefisien Eigenvector Seluruh Komponen**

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

**Lampiran C. RMSE per Fitur pada Skala Baku**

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

**Lampiran D. Variansi Residual per Fitur pada $k=3$**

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
