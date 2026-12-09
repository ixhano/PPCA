# Hasil Analisis — Identifikasi Pola Dinamika Upwelling dengan PCA dan PPCA

**Nama:** Ihsan Muhammad Akbar · **NIM:** M0503261058
**Mata Kuliah:** Pengenalan Pola — IPB University
**Dataset:** `upwelling_daily.csv` (731 observasi harian, 1 Januari 2024 – 31 Desember 2025; 12 fitur numerik)
**Folder luaran:** `D:\_Kuliah S2\Pengenalan Pola\PPCA` — notebook dan seluruh hasil berada di folder ini
**Notebook:** `PPCA/notebook.ipynb` (sudah dieksekusi penuh, 25 sel kode, 0 error)
**Gambar:** `PPCA/outputs/figures/` (12 PNG, 300 DPI)

> Seluruh angka di bawah ini diambil langsung dari output eksekusi `notebook.ipynb`. Data merupakan **simulasi**, bukan observasi satelit/sensor nyata, dan tidak tersedia label intensitas upwelling.

---

## Ringkasan Eksekutif

| Aspek | Hasil |
|---|---|
| Data latih / uji | 366 hari (2024) / 365 hari (2025), tanpa missing value dan duplikasi |
| Standardisasi | mean & std (`ddof=0`) **hanya** dari 2024 |
| Kovarians | $S=Y^\top Y/N$, pembagi $N=366$; $\mathrm{tr}(S)=12{,}0000000000$ |
| $k_{opt}$ (≥85%) | **3** (kumulatif 86,796%) |
| $k_{alt}$ | **1** (kumulatif 73,903%) |
| PC1 / PC1+PC2 | **73,903%** / **81,831%** |
| $\sigma^2$ PPCA ($k$=3 / $k$=1) | 0,176050 / 0,284699 (keduanya > 0, stabil) |
| $r(\text{PC1}, m_1)$ uji 2025 | **1,000000** pada kedua $k$ |
| RMSE baku terbaik | PCA $k$=3: **0,355207**; PPCA $k$=3: 0,366506 |
| Bulan puncak upwelling | Juli 2024; Agustus–September 2025 |
| Lag respons klorofil | **5 hari** ($r=0{,}9127$) |

---

# BAGIAN A — Eksplorasi dan Praproses Data

## A.0 Struktur dan kualitas data

| Pemeriksaan | Hasil |
|---|---|
| Dimensi | 731 baris × 13 kolom (12 fitur + `date`) |
| Tipe `date` | `datetime64`; 731 nilai unik |
| Rentang tanggal | 2024-01-01 s/d 2025-12-31 |
| Tanggal monoton naik | **True** |
| Selisih antarbaris = 1 hari | **True** (frekuensi harian penuh) |
| Duplikasi baris | **0** |
| Duplikasi tanggal | **0** |
| Total nilai hilang | **0** |
| Baris 2024 / 2025 | **366 / 365** |

Statistik deskriptif data mentah (12 fitur, gabungan 2024–2025):

| Fitur | Satuan | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|---|
| `sst_c` | °C | 27,7412 | 1,0227 | 25,3172 | 27,8187 | 29,9737 |
| `chlorophyll_mg_m3` | mg/m³ | 0,7917 | 0,3491 | 0,0721 | 0,7732 | 1,5940 |
| `wind_alongshore_m_s` | m/s | 5,2638 | 2,0903 | 0,4235 | 5,1067 | 10,4451 |
| `current_offshore_m_s` | m/s | 0,1637 | 0,0916 | −0,0427 | 0,1587 | 0,3999 |
| `salinity_psu` | PSU | 33,8314 | 0,3271 | 33,0644 | 33,8173 | 34,6628 |
| `sea_level_anomaly_m` | m | −0,0239 | 0,0800 | −0,2262 | −0,0201 | 0,1465 |
| `nitrate_umol_l` | µmol/L | 3,6135 | 1,8511 | 0,0100 | 3,4743 | 7,8186 |
| `phosphate_umol_l` | µmol/L | 0,4251 | 0,1890 | 0,0100 | 0,4141 | 0,8720 |
| `dissolved_oxygen_mg_l` | mg/L | 6,2284 | 0,2319 | 5,5884 | 6,2265 | 6,9873 |
| `mixed_layer_depth_m` | m | 18,4895 | 3,1488 | 10,6194 | 18,5058 | 28,4054 |
| `thermocline_depth_m` | m | 63,1148 | 13,8951 | 31,0848 | 63,5638 | 98,6570 |
| `solar_radiation_w_m2` | W/m² | 202,1738 | 21,2832 | 120,9828 | 201,4772 | 268,9581 |

**Catatan penting:** rentang satuan sangat lebar—radiasi 120,98–268,96 W/m² vs arus −0,0427–0,3999 m/s. Rasio orde besaran mencapai ~10³, sehingga kovarians mentah akan didominasi fitur bersatuan besar.

## A.1 Parameter standardisasi (hanya dari latih 2024)

| Fitur | Mean latih | Std latih (`ddof=0`) | Min latih | Max latih |
|---|---|---|---|---|
| `sst_c` | 27,8286 | 1,0351 | 25,3892 | 29,9737 |
| `chlorophyll_mg_m3` | 0,7646 | 0,3509 | 0,0721 | 1,5940 |
| `wind_alongshore_m_s` | 5,0804 | 2,1363 | 0,4235 | 10,4451 |
| `current_offshore_m_s` | 0,1572 | 0,0922 | −0,0427 | 0,3468 |
| `salinity_psu` | 33,7858 | 0,3297 | 33,0644 | 34,6398 |
| `sea_level_anomaly_m` | −0,0152 | 0,0805 | −0,1935 | 0,1465 |
| `nitrate_umol_l` | 3,4577 | 1,8660 | 0,0702 | 7,8186 |
| `phosphate_umol_l` | 0,4093 | 0,1940 | 0,0100 | 0,8720 |
| `dissolved_oxygen_mg_l` | 6,2510 | 0,2370 | 5,6363 | 6,9873 |
| `mixed_layer_depth_m` | 18,6702 | 3,1712 | 10,8642 | 27,2561 |
| `thermocline_depth_m` | 64,4290 | 14,2128 | 31,0848 | 98,6570 |
| `solar_radiation_w_m2` | 203,9457 | 20,3890 | 154,3386 | 268,9581 |

Verifikasi ruang baku:

- $\max|\bar y_{\text{latih}}| = 2{,}11\times10^{-14}$ (≈0 secara numerik)
- $\max|\mathrm{std}_{\text{latih}}-1| = 1{,}11\times10^{-16}$
- Data uji 2025: mean bergeser antara −0,2148 (`sea_level_anomaly_m`) hingga +0,2766 (`salinity_psu`); std antara 0,9394 (`phosphate_umol_l`) hingga 1,0777 (`solar_radiation_w_m2`). Pergeseran ini **tidak dikoreksi**, karena parameter latih dipakai apa adanya—bukti tidak ada kebocoran data.

**Interpretasi.** Standardisasi tepat secara numerik. Perbedaan mean/std pada 2025 menunjukkan perbedaan rezim antar-tahun, bukan kesalahan praproses.

## A.2 Deret waktu (Gambar `fig_A1_timeseries.png`)

Empat panel vertikal dengan sumbu waktu identik 2024–2025 (garis putus-putus = batas tahun, area jingga = Juli–September):

- **SST** turun dari ~29 °C (Januari) ke ~26,5 °C (Juli–Agustus) lalu naik kembali.
- **Klorofil-a** naik dari ~0,3 mg/m³ ke puncak ~1,2–1,4 mg/m³ dengan puncak sedikit setelah SST minimum.
- **Angin sepanjang pantai** menguat dari ~2,5 m/s ke ~7,7–8,1 m/s pada pertengahan tahun.
- **Nitrat** meningkat dari ~1,2 µmol/L ke ~5,7–6,1 µmol/L.

Keempat panel bergerak sinkron: SST minimum bertepatan dengan angin maksimum dan nitrat maksimum, sedangkan klorofil memuncak belakangan.

## A.3 Heatmap korelasi 12 fitur latih 2024 (Gambar `fig_A2_corr_heatmap.png`)

**Lima pasangan negatif terkuat:**

| Pasangan | $r$ |
|---|---|
| `sst_c` – `nitrate_umol_l` | **−0,9325** |
| `sst_c` – `wind_alongshore_m_s` | −0,9279 |
| `wind_alongshore_m_s` – `thermocline_depth_m` | −0,9228 |
| `nitrate_umol_l` – `thermocline_depth_m` | −0,9186 |
| `sst_c` – `phosphate_umol_l` | −0,9109 |

**Lima pasangan positif terkuat:**

| Pasangan | $r$ |
|---|---|
| `sst_c` – `thermocline_depth_m` | **+0,9330** |
| `wind_alongshore_m_s` – `nitrate_umol_l` | +0,9256 |
| `nitrate_umol_l` – `phosphate_umol_l` | +0,9089 |
| `sea_level_anomaly_m` – `thermocline_depth_m` | +0,9047 |
| `wind_alongshore_m_s` – `phosphate_umol_l` | +0,9016 |

## A.4 Scatter SST vs klorofil-a (Gambar `fig_A3_sst_chl_scatter.png`)

- $r(\text{SST}, \text{klorofil})$ **2024 = −0,8538**; **2025 = −0,8303**.
- Titik membentuk lintasan musiman: bulan pertengahan tahun (Juni–September) berada di kuadran SST rendah–klorofil tinggi; awal/akhir tahun di SST tinggi–klorofil rendah.
- Hubungan negatif ini konsisten di kedua tahun (selisih $|r|$ hanya 0,0235), menandakan pola yang stabil.

## A.5 Korelasi lag angin → klorofil (Gambar `fig_A4_lag_correlation.png`)

| Lag ℓ (hari) | $r$ | $n$ pasangan |
|---|---|---|
| 0 | 0,8305 | 366 |
| 1 | 0,8456 | 365 |
| 2 | 0,8651 | 364 |
| 3 | 0,8879 | 363 |
| 4 | 0,8980 | 362 |
| **5** | **0,9127** | 361 |
| 6 | 0,8943 | 360 |
| 7 | 0,8834 | 359 |
| 8 | 0,8690 | 358 |
| 9 | 0,8445 | 357 |
| 10 | 0,8340 | 356 |
| 11 | 0,8197 | 355 |
| 12 | 0,8077 | 354 |
| 13 | 0,7928 | 353 |
| 14 | 0,7739 | 352 |

Korelasi naik monoton dari lag 0 ke lag 5, memuncak di **ℓ = 5 (r = 0,9127)**, lalu turun. Kenaikan dari lag 0 (+0,0822) menunjukkan jeda respons nyata, bukan artefak.

## A.6 Rata-rata bulanan pendukung

**2024 (latih)**

| Bulan | SST (°C) | Klorofil (mg/m³) | Angin (m/s) | Nitrat (µmol/L) |
|---|---|---|---|---|
| 1 | 29,142 | 0,363 | 2,588 | 1,236 |
| 2 | 28,684 | 0,494 | 3,366 | 2,123 |
| 3 | 29,043 | 0,373 | 2,814 | 1,449 |
| 4 | 28,628 | 0,421 | 3,541 | 1,893 |
| 5 | 27,667 | 0,771 | 5,385 | 3,761 |
| 6 | 27,096 | 1,032 | 6,733 | 4,907 |
| **7** | **26,549** | 1,169 | **7,663** | **5,701** |
| 8 | 26,637 | 1,075 | 7,557 | 5,690 |
| 9 | 26,836 | **1,177** | 7,059 | 5,145 |
| 10 | 27,005 | 1,026 | 6,602 | 4,714 |
| 11 | 28,051 | 0,781 | 4,492 | 2,991 |
| 12 | 28,637 | 0,487 | 3,102 | 1,831 |

**2025 (uji)**

| Bulan | SST (°C) | Klorofil (mg/m³) | Angin (m/s) | Nitrat (µmol/L) |
|---|---|---|---|---|
| 1 | 28,854 | 0,467 | 3,254 | 1,642 |
| 2 | 28,731 | 0,375 | 3,064 | 1,706 |
| 3 | 28,568 | 0,509 | 3,506 | 2,025 |
| 4 | 28,597 | 0,524 | 3,892 | 2,122 |
| 5 | 27,635 | 0,756 | 5,234 | 3,840 |
| 6 | 26,833 | 1,159 | 7,167 | 5,247 |
| 7 | 26,460 | 1,151 | 7,591 | 5,796 |
| **8** | **26,454** | 1,234 | **8,143** | 6,019 |
| 9 | 26,478 | **1,249** | 7,992 | **6,055** |
| 10 | 27,379 | 0,962 | 5,809 | 4,183 |
| 11 | 27,686 | 0,790 | 5,242 | 3,682 |
| 12 | 28,239 | 0,622 | 4,330 | 2,785 |

Ekstrem tahunan:

- **2024:** SST min bulan 7 (26,549 °C); klorofil maks bulan 9 (1,177 mg/m³); angin maks bulan 7 (7,663 m/s); nitrat maks bulan 7 (5,701 µmol/L).
- **2025:** SST min bulan 8 (26,454 °C); klorofil maks bulan 9 (1,249 mg/m³); angin maks bulan 8 (8,143 m/s); nitrat maks bulan 9 (6,055 µmol/L).

---

# BAGIAN B — PCA: Geometri dan Reduksi Dimensi

## B.1 Kovarians dan dekomposisi eigen

- $S=(Y^\top Y)/N$ dengan $N=366$, $d=12$; $\max|S-S^\top|=0$, $\mathrm{tr}(S)=12{,}0000000000$.
- Ortogonalitas: $\max|U^\top U-I|=6{,}66\times10^{-16}$.
- Rekonstruksi kovarians: $\max|U\Lambda U^\top-S|=1{,}89\times10^{-15}$.

**Spektrum eigenvalue dan variansi kumulatif:**

| Komponen | Eigenvalue | Proporsi (%) | Kumulatif (%) |
|---|---|---|---|
| PC1 | 8,868316 | 73,902630 | 73,902630 |
| PC2 | 0,951419 | 7,928488 | 81,831118 |
| PC3 | 0,595813 | 4,965109 | **86,796227** |
| PC4 | 0,502738 | 4,189484 | 90,985711 |
| PC5 | 0,329739 | 2,747827 | 93,733538 |
| PC6 | 0,193730 | 1,614413 | 95,347950 |
| PC7 | 0,138370 | 1,153083 | 96,501033 |
| PC8 | 0,116187 | 0,968229 | 97,469262 |
| PC9 | 0,093422 | 0,778514 | 98,247776 |
| PC10 | 0,077587 | 0,646554 | 98,894330 |
| PC11 | 0,072474 | 0,603951 | 99,498281 |
| PC12 | 0,060206 | 0,501719 | 100,000000 |
| **Total** | **12,000000** | 100 | — |

Pemilihan dimensi: **$k_{opt}=3$** (pertama kali ≥85%), **$k_{alt}=1$**.

## B.2 Loading PC1 dan PC2 (Gambar `fig_B2_loadings_pc1_pc2.png`)

| Fitur | PC1 | PC2 | PC3 |
|---|---|---|---|
| `sst_c` | **−0,3250** | −0,0095 | −0,0597 |
| `chlorophyll_mg_m3` | +0,2957 | +0,1758 | +0,2526 |
| `wind_alongshore_m_s` | +0,3215 | +0,0024 | +0,0343 |
| `current_offshore_m_s` | +0,3111 | +0,0372 | +0,0778 |
| `salinity_psu` | +0,2665 | −0,3117 | +0,2235 |
| `sea_level_anomaly_m` | −0,3154 | +0,0705 | −0,1177 |
| `nitrate_umol_l` | **+0,3223** | +0,0500 | +0,0324 |
| `phosphate_umol_l` | +0,3157 | +0,0072 | +0,0464 |
| `dissolved_oxygen_mg_l` | −0,1945 | +0,5831 | +0,7350 |
| `mixed_layer_depth_m` | −0,2457 | −0,0757 | +0,1535 |
| `thermocline_depth_m` | **−0,3223** | +0,0358 | −0,0738 |
| `solar_radiation_w_m2` | +0,1752 | **+0,7183** | −0,5377 |

Urutan $|$loading$|$ PC1: SST (0,3250) > termoklin (0,3223) ≈ nitrat (0,3223) > angin (0,3215) > fosfat (0,3157) > SLA (0,3154).
PC2 didominasi radiasi matahari (0,7183) dan oksigen terlarut (0,5831), disusul salinitas (0,3117).

## B.3 Skor PC1–PC2 (Gambar `fig_B3_pc1_pc2_scatter.png`)

- Skor latih: (366, 3); skor uji: (365, 3).
- Lintasan musiman jelas pada kedua tahun: awal tahun di PC1 negatif, pertengahan tahun di PC1 positif, lalu kembali.
- Awan 2025 menempati wilayah yang hampir sama dengan 2024; pusatnya sedikit bergeser (mean PC1 uji +0,5413 vs 0,0000 pada latih).

## B.4 Skor PC1 terhadap waktu (Gambar `fig_B4_pc1_timeseries.png`)

Rata-rata bulanan skor PC1:

| Bulan | 2024 | 2025 |
|---|---|---|
| 1 | −3,720 | −2,855 |
| 2 | −2,431 | −2,803 |
| 3 | −3,566 | −2,272 |
| 4 | −2,355 | −2,030 |
| 5 | +0,463 | +0,260 |
| 6 | +2,271 | +3,085 |
| 7 | +3,603 | +3,955 |
| 8 | +3,551 | +4,111 |
| 9 | +3,009 | +4,174 |
| 10 | +2,303 | +1,346 |
| 11 | −0,630 | +0,379 |
| 12 | −2,580 | −1,067 |

- Korelasi profil bulanan PC1 2024 vs 2025: **0,9662**.
- PC1 latih: mean 0,0000, std 2,9780 (sesuai skala baku 12 dimensi).
- PC1 uji: mean +0,5413, std 2,8668.

## B.5 Variansi residual dan galat rekonstruksi

| $k$ | Kumulatif (%) | Variansi residual | Residual (%) | RMSE latih (baku) |
|---|---|---|---|---|
| 1 | 73,9026 | 3,1317 | 26,0974 | 0,5109 |
| 2 | 81,8311 | 2,1803 | 18,1689 | 0,4262 |
| 3 | 86,7962 | 1,5845 | 13,2038 | 0,3634 |

Variansi residual per fitur pada $k=3$ (total 1,5845):

| Fitur | Residual | Pangsa residual |
|---|---|---|
| `mixed_layer_depth_m` | 0,4451 | 28,1% |
| `salinity_psu` | 0,2480 | 15,7% |
| `chlorophyll_mg_m3` | 0,1569 | 9,9% |
| `current_offshore_m_s` | 0,1369 | 8,6% |
| `phosphate_umol_l` | 0,1148 | 7,2% |
| `sea_level_anomaly_m` | 0,1049 | 6,6% |
| `wind_alongshore_m_s` | 0,0825 | 5,2% |
| `nitrate_umol_l` | 0,0760 | 4,8% |
| `thermocline_depth_m` | 0,0744 | 4,7% |
| `solar_radiation_w_m2` | 0,0647 | 4,1% |
| `sst_c` | 0,0610 | 3,9% |
| `dissolved_oxygen_mg_l` | 0,0192 | 1,2% |

---

## Jawaban Analisis Bagian B

### B.1 Berapa komponen untuk ambang 85%? Berapa variansi PC1 dan PC1+PC2?

Ambang 85% memerlukan **3 komponen** (kumulatif **86,796%**); dengan 2 komponen hanya **81,831%** sehingga belum memenuhi. PC1 mempertahankan **73,903%**, PC1+PC2 **81,831%**. Lonjakan eigenvalue sangat tajam: $\lambda_1=8{,}8683$ vs $\lambda_2=0{,}9514$ (rasio 9,3×), menandakan satu mode dominan.

### B.2 Fitur dengan koefisien absolut terbesar pada PC1 dan PC2; makna tanda; ambiguitas tanda

**PC1:** `sst_c` **−0,3250**, `thermocline_depth_m` **−0,3223**, `nitrate_umol_l` **+0,3223**, `wind_alongshore_m_s` **+0,3215**, `phosphate_umol_l` +0,3157, `sea_level_anomaly_m` −0,3154.

Makna tanda relatif: SST, kedalaman termoklin, dan anomali tinggi muka laut bergerak **berlawanan** dengan angin, nitrat, fosfat, salinitas, dan klorofil. Satu skor PC1 tinggi berarti permukaan mendingin, termoklin dangkal, muka laut turun, angin menguat, dan nutrien naik—satu mode fisik yang koheren.

**PC2:** `solar_radiation_w_m2` **+0,7183**, `dissolved_oxygen_mg_l` **+0,5831**, `salinity_psu` −0,3117, `chlorophyll_mg_m3` +0,1758. PC2 memisahkan kondisi radiasi/oksigen tinggi dari salinitas tinggi—lebih terkait musim radiasi dan kimia air, bukan inti upwelling.

**Ambiguitas tanda:** $Sv=\lambda v$ juga dipenuhi $S(-v)=\lambda(-v)$. Mengganti $v\to-v$ membalik tanda skor tetapi tidak mengubah rekonstruksi $TV^\top$ maupun eigenvalue. Karena itu tanda hanya bermakna setelah konvensi dipilih; di sini dipilih SST negatif agar skor PC1 positif = kondisi mirip upwelling.

### B.3 Apakah PC1 berasosiasi dengan SST rendah dan nutrien tinggi? Apakah pola 2025 serupa 2024?

Ya. Loading PC1 negatif untuk SST dan positif untuk nitrat/fosfat, sehingga skor PC1 tinggi berarti **SST rendah dan nutrien tinggi**—konsisten dengan upwelling. Namun PC1 **bukan** intensitas upwelling terukur: ia memuat juga salinitas, oksigen, dan radiasi, dan besarannya bergantung pada standardisasi serta konvensi tanda.

Pola 2025 **serupa** dengan 2024: korelasi profil bulanan PC1 = **0,9662**; keduanya negatif Januari–April dan positif Juni–Oktober. Perbedaannya, 2025 memiliki puncak lebih tinggi (Agustus +4,111; September +4,174 vs 2024 +3,551 dan +3,009) dan musim positif yang lebih lebar (November masih +0,379 vs −0,630 pada 2024).

### B.4 Informasi yang hilang jika hanya PC1; kaitannya dengan variansi residual dan galat rekonstruksi

Dengan PC1 saja, variansi residual **3,1317** dari 12 (**26,10%**) tidak terwakili, dan RMSE rekonstruksi latih **0,5109** satuan baku. Informasi yang hilang adalah variasi ortogonal terhadap mode upwelling:

- **PC2** (7,93%): radiasi matahari dan oksigen terlarut—musim radiasi dan kimia air.
- **PC3** (4,97%): oksigen terlarut, salinitas, dan klorofil—variasi sekunder yang tidak sefase dengan PC1.

Pada $k=3$ residual masih 1,5845 (13,20%) dan terkonsentrasi pada `mixed_layer_depth_m` (0,4451), `salinity_psu` (0,2480), dan `chlorophyll_mg_m3` (0,1569). Artinya PC1 memaksa setiap fitur mengikuti satu skala tunggal: fitur dengan loading kecil (radiasi 0,175; oksigen −0,195) direkonstruksi hampir sebagai rata-rata, sehingga anomali non-musiman pada fitur tersebut hilang. Untuk ringkasan pola dominan PC1 memadai; untuk rekonstruksi sinyal individual atau deteksi anomali, PC1 saja terlalu kasar.

---

# BAGIAN C — PPCA: Model Generatif dan Inferensi Laten

Model: $y=Wz+\mu+\epsilon$, $z\sim\mathcal N(0,I_k)$, $\epsilon\sim\mathcal N(0,\sigma^2 I_d)$, $C=WW^\top+\sigma^2I_d$.

Solusi ML analitis dengan $R=I_k$: $\sigma^2=\frac{1}{d-k}\sum_{j>k}\lambda_j$, $W=V_k(\Lambda_k-\sigma^2I_k)^{1/2}$, $M=W^\top W+\sigma^2 I_k$, $m(y)=M^{-1}W^\top(y-\mu)$, $P=\sigma^2M^{-1}$. Semua penyelesaian memakai `np.linalg.solve`.

## C.1 Estimasi parameter dan pengecekan stabilitas numerik

| Besaran | $k_{opt}=3$ | $k_{alt}=1$ |
|---|---|---|
| $\sigma^2$ | **0,1760503100** | **0,2846985842** |
| Cek $\sigma^2>0$ | ✔ | ✔ |
| $\lambda_j$ dipertahankan | 8,868316; 0,951419; 0,595813 | 8,868316 |
| $\min(\lambda_j-\sigma^2)$ | **+0,4197627418** | **+8,5836169891** |
| Cek $\lambda_j>\sigma^2$ | ✔ semua | ✔ |
| Shape $W$ | (12, 3) | (12, 1) |
| Galat cek $M=W^\top W+\sigma^2I$ (maks) | 0,00×10⁰ | 0,00×10⁰ |
| Elemen off-diagonal $M$ (maks absolut) | 2,21×10⁻¹⁶ | 0,00×10⁰ |
| $\mathrm{diag}(P)$ | 0,019852; 0,185040; 0,295479 | 0,032103 |
| $\sqrt{\mathrm{diag}(P)}$ | 0,140896; 0,430163; 0,543580 | 0,179173 |

$M$ diagonal hingga presisi mesin karena eigenvector ortogonal. Tidak ada masalah numerik: semua $\lambda_j-\sigma^2$ positif sehingga akar real, dan $M$ well-conditioned ($\lambda_j \ge 0{,}5958 \gg 0$).

## C.2 Posterior laten pada data uji 2025

| $k$ | Shape $m$ | $P_{11}$ | Lebar pita 95% ($\pm$) | $m_1$ mean | $m_1$ std | $m_1$ min | $m_1$ max |
|---|---|---|---|---|---|---|---|
| 3 | (365, 3) | 0,019852 | **±0,276156** | 0,1799 | 0,9531 | −1,5945 | 2,1250 |
| 1 | (365, 1) | 0,032103 | ±0,351179 | 0,1788 | 0,9471 | −1,5846 | 2,1116 |

Mean data latih baku: $\max|\mu|=2{,}11\times10^{-14}\approx 0$.

## C.3 $m_1(y)$ dan pita 95% pada 2025 (Gambar `fig_C1_ppca_posterior_2025.png`)

- $P_{11}=0{,}01985161$; $\sigma=\sqrt{P_{11}}=0{,}14089573$; lebar pita total $=2\times1{,}96\sqrt{P_{11}}=0{,}55231126$.
- Pita **konstan sepanjang tahun** (garis lurus paralel), sementara $m_1$ berayun dari −1,5945 ke +2,1250.
- Pola: negatif Januari–April, naik Mei, puncak Agustus–September, turun kembali November–Desember. Korelasi $m_1$ dengan waktu (tren linear) = 0,4867—bukan tren monoton, melainkan siklus.

## C.4 Geometri PCA vs PPCA bidang SST–klorofil-a (Gambar `fig_C2_geometry_2d.png`)

Model dua fitur ($d=2$, $k=1$):

- $\lambda = [1{,}853797,\;0{,}146203]$; $\sigma^2=0{,}146203$.
- $W=[-0{,}924012,\;+0{,}924012]$, $\|W\|=1{,}306750$.
- $C=WW^\top+\sigma^2I_2=\begin{bmatrix}1&-0{,}853797\\-0{,}853797&1\end{bmatrix}$.
- $r(\text{SST},\text{klorofil})=-0{,}853797$.
- Elips marginal 95%: eigenvalue $C$ = 1,853797 dan 0,146203; panjang sumbu = 3,3326 dan 0,9359 (faktor $\sqrt{\chi^2_{0,95}(2)}=\sqrt{5{,}991}$).

Gambar memuat: titik latih baku, garis utama PCA $v_1$, sumbu laten $W$ (berimpit tetapi lebih pendek), lingkaran noise kondisional berjari-jari $\sigma=0{,}3824$ di sekitar $Wz$, dan elips marginal 95%.

---

## Jawaban Analisis Bagian C

### C.1 Arti $W$, $z$, $\sigma^2$; apakah $\sigma^2$ ukuran langsung kesalahan sensor?

- **$W$ (12×$k$)** adalah matriks loading: kolom ke-$j$ memberi arah dan kekuatan pengaruh faktor laten $z_j$ pada 12 variabel. Ia analog probabilistik dari $V_k\sqrt{\Lambda_k}$, tetapi diskalakan $\sqrt{\lambda_j-\sigma^2}$ sehingga lebih pendek dari arah PCA murni.
- **$z$ ($k$ dimensi)** adalah variabel laten tak teramati per hari—ringkasan kondisi oseanografis yang menghasilkan pola antarvariabel. Prior $z\sim\mathcal N(0,I_k)$ menetapkan skalanya.
- **$\sigma^2$** adalah varians noise isotropik yang tidak dijelaskan $k$ faktor, sama untuk semua fitur.

$\sigma^2$ **bukan** ukuran langsung kesalahan sensor. Ia menyerap seluruh deviasi model: dinamika yang tidak tertangkap $k$ faktor, nonlinieritas, heteroskedastisitas, kesalahan spesifikasi, dan variasi alami yang tidak relevan. Karena dipaksakan identik untuk 12 fitur dengan satuan berbeda (setelah standardisasi), $\sigma^2=0{,}176$ tidak dapat diterjemahkan menjadi akurasi fisik SST, klorofil, atau arus. Ia adalah parameter **misfit model**, bukan spesifikasi instrumen.

### C.2 Perbedaan skor PCA dan mean posterior PPCA; peran prior dan shrinkage

Skor PCA adalah proyeksi ortogonal $t=V_k^\top y$ yang memaksimalkan variansi dan meminimalkan galat kuadrat. Mean posterior PPCA adalah estimasi Bayes

$$m(y)=(W^\top W+\sigma^2 I_k)^{-1}W^\top(y-\mu),$$

di bawah prior $z\sim\mathcal N(0,I_k)$ dan noise $\sigma^2I_d$. Karena $M$ diagonal pada solusi ini,

$$m_j(y)=\frac{\sqrt{\lambda_j-\sigma^2}}{\lambda_j}\,t_j=\sqrt{\frac{\lambda_j-\sigma^2}{\lambda_j^2}}\;t_j,$$

yaitu setiap skor PCA dikalikan faktor **<1** (0,3324 untuk $j=1$, $k=3$). Inilah **shrinkage**: prior menekan nilai laten yang jauh dari nol, sehingga estimasi lebih stabil tetapi sedikit bias terhadap nol. Shrinkage makin kuat bila $\sigma^2$ besar relatif terhadap $\lambda_j$; untuk $k=1$ faktor menjadi 0,3304.

### C.3 Mengapa lebar pita posterior konstan? Apakah interval prediksi SST atau ketidakpastian parameter?

Pada model PPCA standar dengan fitur lengkap dan noise isotropik, $P=\sigma^2(W^\top W+\sigma^2 I)^{-1}$ hanya bergantung pada parameter model, bukan pada $y$. Maka $P_{11}$ dan lebar pita $2\times1{,}96\sqrt{P_{11}}=0{,}5523$ **konstan** untuk semua hari—terlihat sebagai sabuk paralel pada `fig_C1`.

Pita ini adalah **ketidakpastian posterior komponen laten** $z_1$ diberikan observasi $y$: seberapa yakin kita tentang posisi laten, bukan seberapa jauh SST aktual akan menyimpang. Ia **bukan** interval prediksi SST (yang harus menambahkan variansi noise $\sigma^2$ dan ketidakpastian parameter), dan **bukan** ketidakpastian parameter populasi (yang mengecil dengan $N$). $P$ di sini adalah variansi posterior per observasi dan tidak menyusut hanya karena sampel bertambah.

### C.4 Apakah pola laten pertama berkaitan dengan upwelling? Bandingkan dengan PC1

Ya. $m_1(y)$ negatif awal tahun dan positif Juli–September—sama dengan PC1. Korelasi PC1–$m_1$ pada data uji = **1,000000000000** untuk kedua $k$ (kemiringan regresi 0,33244924 untuk $k=3$; 0,33036500 untuk $k=1$; intersep nol hingga $2\times10^{-15}$).

Ini bukan kebetulan: dengan $W=V_k(\Lambda_k-\sigma^2I)^{1/2}$ dan $V_k^\top V_k=I$, maka $M=\Lambda_k$, sehingga $m_1=\sqrt{(\lambda_1-\sigma^2)/\lambda_1^2}\,\mathrm{PC1}$—identik hingga faktor skala positif (dan tanda bila konvensi eigenvector berbeda). $m_1$ mewarisi interpretasi PC1 sebagai indeks pola upwelling, tetapi tetap bukan pengukuran intensitas upwelling langsung.

### C.5 Keterbatasan asumsi noise isotropik $\sigma^2I_d$ pada data oseanografi

Noise isotropik mengasumsikan semua 12 variabel punya varians sisa sama dan **tidak saling berkorelasi** setelah komponen laten diperhitungkan. Pada data oseanografi asumsi ini jarang realistis:

1. **Skala galat berbeda**: SST satelit, klorofil (produk algoritma warna laut), dan arus punya orde galat yang tidak sama.
2. **Sisa variasi berkorelasi spasial-temporal**: front, eddy, dan autokorelasi harian melanggar independensi.
3. **Heteroskedastisitas musiman**: variabilitas lebih besar pada musim peralihan.
4. **Variabel turunan/proksi** dari proses yang sama membuat noise-nya tidak independen.

Akibatnya $\sigma^2$ menyerap misfit terstruktur, pita posterior bisa terlalu optimistis atau terlalu lebar secara seragam untuk semua hari, dan faktor laten dapat terdistorsi oleh fitur dengan noise besar. Model noise diagonal per fitur (atau factor analysis dengan $\Psi$ diagonal tak sama) akan lebih realistis, tetapi di luar cakupan tugas ini.

---

# BAGIAN D — Evaluasi dan Perbandingan Metode (Data Uji 2025)

$$\mathrm{RMSE}=\sqrt{\frac{1}{N_{\text{uji}}d}\sum_{n,j}(y_{nj}-\hat y_{nj})^2},\qquad N_{\text{uji}}=365,\; d=12.$$

PPCA memakai **rekonstruksi mean posterior** $\hat y=\mu+m(y)W^\top$, bukan proyeksi ortogonal.

## D.1 RMSE skala baku

| $k$ | PCA | PPCA | Selisih (PPCA−PCA) |
|---|---|---|---|
| **3** ($k_{opt}$) | **0,355207** | 0,366506 | +0,011299 |
| **1** ($k_{alt}$) | **0,521394** | 0,522094 | +0,000700 |

## D.2 RMSE per fitur (skala baku)

| Fitur | $k$=3 PCA | $k$=3 PPCA | $k$=1 PCA | $k$=1 PPCA |
|---|---|---|---|---|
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

## D.3 RMSE dan korelasi dalam satuan asli

| $k$ | Metode | Fitur | Satuan | RMSE asli | $r$(aktual, rekonstruksi) |
|---|---|---|---|---|---|
| 3 | PCA | `sst_c` | °C | **0,252858** | 0,967647 |
| 3 | PPCA | `sst_c` | °C | 0,253700 | 0,967646 |
| 3 | PCA | `chlorophyll_mg_m3` | mg/m³ | **0,138361** | 0,916051 |
| 3 | PPCA | `chlorophyll_mg_m3` | mg/m³ | 0,141400 | 0,912634 |
| 1 | PCA | `sst_c` | °C | **0,256021** | 0,966776 |
| 1 | PPCA | `sst_c` | °C | 0,258198 | 0,966776 |
| 1 | PCA | `chlorophyll_mg_m3` | mg/m³ | **0,173023** | 0,864891 |
| 1 | PPCA | `chlorophyll_mg_m3` | mg/m³ | 0,173311 | 0,864891 |

## D.4 Korelasi PC1 vs $m_1$ pada data uji

| $k$ | $r(\mathrm{PC1},m_1)$ | Slope regresi | Rasio std | Faktor teori $\sqrt{(\lambda_1-\sigma^2)/\lambda_1^2}$ |
|---|---|---|---|---|
| 3 | **1,000000000000** | 0,33244924 | 0,33244924 | 0,33244924 |
| 1 | **1,000000000000** | 0,33036500 | 0,33036500 | 0,33036500 |

Sisa $m_1-\text{slope}\cdot\mathrm{PC1}$: mean $2{,}04\times10^{-15}$ ($k$=3) dan $2{,}16\times10^{-15}$ ($k$=1), std $5{,}45\times10^{-16}$ dan $2{,}52\times10^{-16}$—hubungan linear eksak tanpa intersep hingga presisi mesin.

---

## Jawaban Analisis Bagian D

### D.1 Metode dengan galat lebih kecil; apakah berarti lebih unggul untuk semua tujuan?

**PCA** selalu menghasilkan RMSE lebih kecil: 0,355207 vs 0,366506 ($k$=3) dan 0,521394 vs 0,522094 ($k$=1). Dalam satuan asli $k$=3: SST 0,252858 °C (PCA) vs 0,253700 °C (PPCA); klorofil 0,138361 vs 0,141400 mg/m³.

RMSE lebih kecil **tidak otomatis** berarti model lebih unggul untuk semua tujuan. PCA dioptimalkan tepat untuk meminimalkan galat rekonstruksi kuadrat (Eckart–Young), sehingga unggul dalam kriteria itu secara konstruksi. PPCA mengoptimalkan likelihood marginal dan menghasilkan distribusi posterior; ia mengorbankan sedikit rekonstruksi melalui shrinkage demi estimasi laten yang stabil, ketidakpastian eksplisit, dan penanganan probabilistik data hilang. Untuk rekonstruksi sinyal murni PCA lebih baik; untuk inferensi laten, deteksi anomali, atau penggabungan prior, PPCA lebih kaya.

### D.2 Pengaruh perubahan $k$ terhadap galat dan kompleksitas

Dari $k$=1 ke $k$=3: RMSE PCA turun 0,521394 → 0,355207 (**−31,9%**); PPCA turun 0,522094 → 0,366506 (**−29,8%**). Manfaat marginal mengecil: PC2+PC3 hanya menambah 12,893 poin persentase variansi (73,903 → 86,796). Kompleksitas naik: parameter loading bertambah $12k$, interpretasi makin sulit, dan risiko overfitting pada data uji meningkat. $k$=3 adalah kompromi sesuai ambang 85%; $k$=1 jauh lebih sederhana (73,9% variansi) tetapi menyisakan galat lebih besar, terutama pada klorofil (0,4932 vs 0,3944 baku) dan radiasi matahari (0,9208 vs 0,2318).

### D.3 Korelasi PC1–$m_1$ dan pembuktian keduanya identik hingga skala/tanda

$r=1{,}000000000000$ untuk $k$=3 dan $k$=1. Bukti: dengan $W=V_k(\Lambda_k-\sigma^2I_k)^{1/2}$ dan $V_k^\top V_k=I_k$,

$$M=W^\top W+\sigma^2I_k=(\Lambda_k-\sigma^2I_k)+\sigma^2I_k=\Lambda_k.$$

Maka $m(y)=\Lambda_k^{-1}(\Lambda_k-\sigma^2I_k)^{1/2}V_k^\top(y-\mu)$ dan

$$m_1(y)=\frac{\sqrt{\lambda_1-\sigma^2}}{\lambda_1}\,v_1^\top(y-\mu)=\sqrt{\frac{\lambda_1-\sigma^2}{\lambda_1^2}}\,\mathrm{PC1}.$$

Faktor skala positif 0,332449 ($k$=3) dan 0,330365 ($k$=1), sehingga korelasi tepat 1. Bila tanda eigenvector dibalik, faktor menjadi negatif dan korelasi −1—secara substantif sama.

### D.4 Keunggulan PPCA dan keterbatasan kedua metode untuk time series

**Keunggulan PPCA:** (i) kerangka probabilistik dengan likelihood untuk memilih $k$ dan membandingkan model; (ii) distribusi posterior laten memberi ketidakpastian per observasi; (iii) dapat menangani nilai hilang dan data baru secara prinsipil; (iv) memisahkan variansi laten dari noise sehingga loading tidak dipaksa menjelaskan semua variansi; (v) model generatif yang dapat mensimulasikan data baru.

**Keterbatasan bersama:** keduanya memodelkan **setiap hari secara independen** sebagai vektor fitur—tidak ada struktur waktu, autokorelasi, lag, atau transisi. Skor laten terlihat mulus semata-mata karena fitur input berkorelasi musiman, bukan karena model mempelajari dinamika. Keduanya linear dan Gaussian, sehingga tidak menangkap nonlinieritas, rezim ekstrem, atau interaksi musiman kompleks. Untuk peramalan atau inferensi dinamik, state-space/dynamic factor model atau model rekuren lebih tepat.

### D.5 Kesimpulan sintesis

Data 2024–2025 mendukung **pola yang konsisten dengan upwelling**: SST turun, angin sepanjang pantai menguat, termoklin dangkal, nitrat dan fosfat naik, klorofil-a meningkat dengan lag ~5 hari; pola berulang pada 2025 (korelasi profil bulanan PC1 0,9662). PC1 menjelaskan 73,903% variansi dengan arah loading koheren dengan mekanisme upwelling.

Namun kesimpulan harus hati-hati:

1. **Data adalah simulasi**, sehingga struktur yang ditemukan mencerminkan asumsi generator—termasuk lag 5 hari dan hubungan antarvariabel yang sengaja dibangun.
2. **Tidak ada pengukuran langsung intensitas upwelling**; PC1/$m_1$ adalah indeks statistik multivariat, bukan transport Ekman terukur.
3. **Korelasi dan lag bukan kausalitas**; perlu model dinamik dan kontrol variabel pengganggu.
4. **Validasi independen diperlukan**: satelit SST/klorofil, mooring angin/arus, CTD nutrien di lokasi dan periode berbeda, serta pembandingan dengan coastal upwelling index berbasis transport Ekman.
5. **Asumsi model** (linear, Gaussian, noise isotropik, independensi temporal) membatasi generalisasi. PPCA menambah dimensi ketidakpastian, tetapi tidak menggantikan validasi fisik.

Hasil ini paling tepat dibaca sebagai **bukti eksploratif** bahwa 12 variabel dapat diringkas menjadi beberapa mode yang konsisten dengan dinamika upwelling, bukan konfirmasi empiris final.

---

# Tabel Metrik Utama (untuk pemeriksaan cepat)

## 1. Eigenvalue dan variansi kumulatif (latih 2024, $S$ pembagi $N$)

| PC | Eigenvalue | Proporsi (%) | Kumulatif (%) |
|---|---|---|---|
| 1 | 8,868316 | 73,9026 | 73,9026 |
| 2 | 0,951419 | 7,9285 | 81,8311 |
| 3 | 0,595813 | 4,9651 | **86,7962** |
| 4 | 0,502738 | 4,1895 | 90,9857 |
| 5 | 0,329739 | 2,7478 | 93,7335 |
| 6 | 0,193730 | 1,6144 | 95,3480 |
| 7 | 0,138370 | 1,1531 | 96,5010 |
| 8 | 0,116187 | 0,9682 | 97,4693 |
| 9 | 0,093422 | 0,7785 | 98,2478 |
| 10 | 0,077587 | 0,6466 | 98,8943 |
| 11 | 0,072474 | 0,6040 | 99,4983 |
| 12 | 0,060206 | 0,5017 | 100,0000 |

## 2. Parameter PPCA dan korelasi laten

| Besaran | $k_{opt}=3$ | $k_{alt}=1$ |
|---|---|---|
| $\sigma^2$ | 0,176050 | 0,284699 |
| $\min(\lambda_j-\sigma^2)$ | 0,419763 | 8,583617 |
| $P_{11}$ | 0,019852 | 0,032103 |
| Lebar pita 95% ($\pm$) | 0,276156 | 0,351179 |
| $r(\mathrm{PC1}, m_1)$ uji 2025 | 1,000000 | 1,000000 |
| Faktor skala $m_1/\mathrm{PC1}$ | 0,332449 | 0,330365 |

## 3. RMSE rekonstruksi skala baku (uji 2025)

| $k$ | PCA | PPCA |
|---|---|---|
| 3 | **0,355207** | 0,366506 |
| 1 | **0,521394** | 0,522094 |

## 4. RMSE skala asli (uji 2025)

| Fitur | $k$ | PCA | PPCA |
|---|---|---|---|
| `sst_c` (°C) | 3 | **0,252858** | 0,253700 |
| `sst_c` (°C) | 1 | **0,256021** | 0,258198 |
| `chlorophyll_mg_m3` (mg/m³) | 3 | **0,138361** | 0,141400 |
| `chlorophyll_mg_m3` (mg/m³) | 1 | **0,173023** | 0,173311 |

---

# Daftar Gambar

| Berkas | Isi |
|---|---|
| `fig_A1_timeseries.png` | Deret waktu 4 panel: SST, klorofil-a, angin, nitrat (2024–2025) |
| `fig_A2_corr_heatmap.png` | Heatmap korelasi Pearson 12 fitur + anotasi |
| `fig_A3_sst_chl_scatter.png` | Scatter SST vs klorofil-a diwarnai bulan |
| `fig_A4_lag_correlation.png` | Korelasi angin$_t$ vs klorofil$_{t+\ell}$, ℓ = 0–14 |
| `fig_B1_scree_cumulative.png` | Scree plot + variansi kumulatif + garis 85% |
| `fig_B2_loadings_pc1_pc2.png` | Bar chart loading PC1 dan PC2 (12 fitur) |
| `fig_B3_pc1_pc2_scatter.png` | Skor PC1–PC2 latih dan uji, diwarnai bulan |
| `fig_B4_pc1_timeseries.png` | Skor PC1 sepanjang 2024–2025 |
| `fig_C1_ppca_posterior_2025.png` | $m_1(y)$ 2025 + pita 95% |
| `fig_C2_geometry_2d.png` | Geometri PCA vs PPCA bidang SST–klorofil-a |
| `fig_D1_reconstruction_timeseries.png` | Aktual vs rekonstruksi PCA/PPCA (SST & klorofil) |
| `fig_D2_rmse_comparison.png` | Grouped bar RMSE baku PCA vs PPCA, $k_{opt}$ & $k_{alt}$ |

Semua gambar disimpan pada **300 DPI** dengan label sumbu, satuan, judul, dan legenda.
