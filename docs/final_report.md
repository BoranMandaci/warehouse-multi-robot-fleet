# Final Analiz Raporu: Depo Filosu Çizelgeleme, Çoklu Ajan Rota Planlama (MAPF) ve Enerji Yönetimi

Bu rapor, 5 kişilik proje ekibi tarafından geliştirilen bütünleşik AMR Depo Filo Karar Destek ve Simülasyon Sisteminin **D1–D6** zorunlu deney matrisi (**460 çoklu-tohum koşumu**, 5 deterministik seed: `11, 23, 41, 59, 83`) üzerindeki istatistiksel sonuçlarını (%95 t-dağılımı güven aralıkları ile) ve akademik literatürle karşılaştırmasını sunar.

- **Veri Üretimi:** `python -m simulation.run_experiments --workers 6` → `results/experiments.db` (SQLite: `runs`, `metrics_timeseries`, `orders_log`, `decision_events`; `.gitignore` gereği yerel üretilir)
- **Özet Tablolar:** [summary_d1_d6.csv](../results/summary_d1_d6.csv) ve [summary_tables.tex](../results/summary_tables.tex)
- **Mimari Diyagramlar:** [architecture.md](architecture.md)
- **Kaynakça ve Literatür Notları:** [references.bib](../references/references.bib), [literature_notes.md](../references/literature_notes.md)

---

## 1. Araştırma Sorularına Veriye Dayalı Yanıtlar

### Soru 1 — En Kısa Rota Yanılgısı (D1)
> *Her robot için bireysel en kısa rotayı seçmek, dar koridorlu ve yoğun bir depoda tüm filo için en yüksek üretkenliği sağlar mı?*

**Hayır.** 4 depo topolojisi × 3 sipariş yoğunluğu (`0.15, 0.30, 0.50`) × 5 seed (180 koşum) üzerinde, her yoğunluk seviyesi ayrı gruplanarak (`n_seeds = 5`) elde edilen sonuçlar (`order_rate = 0.30` özeti aşağıdadır), bireysel en kısa yol yaklaşımının (`independent_astar`) tüm topolojilerde ağır tıkanıklık ürettiğini kanıtlar:

| Depo Topolojisi (`rate=0.30`, `n=5`) | Independent A\* (Throughput / Bekleme) | Prioritized ST-A\* (Throughput / Bekleme) | Congestion-Aware ST-A\* (Throughput / Bekleme) |
| :--- | :---: | :---: | :---: |
| `asymmetric_bottleneck` | 8.0 / %78.0 | 97.3 / %23.0 | **118.7 / %16.2** |
| `narrow_aisle_passing_bays` | 17.3 / %76.0 | **114.7 / %33.3** | 108.0 / %37.9 |
| `one_way_aisle` | 38.7 / %52.9 | **162.7 / %3.1** | 154.7 / %4.4 |
| `standard_bidirectional` | 26.7 / %74.9 | **158.7 / %27.6** | 148.0 / %31.2 |

- Dar geçiş köprülü **Asimetrik Darboğaz** topolojisinde `Congestion-Aware ST-A*`, `Independent A*`'a göre **14.8 kat**, `Prioritized ST-A*`'a göre ise **%21.9 daha yüksek üretkenlik** sağlamış ve bekleme oranını **%78.0'den %16.2'ye** indirmiştir.
- **Tek Yönlü Akış (`one_way_aisle`)** yerleşimi kafa kafaya çarpışmaları yapısal olarak önlediği için bekleme oranını **%3.1–%4.4** bandına düşürmüştür.

![D1: En Kısa Yol Yanılgısı](../results/figures/d1_shortest_path_fallacy.png)

---

### Soru 2 — Bütünleşik (Coupled) ve Hiyerarşik (Decoupled) Mimari (D3)
> *Görev ataması ile rota planlaması bütünleşik mi yoksa hiyerarşik mi ele alınmalıdır?*

Dar koridorlu (`narrow_aisle_passing_bays`) senaryoda 5 ve 15 robotluk ölçeklerde, yoğunluk duyarlı rota etkisini bütünleşik geri bildirimden ayırmak amacıyla `decoupled_hungarian_congestion` kontrol kolu da eklenmiştir (40 koşum):

- **5 robot (orta yoğunluk):** `decoupled_hungarian_st` (`128.6` sipariş/1000t, %11.7 bekleme) karşısında hem `decoupled_hungarian_congestion` (`140.0`, %4.1 bekleme, `3.10 ms`) hem de `coupled_hungarian_congestion` (`138.6`, %5.0 bekleme, `12.62 ms`) belirgin iyileşme sağlamıştır. Bu sonuç, orta yoğunlukta kazancın önemli bölümünün yoğunluk-duyarlı rotalamadan geldiğini, bütünleşik geri bildirimin ise ek planlama süresi (`3.10 ms → 12.62 ms`) bedeli taşıdığını gösterir.
- **15 robot (aşırı doygunluk):** Dar koridor haritasında doygunluk arttıkça bütünleşik yeniden puanlama maliyeti (`30.93 ms` vs `7.69 ms`) yükselmiş ve `decoupled_hungarian_st` (`92.9`) daha yüksek akış hızını korumuştur. Dolayısıyla yüksek ölçekli/gerçek zamanlı operasyonlarda hiyerarşik mimari + yoğunluk duyarlı MAPF daha dengeli bir hız-kalite ödünleşimi sunar.

![D3: Bütünleşik vs Hiyerarşik](../results/figures/d3_coupled_vs_decoupled.png)

---

### Soru 3 — Merkezi Planlama Darboğazı ve Ölçeklenebilirlik (D2)
> *Robot sayısı arttıkça merkezi kesin çözücüler hangi eşikte darboğaza girer? RHCR, PIBT ve CBBA nasıl davranır?*

`standard_bidirectional` haritasında 5'ten 75 robota kadar ölçekleme (150 koşum; grafik ve metin birebir **rota planlama p95** `path_latency_p95_ms` ve **atama p95** `alloc_latency_p95_ms` metriklerini raporlar):

- **Exact CBS:** Rota planlama p95 süresi 5 robotta `1.66 ms/tick`, 10 robotta `6.52 ms/tick`, 20 robotta **30.93 ms/tick** değerine fırlayarak literatürdeki (Sharon et al., 2015) **15–20 robotluk pratik merkezi darboğaz sınırını** deneysel olarak doğrulamıştır.
- **ECBS (`w=1.2, 1.5`):** 20 robotta rota planlama p95 süresini CBS'ye göre **8.2× – 13.8× azaltarak** (`3.79 ms` / `2.24 ms`) 35–50 robota kadar (`3.24–5.12 ms`) ölçeklenmiştir.
- **PIBT ve RHCR:** Her iki algoritma da **75 robota** kadar gerçek zamanlı kalmıştır (`PIBT` rota p95: **1.36 ms/tick**, `RHCR` rota p95: **19.43 ms/tick**). 75 robot ölçeğinde `RHCR`, `PIBT`'nin 2.1 katı üretkenlik (`56.7` vs `26.7`) sağlamıştır.
- **Görev Dağıtımı (`Hungarian` vs `CBBA`):** 75 robotta `Hungarian` atama p95 süresi `72.6 ms`, dağıtık konsensüs turlu `CBBA` ise `637.5 ms` olarak ölçülmüş; küçük/orta ölçeklerde (5–20 robot) CBBA rekabetçi üretkenlik (`80–100`) sunmuştur.

![D2: Ölçeklenebilirlik ve Darboğaz](../results/figures/d2_scalability_bottleneck.png)

---

### Soru 4 — Optimalite ve MILP / CP-SAT Sınırı (D4)
> *Exact CP-SAT ile meta-sezgisel (JSS SA) ve çevrimiçi (Hungarian + ECBS) yaklaşımlar arasındaki süre ve optimalite ödünleşimi nedir?*

3–8 robot ve 8–25 siparişlik artan boyutlu senaryolarda (45 koşum; *optimality gap* yalnızca aynı ayrık model ve `exact.status == "OPTIMAL"` koşulunda hesaplanır, çevrimiçi MAPF için geçersiz çapraz-model sapma üretilmez):

- **3 robot / 8 sipariş:** `exact_cp_sat` ortalama `7.95 s` sürede çözüm (`makespan = 84.4`) üretirken, `jss_sa` **0.098 s** sürede (**81× hızlı**) çözüme ulaşmış ve kesin optimuma ortalama **%0.48 optimality gap** ile yaklaşmıştır. Çevrimiçi `hungarian_ecbs` `0.043 s` toplam çalışma süresiyle `makespan = 79.8` elde etmiştir.
- **5 robot / 16 sipariş ve 8 robot / 25 sipariş:** `exact_cp_sat` tüm tohumlarda zaman sınırına (`%100` timeout, `UNKNOWN`) takılarak NP-hard ölçek sınırını doğrulamıştır; bu ölçeklerde `jss_sa` (`0.23–0.43 s`) ve çevrimiçi `hungarian_ecbs` (`0.09–0.15 s`) sorunsuz çözüm üretmiştir.

![D4: Optimalite ve MILP Sınırı](../results/figures/d4_optimality_milp_boundary.png)

---

### Soru 5 — Enerji, CC-CV Şarj Politikaları ve Çok Amaçlı Ödünleşim (D5)
> *Reaktif, proaktif ve fırsatçı kısmi şarj politikaları ile Pareto ödünleşimleri operasyonu nasıl etkiler?*

Sınırlı şarj slotlu `asymmetric_bottleneck` haritasında %55 başlangıç bataryası, `burst` sipariş akışı ve `decoupled` enerji kabul denetimi (`can_accept_task`) altında (15 koşum; tüm politikalarda **0 pil tükenmesi**):

- **Reaktif Tam Şarj:** Yüksek anlık üretkenlik (`120.0 sipariş/1000t`, `77.2 Wh/sipariş`) sağlar ancak robotları düşük eşiğe kadar zorlar.
- **Proaktif Güvenli Şarj:** Görev kabulü öncesi `can_accept_task` üzerinden görev + en yakın şarj enerjisini doğrulayarak **en düşük birim sipariş enerjisini (`76.8 Wh/sipariş`)** ve yüksek adilliği (`0.949` Jain) dengeler (`115.5 sipariş/1000t`).
- **Fırsatçı Kısmi Şarj (CC-CV %80 eşiği):** Yoğun burst pencerelerinde erken şarj eşiği nedeniyle anlık üretkenlik (`100.9`, `97.1 Wh/sipariş`) ile uzun vadeli batarya tamponu arasında açık bir çok amaçlı ödünleşim oluşturur.

![D5: Enerji ve MOO Ödünleşimi](../results/figures/d5_charging_and_moo.png)

---

### Soru 6 — Arıza ve Gecikme Dayanıklılığı (D6)
> *Operasyon ortasında %10–%25 robot arızası ve koridor kapanması yaşandığında dinamik görev devri + deadlock kurtarma ne kadar fark yaratır?*

`tick = 60` anında eşzamanlı robot arızası (`%10` = 1 robot, `%25` = 3 robot) ve koridor kapanması altında, kilitlenme kurtarma etkisini görev devrinden ayırmak için **3 kol** (`static_no_handover`, kontrol kolu `static_deadlock_only` ve `dynamic_handover_deadlock`) ayrı arıza oranlarıyla test edilmiştir (30 koşum):

| Arıza Oranı (`n=5`) | Mod | Throughput | Tamamlanmayan Gecikme | Kurtarma Oranı | Kurtarma Süresi |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **%10** | `static_no_handover` (DL=Off) | 35.6 | 1581.8 | %20 (1/5) | 20.0\* |
| **%10** | `static_deadlock_only` (Kontrol) | 236.7 | 120.4 | %100 (5/5) | 31.4 |
| **%10** | `dynamic_handover_deadlock` | **236.7** | 125.2 | **%100 (5/5)** | **28.0** |
| **%25** | `static_no_handover` (DL=Off) | 36.7 | 1568.8 | %20 (1/5) | 20.0\* |
| **%25** | `static_deadlock_only` (Kontrol) | 172.2 | 418.8 | %80 (4/5) | 67.3 |
| **%25** | `dynamic_handover_deadlock` | **171.1** | 491.6 | **%100 (5/5)** | **56.6** |

*\*`static_no_handover` kolunda 5 tohumdan 4'ü hiç toparlanamamıştır (%20 kurtarma oranı).*

- Deadlock kurtarma kapalıyken sistem ağır kilitlenmeye girip tamamlanmayan gecikme yükünü `1568–1582` düzeyine çıkarmaktadır.
- Deadlock kurtarma açıkken (%25 ağır arıza altında) **dinamik görev devri**, kontrol koluna kıyasla toparlanma oranını **%80'den %100'e (5/5)** çıkarmış ve ortalama kurtarma süresini **67.3 tick'ten 56.6 tick'e (%15.9 daha hızlı)** indirmiştir.

![D6: Arıza Dayanıklılığı](../results/figures/d6_fault_resilience.png)

---

## 2. Literatürle Optimalite ve Pratik Ölçek Karşılaştırması

| Algoritma Ailesi | Teorik Garanti (Literatür) | Teorik Pratik Ölçek | Deneysel Gözlemimiz (D1–D6) |
| :--- | :--- | :--- | :--- |
| Independent A\* | Optimal değil (çarpışmasız değil) | 100+ robot | Dar/asimetrik koridorda %75–%78 bekleme, ağır tıkanıklık |
| Prioritized / Congestion ST-A\* | Alt-optimal | 30–60 robot | Asimetrik darboğazda 14.8× üretkenlik artışı |
| Exact CBS (Sharon et al., 2015) | Kesin Optimal | 4–15 robot | 20 robotta 30.9 ms/tick rota p95 ile merkezi darboğaz |
| ECBS (Barer et al., 2014) | $w$-Alt-Optimal | 15–40 robot | CBS'ye göre 8×–13× hızlı, 50 robota kadar kararlı |
| RHCR (Li et al., 2021) | Pencereli alt-optimal | 30–80 robot | 75 robotta 19.4 ms/tick rota p95 ve en yüksek büyük-ölçek verimi |
| PIBT (Okumura et al., 2022) | Yerel canlılık | 75–200+ robot | 75 robotta 1.36 ms/tick rota p95 ile en düşük planlama gecikmesi |
| Exact CP-SAT / MILP | Kesin Global Optimal | 3–8 robot | 5+ robotta zaman aşımı; küçük ölçekte referans alt sınır |
| JSS Simulated Annealing | Sezgisel | 20–80 robot | 3 robotta %0.48 gap ve 81× hızlanma |
| NSGA-II (Deb et al., 2002) | Pareto Yakınsama | Çevrimdışı | Çok amaçlı Pareto ödünleşim analizi |
