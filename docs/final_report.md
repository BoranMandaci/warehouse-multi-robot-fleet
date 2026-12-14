# Final Analiz Raporu: Depo Filosu Çizelgeleme, Çoklu Ajan Rota Planlama (MAPF) ve Enerji Yönetimi

Bu rapor, 5 kişilik proje ekibi tarafından geliştirilen bütünleşik AMR Depo Filo Karar Destek ve Simülasyon Sisteminin **D1–D6** zorunlu deney matrisi (470 çoklu-tohum koşumu, 5 deterministik seed: `11, 23, 41, 59, 83`) üzerindeki istatistiksel sonuçlarını (%95 güven aralıkları ile) ve akademik literatürle karşılaştırmasını sunar.

- **Ham Veritabanı:** `results/experiments.db` (SQLite: `runs`, `metrics_timeseries`, `orders_log`, `decision_events`)
- **Özet Tablolar:** [summary_d1_d6.csv](../results/summary_d1_d6.csv) ve [summary_tables.tex](../results/summary_tables.tex)
- **Mimari Diyagramlar:** [architecture.md](architecture.md)
- **Kaynakça ve Literatür Notları:** [references.bib](../references/references.bib), [literature_notes.md](../references/literature_notes.md)

---

## 1. Araştırma Sorularına Veriye Dayalı Yanıtlar

### Soru 1 — En Kısa Rota Yanılgısı (D1)
> *Her robot için bireysel en kısa rotayı seçmek, dar koridorlu ve yoğun bir depoda tüm filo için en yüksek üretkenliği sağlar mı?*

**Hayır.** 4 depo topolojisi × 3 sipariş yoğunluğu × 5 seed (180 koşum) üzerinde elde edilen sonuçlar, bireysel en kısa yol yaklaşımının (`independent_astar`) tüm topolojilerde ağır koridor tıkanıklığı ve kilitlenme ürettiğini kanıtlamaktadır:

| Depo Topolojisi | Independent A\* (Throughput / Bekleme) | Prioritized ST-A\* (Throughput / Bekleme) | Congestion-Aware ST-A\* (Throughput / Bekleme) |
| :--- | :---: | :---: | :---: |
| `asymmetric_bottleneck` | 7.1 / %76.3 | 94.7 / %22.7 | **107.6 / %17.3** |
| `narrow_aisle_passing_bays` | 23.6 / %73.9 | **112.4 / %31.0** | 95.1 / %38.6 |
| `one_way_aisle` | 35.1 / %53.0 | **152.9 / %5.6** | 151.1 / %5.6 |
| `standard_bidirectional` | 30.2 / %72.0 | **173.8 / %21.5** | 156.0 / %24.6 |

- Özellikle dar köprülü **Asimetrik Darboğaz** topolojisinde `Congestion-Aware ST-A*`, `Independent A*`'a göre **15.1 kat**, `Prioritized ST-A*`'a göre ise **%13.6 daha yüksek üretkenlik** sağlamış ve bekleme oranını **%76.3'ten %17.3'e** düşürmüştür.
- **Tek Yönlü Akış (`one_way_aisle`)** yerleşimi kafa kafaya çarpışmaları yapısal olarak engellediğinden bekleme oranını **%5.6** seviyesine indirmiştir.

![D1: En Kısa Yol Yanılgısı](../results/figures/d1_shortest_path_fallacy.png)

---

### Soru 2 — Bütünleşik (Coupled) ve Hiyerarşik (Decoupled) Mimari (D3)
> *Görev ataması ile rota planlaması bütünleşik mi yoksa hiyerarşik mi ele alınmalıdır?*

Dar koridorlu (`narrow_aisle_passing_bays`) senaryoda 5 ve 15 robotluk ölçeklerde:
- **Orta yoğunlukta (5 robot):** Bütünleşik (`coupled_hungarian_congestion`) mimari, hiyerarşik Macar (`decoupled_hungarian_st`) yaklaşımına göre üretkenliği **128.6 → 138.6 sipariş/1000t** (+%7.8) artırmış ve bekleme oranını **%11.7'den %5.0'a** yarıdan fazla azaltmıştır.
- **Hesaplama bedeli:** Bütünleşik geri bildirim (congestion + enerji maliyeti sorgusu) p95 adım gecikmesini 5 robotta `1.94 ms → 15.87 ms`, 15 robotluk aşırı doygunlukta ise `7.16 ms → 49.09 ms` düzeyine çıkarmıştır. Bu sonuç, orta ölçekli yoğun depolarda **Coupled**, çok büyük/gerçek zamanlı filolarda ise **Decoupled** mimarinin hız-kalite dengesi açısından tercih edilmesi gerektiğini gösterir.

![D3: Bütünleşik vs Hiyerarşik](../results/figures/d3_coupled_vs_decoupled.png)

---

### Soru 3 — Merkezi Planlama Darboğazı ve Ölçeklenebilirlik (D2)
> *Robot sayısı arttıkça merkezi kesin çözücüler hangi eşikte darboğaza girer? RHCR, PIBT ve CBBA nasıl davranır?*

`standard_bidirectional` haritasında 5'ten 75 robota kadar ölçekleme (180 koşum):
- **Exact CBS:** 5 robotta `2.47 ms/tick`, 10 robotta `8.03 ms/tick`, 20 robotta **38.03 ms/tick** değerine fırlayarak literatürdeki (Sharon et al., 2015) **15–20 robotluk pratik merkezi darboğaz sınırını** doğrulamıştır.
- **ECBS (`w=1.2, 1.5`):** 20 robotta p95 gecikmeyi CBS'ye göre **5.4× – 8.1× azaltarak** (`7.00 ms` / `4.71 ms`) 35–50 robota kadar ölçeklenmiştir.
- **RHCR ve PIBT:** Her iki algoritma da **75 robota** kadar gerçek zamanlı kalmıştır (`PIBT: 11.48 ms/tick`, `RHCR: 21.24 ms/tick`). 75 robot ölçeğinde RHCR, PIBT'nin iki katından fazla üretkenlik (`56.7` vs `26.7`) sağlamıştır.
- **Görev Dağıtımı (`Hungarian` vs `CBBA`):** 75 robotta her iki yöntem de 30 ms altında kalmış, küçük/orta ölçeklerde CBBA konsensüs paketlemesi sayesinde rekabetçi üretkenlik sunmuştur.

![D2: Ölçeklenebilirlik ve Darboğaz](../results/figures/d2_scalability_bottleneck.png)

---

### Soru 4 — Optimalite ve MILP / CP-SAT Sınırı (D4)
> *Exact MILP / CP-SAT ile meta-sezgisel (JSS SA) ve çevrimiçi (Hungarian + ECBS) yaklaşımlar arasındaki süre ve optimalite ödünleşimi nedir?*

3–8 robot ve 8–25 siparişlik artan boyutlu senaryolarda:
- **Exact CP-SAT** (`exact_cp_sat`) 3 robottan itibaren `8.06 s → 8.38 s → 9.49 s` ile zaman limitine yaklaşarak çevrimiçi gerçek zamanlı kontrol için uygun olmadığını, ancak küçük ölçekli referans alt sınırı üretmek için değerli olduğunu göstermiştir.
- **JSS Simulated Annealing (`jss_sa`)** `0.12 s – 0.52 s` arasında çözüme ulaşarak CP-SAT'a göre **18× – 67× hızlanma** sağlamış; çevrimiçi **Hungarian + ECBS** ise adım başına `0.66 – 2.77 ms` p95 gecikmeyle yüksek adillik (`0.95 – 0.97` Jain) üretmiştir.

![D4: Optimalite ve MILP Sınırı](../results/figures/d4_optimality_milp_boundary.png)

---

### Soru 5 — Enerji, CC-CV Şarj Politikaları ve Çok Amaçlı Ödünleşim (D5)
> *Reaktif, proaktif ve fırsatçı kısmi şarj politikaları ile Pareto ödünleşimleri operasyonu nasıl etkiler?*

Sınırlı şarj slotlu `asymmetric_bottleneck` haritasında %55 başlangıç bataryası ve dalgalı (burst) sipariş akışı altında:
- **Reaktif Tam Şarj:** Kısa vadede yüksek üretkenlik (`120.0 sipariş/1000t`) sağlasa da kritik batarya riskini ve şarj istasyonunda aynı anda yığılma (charging herd effect) olasılığını artırır.
- **Proaktif Güvenli Şarj:** Görev kabulü öncesi `Konum → Raf → İstasyon → En Yakın Şarj` enerjisini doğrulayarak **en düşük birim sipariş enerjisini (`76.8 Wh/sipariş`)** ve yüksek adilliği (`0.949` Jain) dengeler.
- **Fırsatçı Kısmi Şarj (CC-CV %80 eşiği):** Sakin aralıklarda hızlı CC bölgesinde dolum yaparak uzun vadeli şarj kuyruğu yığılmasını önler; ancak yoğun burst pencerelerinde erken şarj nedeniyle anlık üretkenlik (`100.9`) ile enerji güvenliği arasında açık bir Pareto ödünleşimi oluşturur. Rol 4 tarafından üretilen 2B/3B **NSGA-II Pareto cepheleri** (`results/figures/nsga2_pareto_2d.png`, `nsga2_pareto_3d.png`) bu ödünleşimi görselleştirir.

![D5: Enerji ve MOO Ödünleşimi](../results/figures/d5_charging_and_moo.png)

---

### Soru 6 — Arıza ve Gecikme Dayanıklılığı (D6)
> *Operasyon ortasında %10–%25 robot arızası ve koridor kapanması yaşandığında dinamik görev devri + deadlock kurtarma ne kadar fark yaratır?*

`tick=60` anında eşzamanlı robot arızası ve koridor kapanması enjeksiyonu altında:
- **Statik (Devirsiz + Deadlock Kurtarmasız):** Üretkenlik **36.1 sipariş/1000t** düzeyine çökmüş, bekleme oranı **%67.7**'ye fırlamış, birim enerji **130.7 Wh/sipariş** olmuş ve iş yükü adilliği **0.489**'a düşmüştür.
- **Dinamik Görev Devri + Deadlock Kurtarma:** Üretkenliği **198.9 sipariş/1000t** (**5.5 kat artış**) seviyesinde korumuş, bekleme oranını **%20.1**'e indirmiş, birim enerjiyi **55.7 Wh/sipariş**'e düşürmüş ve Jain adilliğini **0.910** seviyesinde tutmuştur.

![D6: Arıza Dayanıklılığı](../results/figures/d6_fault_resilience.png)

---

## 2. Literatürle Optimalite ve Pratik Ölçek Karşılaştırması

| Algoritma Ailesi | Teorik Garanti (Literatür) | Teorik Pratik Ölçek | Deneysel Gözlemimiz (D1–D6) |
| :--- | :--- | :--- | :--- |
| Independent A\* | Optimal değil (çarpışmasız değil) | 100+ robot | Dar koridorda %73–%76 bekleme, ciddi tıkanıklık |
| Prioritized / Congestion ST-A\* | Alt-optimal | 30–60 robot | Asimetrik darboğazda 15× üretkenlik artışı |
| Exact CBS (Sharon et al., 2015) | Kesin Optimal | 4–15 robot | 20 robotta 38 ms/tick ile merkezi darboğaz |
| ECBS (Barer et al., 2014) | $w$-Alt-Optimal | 15–40 robot | CBS'ye göre 5×–8× hızlı, 50 robota kadar kararlı |
| RHCR (Li et al., 2021) | Pencereli alt-optimal | 30–80 robot | 75 robotta 21.2 ms/tick ve en yüksek büyük-ölçek üretkenliği |
| PIBT (Okumura et al., 2022) | Yerel canlılık | 75–200+ robot | 75 robotta 11.5 ms/tick ile en düşük gecikme |
| Exact CP-SAT / MILP | Kesin Global Optimal | 3–8 robot | 8–9 sn ile yalnızca çevrimdışı alt sınır referansı |
| JSS Simulated Annealing | Sezgisel | 20–80 robot | CP-SAT'tan 18×–67× hızlı yakın-optimal çizelge |
| NSGA-II (Deb et al., 2002) | Pareto Yakınsama | Çevrimdışı | 4 amaçlı baskın olmayan 2B/3B Pareto cephesi |
