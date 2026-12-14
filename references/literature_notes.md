# Literatür Notları ve Teorik Karşılaştırma Çerçevesi

Bu belge, projede uygulanan algoritma ailelerinin akademik literatürdeki teorik optimalite garantilerini, karmaşıklık sınırlarını ve deneysel doğrulama (D1–D6) ile ilişkisini özetler. Tam BibTeX kayıtları [references.bib](references.bib) dosyasında yer almaktadır.

## 1. MAPF ve Yaşam Boyu MAPD Ekseni
- **Stern et al. (SoCS 2019):** Standart düğüm (vertex) ve kenar takas (edge/swap) çatışma taksonomisini tanımlar. Projemizde `src/core/verifier.py` bu taksonomiyi katı değişmez (invariant) olarak her adımda doğrular.
- **Sharon et al. (AIJ 2015 — Exact CBS):** İki seviyeli Çatışma Ağacı (Constraint Tree) ile kesin optimal çözüm üretir; ancak çatışma sayısı arttıkça üstel arama patlamasına girer (NP-hard). D2 ve D4 deneylerinde merkezi darboğaz sınırı olarak referans alınır.
- **Barer et al. (SoCS 2014 — ECBS):** Üst ve alt seviyede *Focal Search* ile $w$-alt-optimal ($\text{maliyet} \le w \cdot \text{OPT}$) garantisi sunarak CBS'yi daha büyük filolara ölçekler.
- **Ma et al. (AAMAS 2017 — MAPD) & Li et al. (AAAI 2021 — RHCR):** Dinamik sipariş akışlı yaşam boyu depolarda tüm ufku çözmek yerine $w$ adımlık pencerede her $h$ adımda bir yeniden planlama yaparak gerçek zamanlılık sağlar.
- **Okumura et al. (AIJ 2022 — PIBT):** Yalnızca yerel komşuluk ve öncelik mirası ile çalışan iteratif çözücü; 50–75+ robotluk ölçeklerde merkezi planlama darboğazını aşar.

## 2. Görev Dağıtımı ve Çizelgeleme Ekseni
- **Kuhn (1955 — Macar Algoritması):** $O(n^3)$ karmaşıklıkla anlık iki parçalı eşleme optimumu üretir; ancak rota tıkanıklığını tek başına görmez (D3 hiyerarşik baz çizgisi).
- **Choi et al. (IEEE T-RO 2009 — CBBA):** Merkezi darboğaz olmadan robotların marjinal maliyet teklifleriyle dağıtık paket oluşturmasını sağlar (D2 ölçeklenebilirlik karşılaştırması).
- **Esnek Job-Shop / MILP & CP-SAT:** Küçük ölçeklerde kesin alt sınır (exact optimum) üreterek meta-sezgisellerin (Simulated Annealing) ve çevrimiçi yöntemlerin *optimality gap* değerini ölçmek için kullanılır (D4).

## 3. Enerji Yönetimi ve Çok Amaçlı Optimizasyon Ekseni
- **Kabir & Suzuki (CAIE 2018):** AMR/AGV filolarında CC-CV şarj eğrisi ve fırsatçı/kısmi şarj (opportunity charging) politikalarının filo üretkenliğini ve şarj kuyruğu yığılmasını (charging herd effect) nasıl iyileştirdiğini gösterir (D5).
- **Deb et al. (IEEE TEVC 2002 — NSGA-II) & Jain et al. (1984):** Çelişen filo hedefleri (makespan, gecikme, Wh/sipariş ve Jain's Fairness Index) arasında baskın olmayan (non-dominated) 2B/3B Pareto cephesi üretimini sağlar (D5).
