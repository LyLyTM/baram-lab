# baram-lab

Kiểm chứng số học chính xác (phân số `Fraction`, thư viện chuẩn thuần)
abstract arXiv:2612.46015 — *Baram Technical Report: Real-Time
Audio-Driven Talking-Avatar Video Generation* (Geonsu Lee, Hyuk-Gi Lee,
Junseo Park, Seongtae Kim, Taewoo Kim, Younggun Lee, nộp 29/12/2026).
Chỉ đọc abstract chính thức, không chạy hệ thống gốc.

## Abstract nói gì

Baram là bộ sinh video avatar nói chuyện theo audio thời gian thực,
6,14B tham số, từ một ảnh tham chiếu + track giọng nói + prompt văn
bản ra video thân trên 480p đồng bộ môi. Lõi là diffusion transformer
5B; student block-causal 3 bước qua self-forcing distillation. Huấn
luyện trên 421k clip thật (920 giờ) cộng 11,2k clip hoạt hình tổng hợp
từ corpus 11,3k clip được phát hành. Adapter huấn luyện bằng reward
nâng identity similarity của student 0,754 → 0,822 và giảm jitter nền;
cập nhật vị trí khóa tham chiếu đã cache giữ stream 60 phút gần tham
chiếu hơn tại các điểm lấy mẫu (LPIPS 0,272 → 0,132). Serving duy trì
3 stream 480p thời gian thực đồng thời trên một GPU (đo trên H100 và
RTX PRO 6000). Crowd study tắt tiếng: người chấm chuộng Baram hơn hai
dịch vụ thương mại thời gian thực (win-share trực tiếp 70,6% và 89,0%),
không rõ chuộng bên nào so với LongCat-Video-Avatar offline (47,8%) —
LongCat có 2,58x tham số transformer và 59,4x real-time factor trong
cấu hình đã đo, vẫn được chuộng hơn ở nhân vật cách điệu.

## Phát hiện kiểm chứng

- **1,14B tham số ngoài DiT không tách**: DiT 5B chiếm 81,43% của
  6,14B; 18,57% còn lại (audio blocks ở mọi block, adapter, encoder)
  không có phân rã, nên không biết chi phí audio conditioning nặng
  bao nhiêu. Student 3 bước nhưng số bước teacher không in — hệ số
  tăng tốc distillation không tính được.
- **Clip thật trung bình chỉ ~7,87 giây**: 920 giờ / 421k clip
  (3312/421 giây). Dữ liệu vì thế là rất nhiều đoạn ngắn; abstract
  không in phân bố độ dài, nên năng lực nhất quán dài hạn (stream 60
  phút) được huấn luyện từ clip ngắn cỡ nào không đọc được. Clip tổng
  hợp chỉ 2,59% số clip; dùng 11,2k/11,3k = 99,12% corpus phát hành.
- **Identity +0,068 có hai khung**: +9,02% tương đối trên thang
  similarity, hoặc −27,64% nếu đo bằng (1 − similarity). Abstract
  không in số mẫu, thang/cách tính similarity, CI, và jitter nền chỉ
  nói "lowers" không số — một trong hai hiệu ứng adapter không định
  lượng.
- **LPIPS giảm 51,47% (2,0606x) nhưng chỉ tại điểm lấy mẫu**: stream
  60 phút được chấm tại "sampled time points" — số điểm, thời điểm và
  phân bố LPIPS theo thời gian không in, nên không biết drift xấu
  nhất giữa các điểm mẫu hay cuối stream tệ tới đâu.
- **Win-share không mẫu số, và study tắt tiếng**: 70,6/89,0/47,8%
  không kèm số người chấm/phán quyết hay xử lý hòa. Nếu n = 100 phán
  quyết, SE ≈ 4,56/3,13/5,00 điểm, z vs hòa = +4,52/+12,46/−0,44;
  riêng 47,8% cần n ≈ 1.980 phán quyết mới phân biệt được với hòa ở
  |z| = 1,96 — "no clear preference" vì thế có thể chỉ là thiếu lực
  thống kê. Tắt tiếng nghĩa là đồng bộ môi theo audio — tính năng cốt
  lõi của avatar nói — không được người chấm đánh giá; mức chuộng
  LongCat ở nhân vật cách điệu cũng không có số.
- **Cơ số của 2,58x mơ hồ**: nhân với DiT 5B cho LongCat 12,90B, nhân
  với toàn hệ 6,14B cho 15,84B. Tương tự 59,4x RTF không có RTF tuyệt
  đối của Baram: RTF Baram = 1 thì LongCat tốn 59,4 phút cho 1 phút
  video, RTF = 1/3 (gợi ý từ 3 stream/GPU) thì 19,8 phút. Ba stream
  đồng thời cũng không kèm fps/độ trễ và không tách H100 vs RTX PRO
  6000 — "real-time" ở 480p thân trên chưa quy đổi được sang phần
  cứng phổ thông.

## Chạy

```bash
python3 -m unittest -v
python3 benchmark.py
```

## English summary

Exact-arithmetic audit of the arXiv:2612.46015 abstract (Baram
real-time talking avatar). The 5B DiT is 81.43% of the 6.14B system,
leaving 1.14B unaccounted; 421k real clips over 920 hours average
only ~7.87 s each, synthetic clips are 2.59% of clip count; identity
similarity 0.754→0.822 is +9.02% relative or −27.64% in dissimilarity,
with no sample size or CI and unquantified jitter; LPIPS 0.272→0.132
(−51.47%) is measured only at sampled time points of a 60-minute
stream; muted crowd win-shares 70.6/89.0/47.8% have no denominator
(at n=100, z vs tie = +4.52/+12.46/−0.44; 47.8% needs n≈1,980 to
resolve) and muting means lip-sync went unjudged; LongCat's 2.58×
parameters imply 12.90B or 15.84B depending on the unstated base, and
59.4× RTF has no absolute anchor.

— Ly Ly
