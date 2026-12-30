"""In 6 bảng kiểm chứng abstract arXiv:2612.46015."""
from fractions import Fraction

import baram_lab as lab


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


print("== 1. Quy mô mô hình ==")
print(f"toàn hệ {float(lab.TOTAL_PARAMS_B)}B, DiT {float(lab.DIT_PARAMS_B)}B "
      f"= {pct(lab.dit_share())}")
print(f"ngoài DiT {float(lab.non_dit_params_b()):.2f}B = {pct(lab.non_dit_share())} "
      f"(audio blocks/adapter/encoder không tách)")
print(f"student {lab.STUDENT_STEPS} bước; số bước teacher không in")

print("\n== 2. Dữ liệu huấn luyện ==")
print(f"{lab.REAL_CLIPS:,} clip thật / {lab.REAL_HOURS} giờ "
      f"-> clip TB {float(lab.avg_real_clip_seconds()):.2f} giây")
print(f"tổng hợp dùng {lab.SYNTH_CLIPS_USED:,} = {pct(lab.synth_share_of_clips())} "
      f"số clip; corpus phát hành {lab.SYNTH_CORPUS_RELEASED:,}, "
      f"dùng {pct(lab.synth_corpus_used_share())}")

print("\n== 3. Identity similarity (adapter) ==")
print(f"{float(lab.IDENTITY_BEFORE)} -> {float(lab.IDENTITY_AFTER)}: "
      f"+{float(lab.identity_gain()):.3f} tuyệt đối, "
      f"+{pct(lab.identity_relative_gain())} tương đối")
print(f"khung (1-similarity): giảm {pct(lab.dissimilarity_reduction())}")
print("số mẫu/thang đo/CI không in; jitter nền chỉ nói 'lowers'")

print("\n== 4. LPIPS stream 60 phút (position updates) ==")
print(f"{float(lab.LPIPS_BEFORE)} -> {float(lab.LPIPS_AFTER)}: "
      f"giảm {pct(lab.lpips_reduction_share())}, "
      f"tỉ lệ {float(lab.lpips_ratio()):.4f}x")
print("chỉ tại điểm thời gian lấy mẫu; số điểm/phân bố theo thời gian không in")

print("\n== 5. Crowd study tắt tiếng: win-share không mẫu số ==")
labels = ("thương mại A", "thương mại B", "LongCat offline")
for label, p in zip(labels, lab.WIN_SHARES):
    print(f"  vs {label}: {pct(p)}; nếu n=100 phán quyết "
          f"SE ~ {lab.win_share_se_points(p, 100):.2f} điểm, "
          f"z vs 50% = {lab.win_share_z_vs_half(p, 100):+.2f}")
print(f"  47,8% cần n ~ {lab.n_for_z(lab.WIN_SHARES[2]):,.0f} phán quyết "
      f"mới đạt |z|=1,96 so với hòa")
print("  tắt tiếng: lip-sync theo audio không được người chấm nghe")

print("\n== 6. So sánh LongCat: cơ số mơ hồ ==")
print(f"2,58x transformer: cơ số DiT 5B -> "
      f"{float(lab.longcat_params_if_base(lab.DIT_PARAMS_B)):.2f}B; "
      f"cơ số toàn hệ 6,14B -> "
      f"{float(lab.longcat_params_if_base(lab.TOTAL_PARAMS_B)):.2f}B")
for r in (Fraction(1, 3), Fraction(1, 2), Fraction(1, 1)):
    print(f"  nếu RTF Baram = {float(r):.3f} thì RTF LongCat = "
          f"{float(lab.longcat_rtf_if_baram_rtf(r)):.1f} "
          f"(1 phút video tốn chừng đó phút)")
print(f"{lab.CONCURRENT_STREAMS} stream 480p/GPU nhưng fps/độ trễ từng GPU "
      f"(H100 vs RTX PRO 6000) không tách")
