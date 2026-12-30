"""Kiểm chứng số học chính xác abstract arXiv:2612.46015 (Baram).

Chỉ dùng số liệu trong abstract chính thức; mọi kịch bản mẫu số là
minh họa, không phải số liệu gốc. Thư viện chuẩn thuần.
"""
from fractions import Fraction
import math

TOTAL_PARAMS_B = Fraction(614, 100)      # 6,14B toàn hệ
DIT_PARAMS_B = Fraction(5, 1)            # 5B diffusion transformer
STUDENT_STEPS = 3
REAL_CLIPS = 421_000                    # 421k (đã làm tròn trong abstract)
REAL_HOURS = 920
SYNTH_CLIPS_USED = 11_200               # 11,2k
SYNTH_CORPUS_RELEASED = 11_300          # 11,3k
IDENTITY_BEFORE = Fraction(754, 1000)
IDENTITY_AFTER = Fraction(822, 1000)
LPIPS_BEFORE = Fraction(272, 1000)      # stream 60 phút, điểm lấy mẫu
LPIPS_AFTER = Fraction(132, 1000)
CONCURRENT_STREAMS = 3                  # 480p, một GPU
WIN_SHARES = (Fraction(706, 1000), Fraction(890, 1000), Fraction(478, 1000))
LONGCAT_PARAM_RATIO = Fraction(258, 100)   # 2,58x transformer parameters
LONGCAT_RTF_RATIO = Fraction(594, 10)      # 59,4x real-time factor


def dit_share():
    return DIT_PARAMS_B / TOTAL_PARAMS_B


def non_dit_share():
    return 1 - dit_share()


def non_dit_params_b():
    return TOTAL_PARAMS_B - DIT_PARAMS_B


def avg_real_clip_seconds():
    """920 giờ / 421k clip; cả hai số đã làm tròn trong abstract."""
    return Fraction(REAL_HOURS * 3600, REAL_CLIPS)


def synth_share_of_clips():
    return Fraction(SYNTH_CLIPS_USED, REAL_CLIPS + SYNTH_CLIPS_USED)


def synth_corpus_used_share():
    return Fraction(SYNTH_CLIPS_USED, SYNTH_CORPUS_RELEASED)


def identity_gain():
    return IDENTITY_AFTER - IDENTITY_BEFORE


def identity_relative_gain():
    return identity_gain() / IDENTITY_BEFORE


def dissimilarity_reduction():
    """Giảm của (1 - identity similarity): cùng một cải thiện, khung khác."""
    before = 1 - IDENTITY_BEFORE
    after = 1 - IDENTITY_AFTER
    return (before - after) / before


def lpips_reduction_share():
    return (LPIPS_BEFORE - LPIPS_AFTER) / LPIPS_BEFORE


def lpips_ratio():
    return LPIPS_BEFORE / LPIPS_AFTER


def win_share_se_points(p, n):
    """SE xấp xỉ chuẩn (điểm phần trăm) nếu mẫu số phán quyết là n.

    Abstract không in số người chấm/phán quyết hay cách xử lý hòa.
    """
    pf = float(p)
    return math.sqrt(pf * (1 - pf) / n) * 100


def win_share_z_vs_half(p, n):
    return (float(p) * 100 - 50) / win_share_se_points(p, n)


def n_for_z(p, z=1.96):
    """Mẫu số cần để chênh lệch so với 50% đạt z (xấp xỉ chuẩn)."""
    pf = float(p)
    diff = abs(pf - 0.5)
    return pf * (1 - pf) / (diff / z) ** 2


def longcat_params_if_base(base_b):
    """2,58x nhân với cơ số nào: DiT 5B hay toàn hệ 6,14B cho hai đáp án."""
    return LONGCAT_PARAM_RATIO * base_b


def longcat_rtf_if_baram_rtf(r):
    """RTF tuyệt đối của Baram không in; LongCat = 59,4 x RTF đó."""
    return LONGCAT_RTF_RATIO * r
