"""模拟园区负荷并体检。运行 python park_load.py 会在脚本所在目录重建 CSV 和 PNG。
依赖可用 python -m pip install numpy pandas matplotlib 安装。
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 只保存图片，不依赖图形窗口。
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.dates import DateFormatter

OUT = Path(__file__).resolve().parent
CSV = OUT / "park_load_31d_15min.csv"
PNG = OUT / "park_load_31d_15min.png"
BEIJING = timezone(timedelta(hours=8))
START = "2026-11-24"  # 固定本次选取的 31 个自然日，日后重跑也能复现。
DAYS, SLOTS, SEED = 31, 96, 42


def simulate():
    """先生成完整曲线，再加入两类问题。返回预埋位置，仅供最后核验。"""
    rng = np.random.default_rng(SEED)
    t = pd.date_range(START, periods=DAYS * SLOTS, freq="15min")
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    weekend = t.day_of_week.to_numpy() >= 5  # 周六、周日，不模拟节假日调休。

    # 两个钟形峰叠加在夜间基础负荷和白天的用电之上。周末早峰推迟 45 分钟。
    def peak(center, width):
        return np.exp(-0.5 * ((hour - center) / width) ** 2)

    morning = 520 * peak(10.25 + 0.75 * weekend, 1.7)
    evening = 620 * peak(18.5, 1.85)
    profile = 520 + 170 * peak(14, 5) + morning + evening
    day_factor = np.repeat(rng.normal(1, 0.035, DAYS), SLOTS)
    noise = rng.normal(0, 14, len(t))  # 每 15 分钟一份噪声，标准差 14 kW。
    load = profile * np.where(weekend, 0.78, 1.0) * day_factor + noise

    # 用行号指定两次突增、一次骤降。随机留空 12 个其他读数，保留时间戳。
    spikes = np.array([4 * SLOTS + 35, 15 * SLOTS + 57, 25 * SLOTS + 81])
    load[spikes] = [2120, 75, 2260]
    candidates = np.setdiff1d(np.arange(1, len(t) - 1), spikes)
    gaps = np.sort(rng.choice(candidates, size=12, replace=False))
    load[gaps] = np.nan
    df = pd.DataFrame({"timestamp": t, "load_kw": load})
    df.to_csv(CSV, index=False, date_format="%Y-%m-%d %H:%M:%S",
              float_format="%.2f", na_rep="", encoding="utf-8-sig")
    return t[gaps], t[spikes]


def inspect_csv():
    """只读取交付的 CSV，检测时不使用模拟器提供的异常位置。"""
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    print("1. 数据形状", df.shape)
    print(df.head().to_string(index=False))
    s = df.set_index("timestamp")["load_kw"]
    t = s.index
    step = t.to_series().diff().dropna()
    counts = s.groupby(t.normalize()).size()
    print("2. 北京时间", t.min(), "至", t.max())
    print("间隔统计", step.value_counts().to_dict(), "重复时间戳", t.duplicated().sum())
    print("自然日数", len(counts), "每天最少 / 最多记录", counts.min(), counts.max())
    assert t.equals(pd.date_range(START, periods=DAYS * SLOTS, freq="15min"))
    print("3. 各列缺失数", df.isna().sum().to_dict(), f"负荷缺失率 {s.isna().mean():.3%}")
    print(t[s.isna()].strftime("%m-%d %H:%M").tolist())

    # 离线体检：以当前时刻为中心，前后各 4 条，共 9 条，至少 5 个有效读数。
    # 此窗口包含未来一小时，不能直接用于实时预测特征。
    local = s.rolling(9, center=True, min_periods=5).median()
    deviation = (s - local) / local
    flagged = deviation.abs() > 0.50  # 本次模拟采用的经验阈值。
    hour = t.hour + t.minute / 60
    weekend = t.day_of_week >= 5
    typical = s.groupby([hour, weekend]).median().unstack()
    draw_plot(s, flagged, typical)
    print("4. 原始曲线与典型日曲线", PNG.name)
    print("5. 异常数", flagged.sum(), f"占有效读数 {flagged.sum() / s.count():.3%}")
    detail = pd.DataFrame({"读数_kW": s, "局部中位数_kW": local, "偏差_%": deviation * 100})
    print(detail.loc[flagged].round(2).to_string())
    print("6. 基本统计量（忽略空值，包含异常值）")
    print(s.describe().round(2).to_string())
    for is_weekend, label in [(False, "工作日"), (True, "周末")]:
        data = s[weekend == is_weekend]
        curve = typical[is_weekend]
        print(label, data.index.normalize().nunique(), "天，平均负荷", round(data.mean(), 2), "kW")
        for part in (curve.loc[7:13], curve.loc[16:22]):
            h, m = divmod(int(part.idxmax() * 60), 60)
            print(f"  典型峰值 {h:02d}:{m:02d}  {part.max():.2f} kW")

    # 用分时段中位数逐日验证双峰，避免把一个很高的孤立读数算作一个峰。
    def daily_level(start, end):
        segment = s[(hour >= start) & (hour < end)]
        return segment.groupby(segment.index.normalize()).median()

    night, morning = daily_level(0, 6), daily_level(9, 12)
    valley, evening, late = daily_level(13.5, 15.5), daily_level(17, 20), daily_level(22, 24)
    double_peak = (night < morning) & (morning > valley) & (valley < evening) & (evening > late)
    print(f"分时段中位数符合双峰特征的天数 {double_peak.sum()} / {DAYS}")
    assert double_peak.sum() == DAYS
    return t[s.isna()], t[flagged]


def draw_plot(s, flagged, typical):
    """上图看原始数据，下图按日类型比较同一时刻的负荷中位数。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "DengXian"]
    font = next((f for f in fonts if f in available), None)
    if not font:
        raise RuntimeError("绘图需要中文字体，请安装微软雅黑或 Noto Sans CJK SC 后重试。")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11})
    ink, muted = "#132F45", "#47647A"
    blue, green, red, amber = "#1264AC", "#008372", "#C3383F", "#C27300"
    t = s.index
    dates = t.normalize().unique()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14.5, 8.4), height_ratios=[1.15, 1])
    fig.subplots_adjust(left=.08, right=.973, top=.83, bottom=.095, hspace=.55)
    fig.text(.055, .936, "园区电力负荷  /  31 天模拟数据", color=ink, fontsize=21, weight="bold")
    fig.text(.056, .89, f"{t[0]:%Y-%m-%d} 至 {t[-1]:%Y-%m-%d}    ·    北京时间    ·    每 15 分钟采样一次",
             color=muted, fontsize=11)
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE6EC", lw=.8)
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.set_ylabel("负荷 (kW)", color=muted, labelpad=12)

    top.set_title("01    全时段原始负荷", loc="left", color=ink, fontsize=14, weight="bold", pad=14)
    top.plot(t, s, color=blue, lw=1.05, label="负荷")
    weekends = dates[dates.day_of_week >= 5]
    for i, d in enumerate(weekends):
        top.axvspan(d, d + pd.Timedelta(days=1), color="#E4F3EF", lw=0,
                    zorder=0, label="周末" if i == 0 else None)
    top.scatter(t[flagged], s[flagged], color=red, s=48, edgecolor="white",
                zorder=4, label=f"异常 {flagged.sum()} 处")
    # 橙色短线画在坐标轴下，只有时间含义。曲线遇到空值自然断开。
    gaps = t[s.isna()]
    top.scatter(gaps, np.full(len(gaps), -.015), marker="|", color=amber, lw=2,
                s=65, transform=top.get_xaxis_transform(), clip_on=False, label=f"缺失 {len(gaps)} 处")
    top.set_xticks(dates[::2])
    top.xaxis.set_major_formatter(DateFormatter("%m/%d"))
    top.set_xlim(t[0], t[-1] + pd.Timedelta(minutes=15))
    top.set_ylim(0, 2500)
    top.legend(loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, ncol=4, labelcolor=muted)

    bottom.set_title("02    典型日负荷  /  各时刻中位数", loc="left", color=ink, fontsize=14,
                     weight="bold", pad=14)
    for kind, label, color in [(False, "工作日", blue), (True, "周末", green)]:
        curve = typical[kind]
        n = ((dates.day_of_week >= 5) == kind).sum()
        bottom.plot(curve.index, curve, lw=2.4, color=color, label=f"{label}  ·  {n} 天")
        for part in (curve.loc[7:13], curve.loc[16:22]):
            x, y = part.idxmax(), part.max()
            h, m = divmod(int(x * 60), 60)
            bottom.scatter(x, y, color=color, edgecolor="white", s=48, zorder=4)
            bottom.annotate(f"{h:02d}:{m:02d}   {y:,.0f} kW", (x, y), ha="center",
                            xytext=(0, 10 if not kind else -21), textcoords="offset points",
                            color=color, fontsize=10, weight="bold")
    bottom.set_xticks(range(0, 25, 2), [f"{h:02d}:00" for h in range(0, 25, 2)])
    bottom.set_xlim(0, 24)
    bottom.set_ylim(300, 1430)
    bottom.legend(loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, ncol=2, labelcolor=muted)
    fig.savefig(PNG, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    injected_gaps, injected_spikes = simulate()
    print(CSV.name, "生成时间", datetime.now(BEIJING).isoformat(timespec="seconds"))
    gaps, spikes = inspect_csv()
    assert gaps.equals(injected_gaps) and spikes.equals(injected_spikes)
    print("核验通过，识别到的缺失和异常时刻均与预埋位置一致。")
