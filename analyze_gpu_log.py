#!/usr/bin/env python3
"""分析 tegrastats 日志（gpu_log.txt），输出图表与统计摘要。

用法：
    python analyze_gpu_log.py [--input gpu_log.txt] [--out gpu_log_analysis]
                              [--start 'YYYY-MM-DD HH:MM:SS'] [--end '...']

时间过滤示例：
    python analyze_gpu_log.py --end '2026-05-06 23:00:00'
    python analyze_gpu_log.py --start '21:00' --end '23:00'
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

LOG = logging.getLogger("analyze_gpu_log")

TS_RE = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s")
RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")
SWAP_RE = re.compile(r"SWAP (\d+)/(\d+)MB")
CPU_BLOCK_RE = re.compile(r"CPU \[([^\]]+)\]")
CPU_CORE_RE = re.compile(r"(\d+)%@(\d+)")
GPU_RE = re.compile(r"GR3D_FREQ (\d+)%")
TEMP_RE = re.compile(r"(\w+)@([\d.]+)C")
POWER_RE = re.compile(r"(VDD_[A-Z_]+) (\d+)mW/(\d+)mW")

TEMP_KEYS = ["cv0", "cpu", "soc2", "soc0", "cv1", "gpu", "tj", "soc1", "cv2"]
POWER_KEYS = ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
NUM_CPUS = 8


def parse_line(line: str) -> dict | None:
    m_ts = TS_RE.match(line)
    if not m_ts:
        return None
    try:
        ts = datetime.strptime(m_ts.group(1), "%m-%d-%Y %H:%M:%S")
    except ValueError:
        return None

    row: dict = {"timestamp": ts}

    m_ram = RAM_RE.search(line)
    if not m_ram:
        return None
    row["ram_used_mb"] = int(m_ram.group(1))
    row["ram_total_mb"] = int(m_ram.group(2))

    m_swap = SWAP_RE.search(line)
    if m_swap:
        row["swap_used_mb"] = int(m_swap.group(1))
        row["swap_total_mb"] = int(m_swap.group(2))

    m_cpu = CPU_BLOCK_RE.search(line)
    if not m_cpu:
        return None
    cores = CPU_CORE_RE.findall(m_cpu.group(1))
    if len(cores) != NUM_CPUS:
        return None
    for i, (usage, freq) in enumerate(cores):
        row[f"cpu{i}_pct"] = int(usage)
        row[f"cpu{i}_mhz"] = int(freq)

    m_gpu = GPU_RE.search(line)
    if not m_gpu:
        return None
    row["gpu_pct"] = int(m_gpu.group(1))

    for key, val in TEMP_RE.findall(line):
        if key in TEMP_KEYS:
            row[f"temp_{key}_c"] = float(val)

    for key, cur, avg in POWER_RE.findall(line):
        if key in POWER_KEYS:
            row[f"{key.lower()}_cur_mw"] = int(cur)
            row[f"{key.lower()}_avg_mw"] = int(avg)

    return row


def parse_log(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    bad = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            row = parse_line(raw.rstrip("\n"))
            if row is None:
                bad += 1
                continue
            rows.append(row)
    if bad:
        LOG.warning("跳过 %d 行解析失败的数据", bad)
    if not rows:
        raise RuntimeError(f"未能从 {path} 解析出任何数据")
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def _parse_user_time(value: str, anchor: datetime) -> datetime:
    """支持 'YYYY-MM-DD HH:MM:SS' 或 'HH:MM[:SS]'（沿用 anchor 的日期）。"""
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            t = datetime.strptime(value, fmt).time()
            return datetime.combine(anchor.date(), t)
        except ValueError:
            pass
    raise ValueError(f"无法解析时间字符串: {value!r}（支持 'YYYY-MM-DD HH:MM:SS' 或 'HH:MM[:SS]'）")


def filter_time_range(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    anchor = df["timestamp"].iloc[0]
    mask = pd.Series(True, index=df.index)
    if start:
        s = _parse_user_time(start, anchor)
        LOG.info("应用 start = %s", s)
        mask &= df["timestamp"] >= s
    if end:
        e = _parse_user_time(end, anchor)
        LOG.info("应用 end   = %s", e)
        mask &= df["timestamp"] <= e
    return df[mask].reset_index(drop=True)


def _format_time_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_gpu(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 4.5), dpi=120)
    ax.fill_between(df["timestamp"], df["gpu_pct"], alpha=0.3, color="tab:orange")
    ax.plot(df["timestamp"], df["gpu_pct"], color="tab:orange", linewidth=0.6)
    ax.set_ylim(0, 105)
    ax.set_ylabel("GPU GR3D_FREQ (%)")
    ax.set_title("GPU 占用率随时间变化")
    ax.grid(True, alpha=0.3)
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_cpu_per_core(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=120, sharex=True)
    cmap = plt.get_cmap("tab10")
    for i in range(NUM_CPUS):
        c = cmap(i)
        axes[0].plot(df["timestamp"], df[f"cpu{i}_pct"], linewidth=0.5, color=c, label=f"core{i}")
        axes[1].plot(df["timestamp"], df[f"cpu{i}_mhz"], linewidth=0.5, color=c, label=f"core{i}")
    axes[0].set_ylabel("CPU usage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("CPU 8 核：占用率")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=8, fontsize=8, loc="upper right")

    axes[1].set_ylabel("CPU frequency (MHz)")
    axes[1].set_title("CPU 8 核：运行频率")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=8, fontsize=8, loc="upper right")
    _format_time_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_cpu_summary(df: pd.DataFrame, out: Path) -> None:
    pct_cols = [f"cpu{i}_pct" for i in range(NUM_CPUS)]
    mhz_cols = [f"cpu{i}_mhz" for i in range(NUM_CPUS)]
    avg_pct = df[pct_cols].mean(axis=1)
    max_pct = df[pct_cols].max(axis=1)
    avg_mhz = df[mhz_cols].mean(axis=1)

    fig, ax1 = plt.subplots(figsize=(14, 5), dpi=120)
    ax1.plot(df["timestamp"], avg_pct, color="tab:blue", linewidth=0.7, label="avg usage %")
    ax1.plot(df["timestamp"], max_pct, color="tab:red", linewidth=0.5, alpha=0.6, label="max usage %")
    ax1.set_ylabel("CPU usage (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(df["timestamp"], avg_mhz, color="tab:green", linewidth=0.5, alpha=0.7, label="avg freq MHz")
    ax2.set_ylabel("CPU avg frequency (MHz)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    ax1.set_title("CPU 汇总：平均/最大占用率 + 平均频率")
    _format_time_axis(ax1)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_memory(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), dpi=120, sharex=True)
    ram_total = int(df["ram_total_mb"].iloc[0])
    axes[0].plot(df["timestamp"], df["ram_used_mb"], color="tab:blue", linewidth=0.7)
    axes[0].axhline(ram_total, color="gray", linestyle="--", alpha=0.5, label=f"total {ram_total} MB")
    axes[0].set_ylabel("RAM used (MB)")
    axes[0].set_title("RAM 使用量")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)

    if "swap_used_mb" in df.columns:
        swap_total = int(df["swap_total_mb"].iloc[0])
        axes[1].plot(df["timestamp"], df["swap_used_mb"], color="tab:purple", linewidth=0.7)
        axes[1].axhline(swap_total, color="gray", linestyle="--", alpha=0.5, label=f"total {swap_total} MB")
        axes[1].set_ylabel("SWAP used (MB)")
        axes[1].set_title("SWAP 使用量")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=9)
    _format_time_axis(axes[1])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_temperatures(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6), dpi=120)
    cmap = plt.get_cmap("tab10")
    for i, key in enumerate(TEMP_KEYS):
        col = f"temp_{key}_c"
        if col in df.columns:
            ax.plot(df["timestamp"], df[col], linewidth=0.5, color=cmap(i % 10), label=key)
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("各传感器温度变化")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=9, fontsize=8, loc="upper right")
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_power(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)
    cmap = plt.get_cmap("tab10")
    for i, key in enumerate(POWER_KEYS):
        cur = f"{key.lower()}_cur_mw"
        avg = f"{key.lower()}_avg_mw"
        c = cmap(i)
        if cur in df.columns:
            ax.plot(df["timestamp"], df[cur], linewidth=0.5, color=c, label=f"{key} current")
        if avg in df.columns:
            ax.plot(df["timestamp"], df[avg], linewidth=0.7, color=c, linestyle="--", alpha=0.6, label=f"{key} avg")
    ax.set_ylabel("Power (mW)")
    ax.set_title("功耗（current 实线 / avg 虚线）")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def write_html_report(df: pd.DataFrame, out: Path) -> bool:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        LOG.warning("plotly 未安装，跳过 HTML 报告。运行 `pip install --user plotly` 后重试。")
        return False

    pct_cols = [f"cpu{i}_pct" for i in range(NUM_CPUS)]
    mhz_cols = [f"cpu{i}_mhz" for i in range(NUM_CPUS)]
    avg_cpu_pct = df[pct_cols].mean(axis=1)
    avg_cpu_mhz = df[mhz_cols].mean(axis=1)

    fig = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        specs=[
            [{}],
            [{}],
            [{"secondary_y": True}],
            [{}],
            [{}],
            [{}],
        ],
        subplot_titles=(
            "GPU 占用率 (%)",
            "CPU 8 核占用率 (%)",
            "CPU 平均占用率 (%) / 平均频率 (MHz)",
            "RAM / SWAP 使用量 (MB)",
            "温度 (°C)",
            "功耗 (mW)",
        ),
    )

    ts = df["timestamp"]

    fig.add_trace(go.Scatter(x=ts, y=df["gpu_pct"], name="GPU %", line=dict(color="orange")), row=1, col=1)

    for i in range(NUM_CPUS):
        fig.add_trace(
            go.Scatter(x=ts, y=df[f"cpu{i}_pct"], name=f"core{i}", line=dict(width=1)),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=ts, y=avg_cpu_pct, name="CPU avg %", line=dict(color="blue")),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=ts, y=avg_cpu_mhz, name="CPU avg MHz", line=dict(color="green")),
        row=3,
        col=1,
        secondary_y=True,
    )

    fig.add_trace(go.Scatter(x=ts, y=df["ram_used_mb"], name="RAM used MB", line=dict(color="blue")), row=4, col=1)
    if "swap_used_mb" in df.columns:
        fig.add_trace(
            go.Scatter(x=ts, y=df["swap_used_mb"], name="SWAP used MB", line=dict(color="purple")),
            row=4,
            col=1,
        )

    for key in TEMP_KEYS:
        col = f"temp_{key}_c"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=ts, y=df[col], name=key, line=dict(width=1)), row=5, col=1)

    for key in POWER_KEYS:
        cur = f"{key.lower()}_cur_mw"
        if cur in df.columns:
            fig.add_trace(go.Scatter(x=ts, y=df[cur], name=f"{key} cur", line=dict(width=1)), row=6, col=1)

    fig.update_layout(
        height=1800,
        title_text="tegrastats 监控报告",
        hovermode="x unified",
        legend=dict(orientation="v", x=1.01, y=1),
    )
    fig.update_yaxes(range=[0, 105], row=1, col=1)
    fig.update_yaxes(range=[0, 105], row=2, col=1)
    fig.update_yaxes(range=[0, 105], row=3, col=1, secondary_y=False, title_text="usage %")
    fig.update_yaxes(row=3, col=1, secondary_y=True, title_text="MHz")

    fig.write_html(str(out), include_plotlyjs="cdn")
    return True


def write_summary(df: pd.DataFrame, out: Path) -> None:
    pct_cols = [f"cpu{i}_pct" for i in range(NUM_CPUS)]
    mhz_cols = [f"cpu{i}_mhz" for i in range(NUM_CPUS)]
    df = df.copy()
    df["cpu_avg_pct"] = df[pct_cols].mean(axis=1)
    df["cpu_max_pct"] = df[pct_cols].max(axis=1)
    df["cpu_avg_mhz"] = df[mhz_cols].mean(axis=1)

    metrics = [
        ("gpu_pct", "GPU 占用 %"),
        ("cpu_avg_pct", "CPU 平均占用 %"),
        ("cpu_max_pct", "CPU 最大占用 %"),
        ("cpu_avg_mhz", "CPU 平均频率 MHz"),
        ("ram_used_mb", "RAM used MB"),
        ("swap_used_mb", "SWAP used MB"),
        ("temp_gpu_c", "温度 gpu °C"),
        ("temp_cpu_c", "温度 cpu °C"),
        ("temp_tj_c", "温度 tj °C"),
        ("vdd_in_cur_mw", "VDD_IN current mW"),
        ("vdd_cpu_gpu_cv_cur_mw", "VDD_CPU_GPU_CV current mW"),
        ("vdd_soc_cur_mw", "VDD_SOC current mW"),
    ]

    active = df[df["gpu_pct"] > 0]
    idle = df[df["gpu_pct"] == 0]

    def stats(series: pd.Series) -> tuple[float, float, float, float]:
        if series.empty:
            return float("nan"), float("nan"), float("nan"), float("nan")
        return float(series.mean()), float(series.max()), float(series.min()), float(series.std())

    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("tegrastats 日志统计摘要")
    lines.append("=" * 80)
    lines.append(f"采样总数:     {len(df)}")
    lines.append(f"时间范围:     {df['timestamp'].iloc[0]}  ->  {df['timestamp'].iloc[-1]}")
    lines.append(f"总时长:       {(df['timestamp'].iloc[-1] - df['timestamp'].iloc[0])}")
    lines.append("")
    lines.append(f"active 段（GR3D_FREQ > 0）: {len(active)} 个采样点")
    lines.append(f"idle   段（GR3D_FREQ = 0）: {len(idle)} 个采样点")

    if "vdd_in_cur_mw" in df.columns and not active.empty:
        active_energy_mws = float(active["vdd_in_cur_mw"].sum())
        lines.append(
            f"active 期间累计能耗（按采样间隔 1s 估计）: "
            f"{active_energy_mws / 1000:.1f} J  ≈  {active_energy_mws / 3600 / 1000:.3f} Wh"
        )

    lines.append("")
    header = f"{'指标':<28}{'分组':<8}{'mean':>12}{'max':>12}{'min':>12}{'std':>12}"
    lines.append(header)
    lines.append("-" * len(header))

    for col, label in metrics:
        if col not in df.columns:
            continue
        for tag, sub in (("active", active), ("idle", idle)):
            mean, mx, mn, sd = stats(sub[col])
            if np.isnan(mean):
                lines.append(f"{label:<28}{tag:<8}{'-':>12}{'-':>12}{'-':>12}{'-':>12}")
            else:
                lines.append(
                    f"{label:<28}{tag:<8}{mean:>12.2f}{mx:>12.2f}{mn:>12.2f}{sd:>12.2f}"
                )
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="gpu_log.txt", help="tegrastats 日志路径")
    parser.add_argument("--out", default="gpu_log_analysis", help="输出目录")
    parser.add_argument(
        "--start",
        default=None,
        help="起始时间（含），格式 'YYYY-MM-DD HH:MM:SS' 或 'HH:MM:SS'（默认日志首条记录所在日期）",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="结束时间（含），格式同 --start",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    in_path = Path(args.input)
    out_dir = Path(args.out)
    if not in_path.exists():
        LOG.error("找不到输入文件: %s", in_path)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("解析 %s ...", in_path)
    df = parse_log(in_path)
    LOG.info("解析完成: %d 行", len(df))

    if args.start or args.end:
        df = filter_time_range(df, args.start, args.end)
        LOG.info("时间过滤后剩余: %d 行", len(df))
        if df.empty:
            LOG.error("过滤后无数据，检查 --start/--end 是否在日志时间范围内")
            return 1

    LOG.info("写入 parsed.csv")
    df.to_csv(out_dir / "parsed.csv", index=False)

    LOG.info("绘制图表 ...")
    plot_gpu(df, out_dir / "01_gpu_usage.png")
    plot_cpu_per_core(df, out_dir / "02_cpu_per_core.png")
    plot_cpu_summary(df, out_dir / "03_cpu_summary.png")
    plot_memory(df, out_dir / "04_memory.png")
    plot_temperatures(df, out_dir / "05_temperatures.png")
    plot_power(df, out_dir / "06_power.png")

    LOG.info("生成 HTML 报告 ...")
    write_html_report(df, out_dir / "report.html")

    LOG.info("生成统计摘要 ...")
    write_summary(df, out_dir / "summary.txt")

    LOG.info("完成: 输出目录 %s", out_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
