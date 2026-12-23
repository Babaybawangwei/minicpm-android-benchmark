"""Render both figures using only the standard library and measured data."""
from pathlib import Path
from html import escape
from replay import analyze, read
from math import log2

ROOT = Path(__file__).resolve().parent
INK, QUIET, RUN, READY = "#112E3A", "#476371", "#10756B", "#DC8834"

def create_plot():
    durations = read("threads.csv", 16)
    trace = {r["request"]: r for r in read("traced.csv", 128)}
    shapes = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="500" viewBox="0 0 1110 500">',
        '<title>同题两次前向调用期间的线程运行与排队时长</title>',
        '<rect width="1110" height="500" fill="#fbfcfd"/>',
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">'
    ]

    def text(x, y, label, size=15, fill=QUIET, weight=400, anchor="start"):
        shapes.append(f'<text x="{x}" y="{y}" fill="{fill}" font-weight="{weight}" '
                      f'font-size="{size}" text-anchor="{anchor}">{escape(label)}</text>')

    def rect(x, y, w, h, fill):
        shapes.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h}" fill="{fill}"/>')

    text(38, 46, "同一句请求在两次前向调用中的线程状态", 25, INK, 700)
    rect(784, 30, 16, 16, RUN)
    text(810, 45, "运行", 16)
    rect(878, 30, 16, 16, READY)
    text(904, 45, "就绪后等待 CPU", 16)
    text(39, 79, "Perfetto 调度记录  /  相同输入、均命中公共前缀  /  线程累计时长（毫秒）", 16)
    for x, req in [(144, "104"), (648, "112")]:
        rows = [r for r in durations if r["request"] == req]
        assert len(rows) == 8
        fwd = float(trace[req]["forward_ms"])
        text(x, 126, f"第 {req} 条", 19, INK, 700)
        text(x+392, 126, f"前向调用 {fwd:.2f} ms", 18, INK, 600, "end")
        for mark in range(0, 601, 200):
            left = x + 0.56*mark
            rect(left, 143, 1, 254, "#d3e0e4")
            text(left, 419, str(mark), 14, anchor="middle")
        for j, row in enumerate(rows):
            y = 151 + j*31
            if req == "104":
                text(40, y+14, "调用线程" if not j else f"其他 {j}")
            a, b = float(row["running_ms"]), float(row["runnable_ms"])
            rect(x, y, a*0.56, 18, RUN)
            rect(x+a*0.56, y, b*0.56, 18, READY)
            if b > 180:
                text(x+(a+b/2)*0.56, y+14, f"等待 {b:.2f} ms", 14, "#34240E", 700, "middle")
    text(39, 464, "各侧按运行时长选取另外 7 个应用线程，同一行可能是不同线程。各段仅表示累计时长，多线程的等待可能重叠。", 15)
    shapes.append('</g></svg>')
    dst=ROOT / "figures" / "perfetto.svg"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text("\n".join(shapes),encoding="utf-8")

def latency_plot():
    """Show native means and both untrimmed series with independent axes."""
    report = analyze()
    p = report['prefix']
    samples = read("response.csv", 202)
    pic = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 458" width="1120" height="458">',
        '<title>原生阶段配对均值与两场端到端延迟</title>',
        '<rect width="1120" height="458" fill="#f7fafb"/>',
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
    ]

    def label(x, y, text, size=16, color=QUIET, weight=400, anchor="start"):
        pic.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(text)}</text>')

    def rule(x, y, end, bottom, color="#d7e1e5", width=1):
        pic.append(f'<path d="M{x} {y} L{end} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    def dot(x, y, radius, color):
        pic.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" fill-opacity=".86"/>')

    blue, orange = "#305d83", "#bd551b"
    rule(484, 33, 484, 421)
    label(38, 47, "原生阶段的平均耗时", 24, INK, 700)
    label(38, 78, "64 对请求，共 8 条模拟短句", 16)
    label(38, 145, f"{abs(p['change_pct']):.2f}%", 46, RUN, 700)
    label(38, 176, "单条平均耗时降幅，已计入缓存构建时间", 16)
    for i, (key, title, color) in enumerate([("rebuild", "逐条重算", blue), ("reuse", "前缀复用", RUN)]):
        avg = p[key]["mean_ms"]
        y = 236 + 83*i
        label(38, y, title, 18, INK, 600)
        label(444, y, f"{avg:.1f} ms", 20, color, 700, "end")
        rule(38, y+25, 444, y+25, "#e1e9ec", 18)
        rule(38, y+25, 38+406*avg/1000, y+25, color, 18)
    label(38, 405, "同一量尺，横条全长为 1,000 ms", 15)
    label(520, 47, "两场端到端延迟", 24, INK, 700)
    label(520, 78, "固定 8 线程与输入顺序，首条加载请求单列", 16)
    for i, (title, color) in enumerate([("首测",blue),("复测",orange)]):
        x = 525+249*i
        dot(x, 112, 5.5, color)
        label(x+14, 118, f"{title}  P95  {report['response'][i]['serial']['p95_ms']:.2f} ms", 17, color, 600)
    def xy(idx, ms):
        return 591+(idx-1)*4.88, 355-32.5*log2(ms/100)

    for val in [100, 200, 400, 800, 1600, 3200, 6400]:
        y = xy(1, val)[1]
        rule(588, y, 1081, y)
        label(577, y+5, f"{val:,}", 14, anchor="end")
    for i in [1, 20, 40, 60, 80, 100]:
        label(xy(i, 100)[0], 379, str(i), 14, anchor='middle')
    for r in samples:
        idx = int(r['index'])
        if idx == 0:
            continue
        ms = sum(int(r[k]) for k in ('to_call_ns','call_ns','after_call_ns'))/1e6
        x, y = xy(idx, ms)
        delta = -0.8 if r["session"] == "1" else 0.8
        dot(x+delta, y, 3.8 if ms>1000 else 2.6, blue if delta<0 else orange)
    peak = report['response'][1]['peak']
    x, y = xy(int(peak['case'][1:]), peak['total_ms'])
    rule(x-61, y+17, x-5, y+2, orange, 1.5)
    label(x-66, y+22, f"{peak['case']}   {peak['total_ms']/1000:.2f} s", 16, orange, 700, "end")
    label(520, 419, "横轴为请求序号，纵轴为耗时（ms，对数刻度）", 15)
    pic.append('</g></svg>')
    (ROOT / 'figures' / 'latency.svg').write_text("\n".join(pic), encoding="utf-8")


if __name__ == "__main__":
    create_plot()
    latency_plot()
