"""Turns bench_results.json into the figures, the v1-style logs and REPORT.md / SUMMARY.md.

    python benchmark/report.py results/<run>
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style  # noqa: E402

BACKEND_ORDER = ["flashtile-triton", "flashtile-atomic", "sdpa-flash", "sdpa-cudnn", "sdpa-efficient", "naive"]
SDPA_NAMES = {"sdpa-flash": "FA2", "sdpa-cudnn": "cuDNN", "sdpa-efficient": "mem-efficient"}
NAMES = {"flashtile-triton": "FlashTile", "flashtile-atomic": "FlashTile atomic-dQ",
         "naive": "naive"} | SDPA_NAMES


def _groups(rows):
    out = defaultdict(list)
    for r in rows:
        out[(r["workload"], r["causal"], r["mode"])].append(r)
    return out


def _slug(mode):
    return mode.replace("+", "_")


def _ratio_series(grp, backend, field, base="naive", invert=False):
    """value(base) / value(backend) per length where both ran (speedup or memory reduction)."""
    xs, ys = [], []
    for L in sorted({r["L"] for r in grp}):
        a = next((r for r in grp if r["L"] == L and r["backend"] == backend and r["status"] == "ok"), None)
        b = next((r for r in grp if r["L"] == L and r["backend"] == base and r["status"] == "ok"), None)
        if a and b and a[field] and b[field]:
            xs.append(L)
            ys.append(a[field] / b[field] if invert else b[field] / a[field])
    return xs, ys


def _tflops_band(r):
    return r["tflops"] * r["median_ms"] / r["p90_ms"], r["tflops"] * r["median_ms"] / r["p10_ms"]


def _ms_band(r):
    return r["p10_ms"], r["p90_ms"]


def _mb(v):
    return f"{v / 1024:.0f} GB" if v >= 10240 else f"{v:,.0f} MB"


def _ms(v):
    return f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms" if v >= 10 else f"{v:.2f} ms"


def _end_texts(ok, shown, field, label):
    last = {b: max(L for k, L in ok if k == b) for b in shown}
    return [f"{NAMES[b]}  {label(ok[(b, last[b])][field])}" for b in shown]


def _lines(ax, ok, shown, lengths, field, label, band=None, log=False):
    items, top = [], 0
    for b in shown:
        # a log axis can't show 0; the memory subtitle lists any left out
        pts = [ok[(b, L)] for L in lengths if (b, L) in ok and (not log or ok[(b, L)][field] > 0)]
        xs, ys = [r["L"] for r in pts], [r[field] for r in pts]
        if band:
            low, high = zip(*(band(r) for r in pts))
            ax.fill_between(xs, low, high, color=style.COLORS[b], alpha=0.13, linewidth=0)
            top = max(top, *high)
        # FlashTile drawn on top where lines overlap
        ax.plot(xs, ys, color=style.COLORS[b], linewidth=2,
                marker=style.MARKERS[BACKEND_ORDER.index(b)], markersize=6,
                markeredgecolor=style.SURFACE, markeredgewidth=1.3,
                zorder=4 if b == "flashtile-triton" else 3)
        items.append((xs[-1], ys[-1], f"{NAMES[b]}  {label(ys[-1])}"))
        top = max(top, *ys)
    if log:
        ax.set_yscale("log")
        style.log_ticks(ax)
    else:
        ax.set_ylim(0, top * 1.08)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [_length_label(L) for L in lengths])
    ax.minorticks_off()
    ax.set_xlim(lengths[0] / 1.25, lengths[-1] * 1.25)
    ax.set_xlabel("Sequence length (tokens)", labelpad=8)
    style.end_labels(ax, [t for t in items if t[0] == lengths[-1]])
    for x, y, text in items:
        if x != lengths[-1]:
            ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center",
                        color=style.INK, fontsize=style.NOTE)


def config_figures(grp, out_dir: pathlib.Path, gpu: str):
    plt = style.plt()
    wl, causal, mode = grp[0]["workload"], grp[0]["causal"], grp[0]["mode"]
    lengths = sorted({r["L"] for r in grp})
    longest = lengths[-1]
    at = _length_label(longest)
    ok = {(r["backend"], r["L"]): r for r in grp if r["status"] == "ok"}
    shown = [b for b in BACKEND_ORDER if any(k == b for k, _ in ok)]
    r0 = grp[0]
    passes = {"fwd": "forward", "fwd+bwd": "forward + backward"}.get(mode, mode)
    setup = (f"{gpu}, {wl} (Hq={r0['Hq']}, Hkv={r0['Hkv']}, d={r0['d']}), "
             f"{'causal' if causal else 'non-causal'}, {passes}, bf16.")
    timing = ("Lines are medians with p10-p90 bands. FA2, cuDNN and mem-efficient are PyTorch SDPA "
              "backends; naive is its math backend.")
    fixed = "Batch x length is fixed at 16,384 tokens, so memory changes little with length"
    failures = {}
    for b in BACKEND_ORDER:
        failed = sorted((r["L"], r["status"]) for r in grp
                        if r["backend"] == b and r["status"] != "ok")
        if failed:
            verb = "runs out of memory" if failed[0][1] == "oom" else f"is {failed[0][1]}"
            where = f"from {_length_label(failed[0][0])}" if b in shown else "at every length"
            failures[b] = f"{verb} {where}"
    naive = [L for L in lengths if ("naive", L) in ok]

    def status(memory):
        clauses = []
        for b in BACKEND_ORDER:
            text = ""
            if memory and b == "naive" and naive:
                gb = ok[("naive", naive[-1])]["peak_mib"] / 1024
                text = f"naive needs {gb:.0f} GB at {_length_label(naive[-1])}"
            if b in failures:
                text = f"{text} and {failures[b]}" if text else f"{NAMES[b]} {failures[b]}"
            if text:
                clauses.append(text)
        return clauses

    ours = ok.get(("flashtile-triton", longest))
    sdpa = [ok[(b, longest)] for b in shown if b.startswith("sdpa") and (b, longest) in ok]
    best = min(sdpa, key=lambda r: r["median_ms"]) if sdpa else None
    fallback = f"FlashTile on {gpu.replace('NVIDIA ', '')}: {wl}, {passes}"

    # 1. dashboard
    headline = fallback
    if ours and best:
        speed = best["median_ms"] / ours["median_ms"]
        headline = (f"At {at} tokens FlashTile runs at {speed:.2f}× the speed of the fastest SDPA "
                    f"backend ({NAMES[best['backend']]})")
    notes = [setup, timing, fixed + "".join(f"; {c}" for c in status(True)) + "."]
    bars = [b for b in shown if b != "naive" and (b, longest) in ok]
    tflops = _end_texts(ok, shown, "tflops", lambda v: f"{v:.0f}")
    gap = (max(style.text_width(t, style.NOTE) for t in tflops) + 0.25
           + max(style.text_width(NAMES[b], style.TICK) for b in bars) + 0.2)
    fig, (ax, ax_mem), _ = style.canvas(plt, 2, headline, "\n".join(notes), right_in=0.4,
                                        gap_in=gap, widths=(1.8, 1))
    _lines(ax, ok, shown, lengths, "tflops", lambda v: f"{v:.0f}", band=_tflops_band)
    ax.set_ylabel("TFLOP/s", labelpad=10)
    style.panel_title(ax, "Throughput (higher is better)")
    mem = [ok[(b, longest)]["peak_mib"] for b in bars]
    ax_mem.grid(False, axis="y")
    ax_mem.grid(True, axis="x", color=style.GRID, linewidth=0.8)
    ax_mem.barh(range(len(bars)), mem, height=0.62, color=[style.COLORS[b] for b in bars], zorder=2)
    ax_mem.set_yticks(range(len(bars)), [NAMES[b] for b in bars])
    ax_mem.invert_yaxis()
    for y, v in enumerate(mem):
        ax_mem.annotate(f"{v:,.0f} MB", (v, y), xytext=(5, 0), textcoords="offset points",
                        va="center", color=style.INK, fontsize=style.NOTE)
    ax_mem.set_xlim(0, max(mem) * 1.4)
    ax_mem.axvline(0, color=style.AXIS, linewidth=1)
    ax_mem.set_xlabel("MB above the inputs", labelpad=8)
    style.panel_title(ax_mem, f"Peak memory at {at}")
    style.save(fig, out_dir / "benchmark_dashboard.png")
    plt.close(fig)

    # 2. memory plot
    lean = [ok[(b, longest)] for b in shown
            if b.startswith("sdpa") and (b, longest) in ok and ok[(b, longest)]["peak_mib"] > 0]
    headline = fallback
    if ours and lean:
        least = min(lean, key=lambda r: r["peak_mib"])
        headline = (f"At {at} tokens FlashTile needs {_mb(ours['peak_mib'])}, "
                    f"{ours['peak_mib'] / least['peak_mib']:.2f}× the memory of the leanest SDPA "
                    f"backend ({NAMES[least['backend']]})")
    clauses = status(True)
    dropped = [f"{NAMES[b]} at {_length_label(L)}" for (b, L), r in ok.items()
               if r["peak_mib"] <= 0]
    if dropped:
        clauses.append("0 MB readings are left off the log axis: " + ", ".join(dropped))
    notes = [setup, f"Peak memory above the inputs. {fixed}, except for naive, which stores the "
                    "L x L scores."]
    if clauses:
        notes.append("; ".join(clauses)[0].upper() + "; ".join(clauses)[1:] + ".")
    texts = _end_texts(ok, shown, "peak_mib", _mb)
    fig, (ax,), _ = style.canvas(plt, 1, headline, "\n".join(notes),
                                 right_in=max(style.text_width(t, style.NOTE) for t in texts) + 0.4)
    _lines(ax, ok, shown, lengths, "peak_mib", _mb, log=True)
    ax.set_ylabel("MB above the inputs (log scale)", labelpad=10)
    style.panel_title(ax, "Peak memory over sequence length")
    style.save(fig, out_dir / "benchmark_memory.png")
    plt.close(fig)

    # 3. throughput plot
    headline = fallback
    if ours and best:
        headline = (f"At {at} tokens FlashTile takes {_ms(ours['median_ms'])} per call; "
                    f"the fastest SDPA backend ({NAMES[best['backend']]}) takes "
                    f"{_ms(best['median_ms'])}")
    clauses = status(False)
    notes = [setup, timing]
    if clauses:
        notes.append("; ".join(clauses)[0].upper() + "; ".join(clauses)[1:] + ".")
    ms = _end_texts(ok, shown, "median_ms", _ms)
    fig, (ax, ax_ms), _ = style.canvas(
        plt, 2, headline, "\n".join(notes),
        right_in=max(style.text_width(t, style.NOTE) for t in ms) + 0.4,
        gap_in=max(style.text_width(t, style.NOTE) for t in tflops) + 1.1)
    _lines(ax, ok, shown, lengths, "tflops", lambda v: f"{v:.0f}", band=_tflops_band)
    ax.set_ylabel("TFLOP/s", labelpad=10)
    style.panel_title(ax, "Throughput (higher is better)")
    _lines(ax_ms, ok, shown, lengths, "median_ms", _ms, band=_ms_band, log=True)
    ax_ms.set_ylabel("ms per call (log scale)", labelpad=10)
    style.panel_title(ax_ms, "Time per call (lower is better)")
    style.save(fig, out_dir / "benchmark_performance.png")
    plt.close(fig)

    # 4. numbers behind the figures
    data = {
        "config": {k: grp[0][k] for k in ("gpu", "workload", "Hq", "Hkv", "d", "causal", "mode")}
        | {"seq_lengths": lengths, "batch": {str(L): next(r["B"] for r in grp if r["L"] == L) for L in lengths},
           "dtype": "bfloat16"},
        "results": {
            b: {
                "seq_lengths": lengths,
                "status": [next((r["status"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
                "time_ms": [next((r["median_ms"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
                "time_p10_ms": [next((r["p10_ms"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
                "time_p90_ms": [next((r["p90_ms"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
                "memory_mb": [next((r["peak_mib"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
                "tflops": [next((r["tflops"] for r in grp if r["backend"] == b and r["L"] == L), None) for L in lengths],
            }
            for b in BACKEND_ORDER if any(r["backend"] == b for r in grp)
        },
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(data, indent=2))


def v1_log(rows, causal: bool, env: dict | None) -> str:
    """The run log in v1's format, one block per workload and mode."""
    gpu = rows[0]["gpu"]
    lines = []
    for (wl, c, mode), grp in _groups(rows).items():
        if c != causal:
            continue
        lengths = sorted({r["L"] for r in grp})
        r0 = grp[0]
        lines += ["=" * 70, "FlashTile Benchmark Suite", "=" * 70,
                  f"Device: {gpu}" + (f" ({env['compute_capability']}, {env['sm_count']} SMs)" if env else ""),
                  f"Workload: {wl}  (Hq={r0['Hq']}, Hkv={r0['Hkv']}, head dim={r0['d']})  Mode: {mode}",
                  f"Sequence lengths: {lengths}",
                  f"Batch: {[next(r['B'] for r in grp if r['L'] == L) for L in lengths]} (batch x length = 16384 tokens)",
                  f"Causal: {causal}", "dtype: bfloat16",
                  "Timing: median of >= 20 samples, each >= 2 ms of back-to-back calls (CUDA events)",
                  "=" * 70, ""]
        for b in BACKEND_ORDER:
            mine = sorted((r for r in grp if r["backend"] == b), key=lambda r: r["L"])
            if not mine:
                continue
            lines.append(f"📊 Benchmarking {style.LABELS[b]}...")
            for r in mine:
                if r["status"] == "ok":
                    lines.append(f"  Testing seq_len={r['L']}... OK (mem={r['peak_mib']:.1f}MB, time={r['median_ms']:.3f}ms, "
                                 f"{r['tflops']:.1f} TFLOP/s, max err={r['fwd_err']:.2e})")
                else:
                    lines.append(f"  Testing seq_len={r['L']}... {r['status'].upper()}" + (f" ({r['note'][:80]})" if r["note"] else ""))
            lines.append("")
        lines += ["=" * 70, "Benchmark Summary", "=" * 70, ""]
        for b in BACKEND_ORDER:
            mine = sorted((r for r in grp if r["backend"] == b), key=lambda r: r["L"])
            if not mine:
                continue
            lines += [f"{style.LABELS[b]}:",
                      f"  Memory (MB): {[round(r['peak_mib'], 1) if r['peak_mib'] is not None else None for r in mine]}",
                      f"  Time (ms):   {[round(r['median_ms'], 3) if r['median_ms'] is not None else None for r in mine]}",
                      f"  TFLOP/s:     {[round(r['tflops'], 1) if r['tflops'] is not None else None for r in mine]}"]
            if b != "naive":
                _, sp = _ratio_series(grp, b, "median_ms")
                _, red = _ratio_series(grp, b, "peak_mib")
                if sp:
                    lines.append(f"  Speedup vs naive: {[round(x, 2) for x in sp]}")
                    lines.append(f"  Memory reduction vs naive: {[round(x, 1) for x in red]}")
            lines.append("")
        ours = {r["L"]: r for r in grp if r["backend"] == "flashtile-triton" and r["status"] == "ok"}
        sdpa = [r for r in grp if r["backend"].startswith("sdpa") and r["status"] == "ok"]
        lines.append("FlashTile time / fastest PyTorch SDPA time (below 1.00 = FlashTile faster):")
        for L in lengths:
            best = min((r for r in sdpa if r["L"] == L), key=lambda r: r["median_ms"], default=None)
            if best and L in ours:
                lines.append(f"  seq_len={L}: {ours[L]['median_ms'] / best['median_ms']:.2f}  (fastest: {best['backend']})")
        lines += ["", ""]
    return "\n".join(lines)


def _table(grp, field, fmt):
    lengths = sorted({r["L"] for r in grp})
    lines = ["| backend | " + " | ".join(f"L={L}" for L in lengths) + " |",
             "|---|" + "---:|" * len(lengths)]
    for backend in BACKEND_ORDER:
        if not any(x["backend"] == backend for x in grp):
            continue
        cells = []
        for L in lengths:
            r = next((x for x in grp if x["backend"] == backend and x["L"] == L), None)
            if r is None:
                cells.append("")
            elif r["status"] != "ok":
                cells.append(r["status"])
            else:
                cells.append(format(r[field], fmt))
        lines.append(f"| {backend} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def gpu_report(rows, out_path: pathlib.Path, env: dict | None):
    gpu = rows[0]["gpu"]
    md = [f"# FlashTile benchmark: {gpu}", ""]
    if env:
        md += [f"- {k}: {v}" for k, v in env.items()] + [""]
    md += [
        "All numbers are measured on this GPU, bf16 inputs, batch x length = 16384 tokens.",
        "Each row passed a parity check against the fp32 dense oracle before it was timed.",
        "Times are per-call medians of >= 20 samples; each sample is >= 2 ms of back-to-back calls between CUDA events.",
        "TFLOP/s uses 4*B*H*L^2*d for the forward (halved, plus the diagonal, for causal) and 3.5x that for fwd+bwd.",
        "`naive` is PyTorch's SDPA MATH backend, which materialises the L x L score table.",
        "",
    ]
    for (wl, causal, mode), grp in _groups(rows).items():
        folder = f"{'causal' if causal else 'non_causal'}/{wl}_{_slug(mode)}"
        md += [f"## {wl}, causal={causal}, {mode}", "", f"![dashboard]({folder}/benchmark_dashboard.png)", "",
               "TFLOP/s:", "", _table(grp, "tflops", ".1f"), "",
               "Median ms per call:", "", _table(grp, "median_ms", ".3f"), "",
               "Peak memory above inputs, MiB:", "", _table(grp, "peak_mib", ".1f"), ""]
        cfg = [r for r in grp if r["backend"] == "flashtile-triton" and r.get("triton_config")]
        if cfg:
            md += ["Autotuner choice (FlashTile):", ""] + [
                f"- L={r['L']}: " + "; ".join(f"{k}: `{v}`" for k, v in r["triton_config"].items()) for r in cfg] + [""]
    notes = [r for r in rows if r["note"]]
    if notes:
        md += ["## Rows that did not run", "", "| workload | causal | mode | L | backend | status | note |",
               "|---|---|---|---:|---|---|---|"]
        md += [f"| {r['workload']} | {r['causal']} | {r['mode']} | {r['L']} | {r['backend']} | {r['status']} | "
               f"{r['note'][:160].replace('|', '/')} |" for r in notes]
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def gpu_outputs(rows, bench_dir: pathlib.Path, env: dict | None):
    """Everything per GPU: figures and JSON per configuration, v1 logs, REPORT.md."""
    gpu = rows[0]["gpu"]
    for (wl, causal, mode), grp in _groups(rows).items():
        config_figures(grp, bench_dir / ("causal" if causal else "non_causal") / f"{wl}_{_slug(mode)}", gpu)
    for causal in (True, False):
        if any(r["causal"] == causal for r in rows):
            name = "causal_log.txt" if causal else "non_causal_log.txt"
            (bench_dir / name).write_text(v1_log(rows, causal, env), encoding="utf-8")
    gpu_report(rows, bench_dir / "REPORT.md", env)


def _best_sdpa(at):
    theirs = [r for r in at if r["backend"].startswith("sdpa")]
    return min(theirs, key=lambda r: r["median_ms"]) if theirs else None


def summary(run_dir: pathlib.Path):
    """Cross-GPU summary: FlashTile vs the fastest SDPA backend that ran, per configuration."""
    per_gpu = {}
    for p in sorted(run_dir.glob("*/benchmarks/bench_results.json")):
        per_gpu[p.parts[-3]] = json.loads(p.read_text())
    if not per_gpu:
        return
    md = ["# FlashTile results across GPUs", "",
          "Ratio = FlashTile Triton time / fastest PyTorch SDPA backend time for the same inputs "
          "(below 1.0 means FlashTile was faster). Both measured in the same process.", "",
          "![cross-GPU dashboard](cross_gpu_dashboard.png)", ""]
    for rows in per_gpu.values():
        md += [f"## {rows[0]['gpu']}", "",
               "| workload | causal | mode | L | FlashTile TFLOP/s | best SDPA | SDPA TFLOP/s | ratio | vs sdpa-flash "
               "| atomic-dQ TFLOP/s | atomic-dQ ratio |",
               "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        for (wl, causal, mode), grp in _groups(rows).items():
            for L in sorted({r["L"] for r in grp}):
                at = [r for r in grp if r["L"] == L and r["status"] == "ok"]
                ours = next((r for r in at if r["backend"] == "flashtile-triton"), None)
                atom = next((r for r in at if r["backend"] == "flashtile-atomic"), None)
                best = _best_sdpa(at)
                fl = next((r for r in at if r["backend"] == "sdpa-flash"), None)
                f = lambda r, k, fmt: format(r[k], fmt) if r else "-"
                md.append(
                    f"| {wl} | {causal} | {mode} | {L} | {f(ours, 'tflops', '.1f')} | "
                    f"{best['backend'] if best else '-'} | {f(best, 'tflops', '.1f')} | "
                    f"{format(ours['median_ms'] / best['median_ms'], '.2f') if ours and best else '-'} | "
                    f"{format(ours['median_ms'] / fl['median_ms'], '.2f') if ours and fl else '-'} | "
                    f"{f(atom, 'tflops', '.1f')} | "
                    f"{format(atom['median_ms'] / best['median_ms'], '.2f') if atom and best else '-'} |"
                )
        md.append("")
    (run_dir / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cross_gpu_dashboard(per_gpu, run_dir / "cross_gpu_dashboard.png")


def _short_gpu(name):
    return name.replace("NVIDIA ", "").replace(" Blackwell Server Edition", "")


def _length_label(L):
    return f"{L // 1024}K" if L >= 1024 else str(L)


def cross_gpu_dashboard(per_gpu: dict, path: pathlib.Path, workload="mha-d128"):
    plt = style.plt()
    color = style.COLORS["flashtile-triton"]
    panels, picks = {}, {}
    for mode, mode_name in (("fwd", "Forward"), ("fwd+bwd", "Forward + backward")):
        panels[mode_name] = []
        for rows in per_gpu.values():
            name = _short_gpu(rows[0]["gpu"])
            grp = [r for r in rows if r["workload"] == workload and r["causal"]
                   and r["mode"] == mode and r["status"] == "ok"]
            pts = []
            for L in sorted({r["L"] for r in grp}):
                at = [r for r in grp if r["L"] == L]
                ours = next((r for r in at if r["backend"] == "flashtile-triton"), None)
                best = _best_sdpa(at)
                if ours and best:
                    pts.append((L, ours, best))
                    picks.setdefault((name, mode_name), set()).add(best["backend"])
            if pts:
                panels[mode_name].append((name, pts))
    longest = max(L for lines in panels.values() for _, pts in lines for L, _, _ in pts)
    ends = [b["median_ms"] / o["median_ms"] for lines in panels.values() for _, pts in lines
            for L, o, b in pts if L == longest]
    common = Counter(b for s in picks.values() for b in s).most_common(1)[0][0]
    others = [f"{' or '.join(SDPA_NAMES.get(b, b) for b in sorted(s))} on {n} {m.lower()}"
              for (n, m), s in picks.items() if s != {common}]
    note = f"Fastest SDPA backend: {SDPA_NAMES.get(common, common)}"
    if others:
        note += f", except {'; '.join(others)}"
    headline = (f"At {_length_label(longest)} tokens FlashTile runs at "
                f"{min(ends):.2f}-{max(ends):.2f}× the speed of the fastest SDPA backend")
    subtitle = (f"{workload}, causal, bf16, batch x length = 16,384 tokens. {note}.\n"
                "Lines are medians; bands span p10-p90 of the timing samples; "
                "the dashed line is parity with the fastest SDPA.")
    labels = [f"{name}  {b['median_ms'] / o['median_ms']:.2f}×" for lines in panels.values()
              for name, pts in lines for _, o, b in pts[-1:]]
    label_w = max(style.text_width(t, style.NOTE) for t in labels) + 0.3
    fig, axes, _ = style.canvas(plt, len(panels), headline, subtitle, right_in=label_w,
                                gap_in=label_w + 0.8)
    top = 0
    for ax, (mode_name, lines) in zip(axes, panels.items()):
        for i, (name, pts) in enumerate(lines):
            xs = [L for L, _, _ in pts]
            ratio = [b["median_ms"] / o["median_ms"] for _, o, b in pts]
            # band: SDPA p10 against FlashTile p90, and the reverse
            high = [b["p90_ms"] / o["p10_ms"] for _, o, b in pts]
            ax.fill_between(xs, [b["p10_ms"] / o["p90_ms"] for _, o, b in pts], high, color=color,
                            alpha=0.13, linewidth=0)
            marker = style.MARKERS[i % len(style.MARKERS)]
            ax.plot(xs, ratio, color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor=style.SURFACE, markeredgewidth=1.3, zorder=3)
            ax.annotate(f"{name}  {ratio[-1]:.2f}×", (xs[-1], ratio[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", color=style.INK,
                        fontsize=style.NOTE, annotation_clip=False)
            top = max(top, *high)
        ax.axhline(1, color=style.INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ticks = sorted({L for _, pts in lines for L, _, _ in pts})
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [_length_label(L) for L in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.25, ticks[-1] * 1.25)
        ax.set_xlabel("Sequence length (tokens)", labelpad=8)
        style.panel_title(ax, mode_name)
    for ax in axes:
        ax.set_ylim(0, top * 1.07)
    axes[0].set_ylabel("× the fastest SDPA's speed", labelpad=10)
    style.save(fig, path)
    plt.close(fig)


def build(run_dir: pathlib.Path):
    for gpu_dir in sorted(p for p in run_dir.iterdir() if (p / "benchmarks" / "bench_results.json").exists()):
        rows = json.loads((gpu_dir / "benchmarks" / "bench_results.json").read_text())
        env_path = gpu_dir / "environment.json"
        env = json.loads(env_path.read_text()) if env_path.exists() else None
        gpu_outputs(rows, gpu_dir / "benchmarks", env)
    summary(run_dir)


if __name__ == "__main__":
    build(pathlib.Path(sys.argv[1]))
