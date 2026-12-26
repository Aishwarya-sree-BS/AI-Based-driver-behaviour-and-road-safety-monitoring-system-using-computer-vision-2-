"""Compares detections with the ground truth and writes the performance matrix.

Usage:
    python score.py --truth truth_test1.csv --pred results\\test1_events.csv
    python score.py --truth truth.csv --pred results\\ours_events.csv other_events.csv --names Ours Other
"""
import argparse
import csv
import datetime
import html
import os

import config as C

TYPES = ["drowsiness", "yawning", "head_distraction", "gaze_distraction", "phone_usage"]


def load_events(path):
    """Reads a CSV with the columns event_type, start_s, end_s (and optionally alert_s)."""
    events = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            etype = (row.get("event_type") or "").strip()
            try:
                start, end = float(row["start_s"]), float(row["end_s"])
            except (KeyError, TypeError, ValueError):
                continue
            if not etype:
                continue
            try:
                alert = float(row["alert_s"])
            except (KeyError, TypeError, ValueError):
                alert = start
            events.append(dict(type=etype, start=start, end=max(end, start), alert=alert))
    return events


def iou(a, b):
    """How much two time intervals overlap (0 = not at all, 1 = identical)."""
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = (a["end"] - a["start"]) + (b["end"] - b["start"]) - inter
    return inter / union if union > 0 else 0.0


def match(truth, pred, threshold):
    """Pairs each true event with at most one detection (best overlap first)."""
    pairs = sorted(((iou(t, p), ti, pi) for ti, t in enumerate(truth) for pi, p in enumerate(pred)),
                   reverse=True)
    used_t, used_p, matched = set(), set(), []
    for score, ti, pi in pairs:
        if score <= 0 or score < threshold:
            break
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matched.append((ti, pi))
    return matched


def merge(intervals):
    merged = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def total(intervals):
    return sum(e - s for s, e in intervals)


def overlap(a, b):
    i = j = 0
    length = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            length += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return length


def ratio(n, d):
    return n / d if d else None


def score_system(truth, pred, threshold):
    """Returns one row of results per detection type, plus an 'ALL TYPES' row."""
    extra = sorted({e["type"] for e in truth + pred} - set(TYPES))
    rows, all_delays = {}, []
    for etype in TYPES + extra:
        t = [e for e in truth if e["type"] == etype]
        p = [e for e in pred if e["type"] == etype]
        pairs = match(t, p, threshold)
        tp = len(pairs)
        fn, fp = len(t) - tp, len(p) - tp
        delays = [p[pi]["alert"] - t[ti]["start"] for ti, pi in pairs]
        all_delays += delays
        t_int = merge([(e["start"], e["end"]) for e in t])
        p_int = merge([(e["start"], e["end"]) for e in p])
        inter = overlap(t_int, p_int)
        rows[etype] = dict(gt=len(t), pred=len(p), tp=tp, fn=fn, fp=fp,
                           precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                           f1=ratio(2 * tp, 2 * tp + fp + fn),
                           delay=sum(delays) / len(delays) if delays else None,
                           time_recall=ratio(inter, total(t_int)),
                           time_precision=ratio(inter, total(p_int)))
    tp = sum(r["tp"] for r in rows.values())
    fn = sum(r["fn"] for r in rows.values())
    fp = sum(r["fp"] for r in rows.values())
    rows["ALL TYPES"] = dict(gt=len(truth), pred=len(pred), tp=tp, fn=fn, fp=fp,
                             precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                             f1=ratio(2 * tp, 2 * tp + fp + fn),
                             delay=sum(all_delays) / len(all_delays) if all_delays else None,
                             time_recall=None, time_precision=None)
    return rows


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def secs(x):
    return "n/a" if x is None else f"{x:.1f}s"


def print_table(name, rows):
    print(f"\n=== {name} ===")
    print(f"{'Detection':18s}{'True':>6s}{'Found':>7s}{'Missed':>8s}{'False':>7s}"
          f"{'Recall':>8s}{'Precision':>11s}{'F1':>6s}{'Delay':>8s}")
    for etype, r in rows.items():
        print(f"{etype:18s}{r['gt']:6d}{r['tp']:7d}{r['fn']:8d}{r['fp']:7d}"
              f"{pct(r['recall']):>8s}{pct(r['precision']):>11s}{pct(r['f1']):>6s}{secs(r['delay']):>8s}")


def write_csv(path, systems):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "detection", "true_events", "detected_events", "found_TP", "missed_FN",
                         "false_alarms_FP", "recall", "precision", "f1", "avg_delay_s",
                         "time_recall", "time_precision"])
        for name, rows in systems:
            for etype, r in rows.items():
                def num(v):
                    return "" if v is None else f"{v:.3f}"
                writer.writerow([name, etype, r["gt"], r["pred"], r["tp"], r["fn"], r["fp"],
                                 num(r["recall"]), num(r["precision"]), num(r["f1"]), num(r["delay"]),
                                 num(r["time_recall"]), num(r["time_precision"])])


def write_html(path, truth_path, systems, threshold):
    def bar(v):
        width = 0 if v is None else round(v * 100)
        return f'<div class="bar"><div style="width:{width}%"></div></div>'

    css = ("body{font-family:Segoe UI,Arial,sans-serif;background:#102C50;color:#fff;margin:30px}"
           "h1{color:#45DDE0}h2{color:#79BDF5;margin-top:32px}"
           "table{border-collapse:collapse;width:100%;background:#174775}"
           "th{background:#21618A;text-align:left}th,td{padding:8px 12px;border-bottom:1px solid #2F6F9F}"
           "tr.total td{font-weight:bold;background:#1A4470}"
           ".bar{background:#0E2744;height:6px;border-radius:3px;margin-top:4px;min-width:80px}"
           ".bar div{background:#24C6D2;height:6px;border-radius:3px}"
           ".note{color:#B7CCE0;font-size:13px;margin-top:24px;line-height:1.6}")
    out = ["<html><head><meta charset='utf-8'><title>DRIVEGUARD AI benchmark</title>"
           "<style>" + css + "</style></head><body>",
           "<h1>DRIVEGUARD AI &ndash; Performance metrics</h1>",
           f"<p>Ground truth: <b>{html.escape(os.path.basename(truth_path))}</b> &nbsp;|&nbsp; "
           f"match rule: overlap (IoU) &ge; {threshold:g} &nbsp;|&nbsp; "
           f"created {datetime.datetime.now():%Y-%m-%d %H:%M}</p>"]

    if len(systems) > 1:
        out.append("<h2>Comparison (F1 score per detection)</h2><table><tr><th>Detection</th>")
        for name, _ in systems:
            out.append(f"<th>{html.escape(name)}</th>")
        out.append("</tr>")
        for etype in systems[0][1]:
            cls = ' class="total"' if etype == "ALL TYPES" else ""
            out.append(f"<tr{cls}><td>{html.escape(etype)}</td>")
            for _, rows in systems:
                out.append(f"<td>{pct(rows[etype]['f1'])}{bar(rows[etype]['f1'])}</td>")
            out.append("</tr>")
        out.append("</table>")

    for name, rows in systems:
        out.append(f"<h2>{html.escape(name)}</h2><table><tr><th>Detection</th><th>True events</th>"
                   "<th>Found (TP)</th><th>Missed (FN)</th><th>False alarms (FP)</th>"
                   "<th>Recall</th><th>Precision</th><th>F1</th><th>Avg delay</th></tr>")
        for etype, r in rows.items():
            cls = ' class="total"' if etype == "ALL TYPES" else ""
            out.append(f"<tr{cls}><td>{html.escape(etype)}</td><td>{r['gt']}</td><td>{r['tp']}</td>"
                       f"<td>{r['fn']}</td><td>{r['fp']}</td>"
                       f"<td>{pct(r['recall'])}{bar(r['recall'])}</td>"
                       f"<td>{pct(r['precision'])}{bar(r['precision'])}</td>"
                       f"<td>{pct(r['f1'])}{bar(r['f1'])}</td><td>{secs(r['delay'])}</td></tr>")
        out.append("</table>")

    out.append("<p class='note'><b>How to read this.</b> A detection is <b>found</b> when it overlaps a true "
               "event enough in time; a true event with no matching detection is <b>missed</b>; a detection "
               "with no true event is a <b>false alarm</b>. <b>Recall</b> = found / true events. "
               "<b>Precision</b> = found / all detections. <b>F1</b> combines both. <b>Avg delay</b> = how long "
               "after the true event started the alert was raised. n/a = not enough data "
               "(for example no true events of that type in the video).</p></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(out))


def main():
    parser = argparse.ArgumentParser(description="Score detections against the ground truth.")
    parser.add_argument("--truth", required=True, help="ground-truth CSV (event_type,start_s,end_s)")
    parser.add_argument("--pred", nargs="+", required=True, help="one or more detection CSV files")
    parser.add_argument("--names", nargs="+", help="a name for each --pred file (e.g. Ours Other)")
    parser.add_argument("--iou", type=float, default=0.3, help="minimum overlap to count as found (default 0.3)")
    parser.add_argument("--out", default="benchmark", help="name of the report files (default: benchmark)")
    parser.add_argument("--open", action="store_true", help="open the HTML report when finished")
    args = parser.parse_args()

    for path in [args.truth] + args.pred:
        if not os.path.exists(path):
            print("File not found:", path)
            return
    names = args.names or [os.path.splitext(os.path.basename(p))[0].replace("_events", "") for p in args.pred]
    if len(names) != len(args.pred):
        print("Give one --names entry for each --pred file.")
        return

    truth = load_events(args.truth)
    if not truth:
        print("The ground-truth file has no valid rows. It needs the columns: event_type,start_s,end_s")
        return

    systems = []
    for name, path in zip(names, args.pred):
        systems.append((name, score_system(truth, load_events(path), args.iou)))
        print_table(name, systems[-1][1])

    out_dir = os.path.join(C.BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{args.out}_scores.csv")
    html_path = os.path.join(out_dir, f"{args.out}_report.html")
    write_csv(csv_path, systems)
    write_html(html_path, args.truth, systems, args.iou)
    print("\nSaved:")
    print("  ", csv_path)
    print("  ", html_path)
    if args.open and hasattr(os, "startfile"):
        os.startfile(html_path)


if __name__ == "__main__":
    main()