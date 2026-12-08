"""Aggregate paired counts and render the Direction 1 pilot report."""
from collections import defaultdict
import json

INTERACTION_MODELS = ("Resonance", "MART")
PERTURB_FIELDS = ("n", "n_windows", "edited_tracks", "clean_sum", "corrupted_sum",
                  "worse_05", "worse_10", "shifted_over_0_1mm")


def aggregate(groups):
    inputs, outputs = defaultdict(list), defaultdict(list)
    for group in groups:
        key = (group["model"], group["weights"], group["mode"])
        outputs[key].append(group)
        for row in group["part_a"]:
            inputs[key + (row["noise"], row["severity"])].append(row)

    part_a = []
    for (model, weights, mode, noise, severity), rows in inputs.items():
        sums = {field: sum(row[field] for row in rows) for field in PERTURB_FIELDS}
        n, clean, corrupt = sums["n"], sums["clean_sum"], sums["corrupted_sum"]
        part_a.append(dict(model=model, weights=weights, mode=mode, noise=noise, severity=severity,
                           n=n, n_windows=sums["n_windows"], edited_tracks=sums["edited_tracks"],
                           clean_m=clean / n if n else None, corrupted_m=corrupt / n if n else None,
                           relative_pct=100 * (corrupt - clean) / clean if clean else None,
                           worse_5cm_pct=100 * sums["worse_05"] / n if n else None,
                           worse_10cm_pct=100 * sums["worse_10"] / n if n else None,
                           max_sample_shift_m=max(row["shift_max_m"] for row in rows) if n else None,
                           shifted_over_0_1mm=sums["shifted_over_0_1mm"]))

    part_b = []
    for (model, weights, mode), rows in outputs.items():
        total = sum(row["part_b"]["n_agents"] for row in rows)
        columns = rows[0]["part_b"]["sum_by_coupling"]
        col_s = {key: 100 * sum(row["part_b"]["sum_by_coupling"][key] for row in rows) / total
                 for key in columns}
        part_b.append(dict(model=model, weights=weights, mode=mode, n_agents=total,
                           clean_m=sum(row["clean_ade_sum"] for row in rows) / total,
                           col_s_pct=col_s))
    return {"part_a": part_a, "part_b": part_b}


def decision(config, groups, summary):
    goal = {(model, split, mode) for model in config["models"] for split in config["splits"]
            for mode in ("raw", "rad3", "cone")}
    observed = {(row["model"], row["split"], row["mode"]) for row in groups
                if row["weights"] == "released"}
    if config["max_scenes"] or len(config["splits"]) < 5 or len(config["models"]) < 3 or observed != goal:
        return {"part_a": "Chưa kết luận. Đây là lượt smoke hoặc dữ liệu chạy chưa đủ.", "part_b": None}

    published = [row for row in summary["part_a"] if row["weights"] == "released"]
    by_mode = {(row["model"], row["mode"], row["noise"], row["severity"]): row for row in published}
    peaks = {}
    for model in INTERACTION_MODELS:
        rows = [row for row in published if row["model"] == model and row["mode"] == "raw"
                and row["relative_pct"] is not None]
        peaks[model] = max(rows, key=lambda row: row["relative_pct"])
    peak = max(peaks.values(), key=lambda row: row["relative_pct"])
    relative = peak["relative_pct"]
    cone = by_mode[peak["model"], "cone", peak["noise"], peak["severity"]]
    protected = all(row["shifted_over_0_1mm"] == 0 for row in published
                    if row["mode"] == "cone" or row["model"] == "MoFlow")
    if relative >= 15 and protected and cone["relative_pct"] < 5:
        outcome = "GO mạnh" if relative >= 30 else "GO"
    elif relative < 5 and protected:
        outcome = "NO-GO"
    else:
        outcome = "Chưa ngã ngũ"

    gaps = {}
    for row in summary["part_b"]:
        if row["model"] in INTERACTION_MODELS and row["mode"] == "raw" and row["weights"] == "released":
            cols = row["col_s_pct"]
            gaps[row["model"]] = {"raw_gt_pp": abs(cols["raw"] - cols["gt"]),
                                  "oracle_gt_pp": abs(cols["gt_oracle"] - cols["gt"])}
    supports = all(gap["oracle_gt_pp"] <= 0.5 and gap["oracle_gt_pp"] < gap["raw_gt_pp"] for gap in gaps.values())
    details = ", ".join(f"{model} {peak['relative_pct']:+.2f}% ({peak['severity']})"
                        for model, peak in peaks.items())
    return {
        "outcome": outcome,
        "raw_peaks": peaks,
        "part_a": f"{outcome}. Mức tăng lớn nhất trên lưới nhiễu của hai model là {details}. "
                  f"Mode cone ở điều kiện có mức tăng lớn nhất thay đổi {cone['relative_pct']:+.2f}%.",
        "part_b": ("GT-oracle gần GT hơn raw, với chênh lệch tối đa 0,5 điểm phần trăm ở cả hai model."
                   if supports else "GT-oracle chưa đạt tiêu chí gần GT ở cả hai model."),
        "part_b_gaps": gaps,
        "locality_under_0_1mm": protected,
    }


def fmt(value, decimals=3):
    return f"{value:.{decimals}f}" if value is not None else "—"


def markdown(result):
    summary = result["pooled"]
    conclusion = result["decision"]
    lines = ["# Direction 1 Pilot", "", "## Kết luận", "", f"- Part A. {conclusion['part_a']}"]
    if conclusion["part_b"]:
        lines.append(f"- Part B. {conclusion['part_b']}")
        for model, gaps in conclusion["part_b_gaps"].items():
            lines.append(f"  - {model}. |raw − GT| = {gaps['raw_gt_pp']:.2f} đpt, "
                         f"|oracle − GT| = {gaps['oracle_gt_pp']:.2f} đpt.")
        if not conclusion["locality_under_0_1mm"]:
            lines.append("- Ít nhất một kiểm tra ở mode cone hoặc MoFlow vượt sai số 0,1 mm.")
    lines += [
        "",
        "Các bảng gộp theo số agent-window. JSON có thống kê riêng từng split. "
        "Mode rad3 dùng bán kính 3 m, mode cone dùng kinematic interaction neighborhood.",
        "",
        "## Part A · Nhiễu quan sát",
        "",
        "Mỗi window chọn một agent bằng seed cố định. Hai cột ADE dùng cùng agent và GT. "
        "S2/S3 chỉ lấy window gây nhiễu được. Cột Dịch mẫu là khoảng dịch lớn nhất trên các sample và bước dự báo.",
        "",
        "| Model | Weight | Mode | Nhiễu | Mức | N áp dụng / N window | Clean (m) | Nhiễu (m) | Δ (%) | Tệ hơn >5 cm (%) | >10 cm (%) | Dịch mẫu (m) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["part_a"]:
        lines.append(f"| {row['model']} | {row['weights']} | {row['mode']} | {row['noise']} | "
                     f"{row['severity']} | {row['n']}/{row['n_windows']} | {fmt(row['clean_m'])} | "
                     f"{fmt(row['corrupted_m'])} | {fmt(row['relative_pct'], 2)} | "
                     f"{fmt(row['worse_5cm_pct'], 2)} | {fmt(row['worse_10cm_pct'], 2)} | "
                     f"{fmt(row['max_sample_shift_m'], 6)} |")
    lines += [
        "", "## Part B · Col-S trên dữ liệu sạch", "",
        "Col-S tính theo tỷ lệ agent × window × slot có ít nhất một khoảng cách dưới 0,2 m, "
        "sau khi áp dụng cùng bộ lọc nhóm cho cả sáu cột. Random là trung bình 5 lần ghép. "
        "GT-oracle chỉ xếp hạng ADE của từng agent.",
        "",
        "| Model | Weight | Mode | N agent-window | minADE20 (m) | GT (%) | Raw (%) | Random (%) | GT-oracle (%) | Hungarian 1 lượt (%) | HSC 2 lượt (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["part_b"]:
        cols = row["col_s_pct"]
        values = " | ".join(fmt(cols[key], 2) for key in ("gt", "raw", "random", "gt_oracle", "hungarian_1", "hsc_2"))
        lines.append(f"| {row['model']} | {row['weights']} | {row['mode']} | {row['n_agents']} | "
                     f"{fmt(row['clean_m'])} | {values} |")
    return "\n".join(lines) + "\n"


def write_reports(result, out):
    result["pooled"] = aggregate(result["groups"])
    result["by_split"] = {
        split: aggregate([row for row in result["groups"] if row["split"] == split])
        for split in result["config"]["splits"]
    }
    result["decision"] = decision(result["config"], result["groups"], result["pooled"])
    out.mkdir(parents=True, exist_ok=True)
    for suffix, contents in (("json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)),
                             ("md", markdown(result))):
        target = out / f"pilot_results.{suffix}"
        temp = target.with_suffix(f".{suffix}.tmp")
        temp.write_text(contents, encoding="utf-8")
        temp.replace(target)
