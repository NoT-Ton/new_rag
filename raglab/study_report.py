"""Rebuild tables, clustered intervals and figures from saved study records only."""
from __future__ import annotations

import itertools
import pandas as pd

from .core import read_jsonl, write_json
from .evaluation import paired_bootstrap
from .study_data import paths, load_snapshot
from .study_types import MAIN_METHODS, ABLATIONS, encode


def summarize(root, *, require_complete=True):
    data, out = paths(root)
    snapshot = load_snapshot(root)
    rows = read_jsonl(out / "results.jsonl")
    main = [r for r in rows if r["method"] in MAIN_METHODS]
    expected = {(q["question_id"], m) for q in snapshot["questions"] for m in MAIN_METHODS}
    observed = [(r["question_id"], r["method"]) for r in main]
    complete = len(observed) == 450 and len(set(observed)) == 450 and set(observed) == expected
    if require_complete and not complete:
        raise ValueError(f"Main study incomplete: {len(observed)}/450; no final recommendation")
    if not rows:
        raise ValueError("No saved results")
    flat = []
    references = {q["question_id"]: q for q in snapshot["questions"]}
    for r in rows:
        item = {k: r[k] for k in ("question_id", "conversation_id", "turn_index", "split", "category", "grounding",
            "group_id", "method", "resolved_query", "elapsed_seconds", "estimated_uncached_seconds", "history_tokens", "context_tokens")}
        item.update(r["metrics"])
        item.update(r["ai_grade"])
        item.update({k: v for k, v in r["usage"].items() if k != "events"})
        item.update(Question=r["question"], ReferenceAnswer=references[r["question_id"]]["reference_answer"],
            Answer=r["answer"]["answer"], history=encode(r["history_visible"]), memory=encode(r["memory"]),
            citations=encode(r["answer"]["citations"]), history_citations=encode(r["answer"]["history_citations"]),
            citation_validation_errors=encode(r.get("citation_validation_errors",[])),
            judge_cost_usd=r["judge_usage"]["paid_cost_usd"], verification_status="ai_verified", human_reviewed=False)
        flat.append(item)
    frame = pd.DataFrame(flat)
    main_frame = frame[frame.method.isin(MAIN_METHODS)]
    main_frame.to_csv(out / "main_answers.csv", index=False, encoding="utf-8-sig")
    frame[~frame.method.isin(MAIN_METHODS)].to_csv(out / "ablation_answers.csv", index=False, encoding="utf-8-sig")
    metrics = ["correctness_completeness_0_4", "recall@5", "recall@10", "ndcg@5", "ndcg@10", "context_facet_coverage",
        "context_evidence_recall", "context_complete_evidence", "history_accuracy", "citation_support_fraction",
        "unsupported_claims", "insufficient_response_correct"]
    summary = []
    for (split, method), group in frame.groupby(["split", "method"]):
        item = {"split": split, "method": method, "questions": len(group),
            "latency_p50_seconds": float(group.elapsed_seconds.quantile(.5)),
            "latency_p95_seconds": float(group.elapsed_seconds.quantile(.95)),
            "estimated_uncached_p50_seconds": float(group.estimated_uncached_seconds.quantile(.5)),
            "estimated_uncached_p95_seconds": float(group.estimated_uncached_seconds.quantile(.95)),
            "api_calls": int(group.api_calls.sum()), "cache_hits": int(group.cache_hits.sum()),
            "paid_cost_usd": float(group.paid_cost_usd.sum()), "logical_cost_usd": float(group.logical_cost_usd.sum()),
            "judge_cost_usd": float(group.judge_cost_usd.sum())}
        for metric in metrics:
            valid = group[metric].dropna()
            item[metric] = float(valid.mean()) if len(valid) else None
            item[metric + "_n"] = len(valid)
        summary.append(item)
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    from .database import open_store
    ledger = open_store(root).ledger("preparation-v1")
    ledger_frame = pd.DataFrame(ledger)
    ledger_frame.groupby(["phase", "status"]).agg(calls=("cost", "size"), cost_usd=("cost", "sum")).to_csv(
        out / "cost_by_phase.csv", encoding="utf-8-sig")
    write_json(out / "cost_summary.json", {
        "batch": "preparation-v1", "completed_cost_usd": sum(float(c["cost"]) for c in ledger if c["status"] == "ok"),
        "retained_reservations_usd": sum(float(c["cost"]) for c in ledger if c["status"] != "ok"),
        "preparation_cost_usd": sum(float(c["cost"]) for c in ledger if c["status"] == "ok" and c["phase"] not in {"study_answer", "study_judge"}),
        "experiment_api_cost_usd": sum(float(c["cost"]) for c in ledger if c["status"] == "ok" and c["phase"] == "study_answer"),
        "grading_cost_usd": sum(float(c["cost"]) for c in ledger if c["status"] == "ok" and c["phase"] == "study_judge"),
        "includes_failed_validation_calls": True})
    frame.groupby(["split", "method", "category"])[metrics].mean().to_csv(out / "by_category.csv", encoding="utf-8-sig")
    comparisons = []
    pairs = [("test", a, b) for a,b in itertools.combinations(MAIN_METHODS, 2)]
    pairs += [("dev", "M1" if m.startswith("M1") else "M2", m) for m in ABLATIONS]
    pairs += [("dev", m, m+"_no_history") for m in MAIN_METHODS]
    for split, a, b in pairs:
        ar = [r for r in flat if r["split"] == split and r["method"] == a]
        br = [r for r in flat if r["split"] == split and r["method"] == b]
        shared = {r["question_id"] for r in ar} & {r["question_id"] for r in br}
        if not shared:
            continue
        comparisons.append({"split": split, "method": a, "baseline": b, "metric": "correctness_completeness_0_4",
            **paired_bootstrap([r for r in ar if r["question_id"] in shared], [r for r in br if r["question_id"] in shared],
                "correctness_completeness_0_4", seed=snapshot["seed"])})
    write_json(out / "comparisons.json", comparisons)
    recommendation = {"status": "incomplete", "method": None, "main_answers": len(main), "human_reviewed": False}
    if complete:
        test = [s for s in summary if s["split"] == "test" and s["method"] in MAIN_METHODS]
        best = max(test, key=lambda s: s["correctness_completeness_0_4"])
        tied = [best["method"]]
        for other in test:
            if other["method"] == best["method"]:
                continue
            ci = paired_bootstrap([r for r in flat if r["split"] == "test" and r["method"] == best["method"]],
                [r for r in flat if r["split"] == "test" and r["method"] == other["method"]], "correctness_completeness_0_4", seed=snapshot["seed"])
            if ci["ci95_low"] <= 0 <= ci["ci95_high"]:
                tied.append(other["method"])
        chosen = min([s for s in test if s["method"] in tied], key=lambda s: (s["logical_cost_usd"], s["estimated_uncached_p50_seconds"]))
        recommendation.update(status="ai_evaluated", method=chosen["method"], statistically_unresolved_methods=tied,
            decision_status="awaiting_user_review", automatic_web_selection=False,
            quality_superiority_demonstrated=len(tied)==1,
            rationale="AI score; unresolved 95% clustered interval uses logical cost then estimated uncached latency")
    write_json(out / "recommendation.json", recommendation)
    profiles = {
        "B0": {"advantages":["โครงสร้างเรียบง่าย ค้นด้วย cosine โดยไม่ต้องดูแลบัญชีศัพท์", "ใช้เป็นจุดอ้างอิงสำหรับเทียบต้นทุนและความถูกต้อง"],
            "limitations":["อาจค้นแนวคิดใกล้เคียงแต่ผิดศัพท์หรือสูตร", "ไม่ได้จัดชุดหลักฐานตามประเด็นคำถามโดยตรง"]},
        "M1": {"advantages":["ใช้ศัพท์และสัญลักษณ์จากบัญชีที่ตรวจแล้วช่วยจัดอันดับ", "ตรวจย้อนกลับได้จากน้ำหนัก BM25 และ term coverage"],
            "limitations":["ต้องจัดทำและดูแลบัญชีศัพท์", "คุณภาพขึ้นกับการตัดคำ คำพ้อง และศัพท์ที่ครอบคลุม; ศัพท์ใหม่อาจไม่ได้ประโยชน์"]},
        "M2": {"advantages":["แสดงประเด็นและชุดหลักฐานประกอบที่เลือกได้", "เชื่อมสูตร ตาราง และบริบทประกอบภายใต้งบเดียวกัน"],
            "limitations":["มีขั้นแยกคำถามและประเมินหลักฐาน จึงมี API calls เพิ่ม", "คะแนน coverage จาก AI อาจผิด และ greedy ต่อ token อาจเลือกข้อความสั้นที่ไม่ตอบครบ"]}}
    for method, profile in profiles.items():
        profile["test_metrics"] = next((s for s in summary if s["split"]=="test" and s["method"]==method),None)
        profile["answer_citation_error_cases"] = sum(bool(r.get("citation_validation_errors")) for r in main if r["method"]==method and r["split"]=="test")
        profile["interpretation"] = "ข้อดีข้อเสียด้านการออกแบบต้องพิจารณาร่วมกับผล test และตัวอย่างคำตอบ; ไม่ถือว่าความซับซ้อนรับประกันคุณภาพ"
    write_json(out / "method_profiles.json", profiles)
    errors = sorted(main, key=lambda r: (r["ai_grade"]["correctness_completeness_0_4"], -r["ai_grade"]["unsupported_claims"]))[:12]
    write_json(out / "error_examples.json", [{"question_id": r["question_id"], "method": r["method"],
        "question": r["question"], "reference": references[r["question_id"]], "answer": r["answer"],
        "evaluation": r["ai_grade"], "context": r["context"], "history": r["history_visible"]} for r in errors])
    plot(out, summary_frame)
    report = ["# ผลทดลอง RAG 3 วิธี", "", f"รอบหลัก: {len(main)}/450 คำตอบ; ชุดอ้างอิง 150 Q/A; สถานะ AI verified (ยังไม่มีคะแนนจากมนุษย์)", "",
        "ประเมิน test 120 คู่แยกจาก dev 30 คู่ ใช้คำตอบจริงก่อนหน้าของแต่ละวิธี เก็บข้อมูลใน PostgreSQL แยก run/method/conversation",
        "ข้อเท็จจริงและเฉลยอ้างเฉพาะหนังสือ PDF 10 ไฟล์ที่ได้รับอนุมัติ ไม่มีการค้นเว็บหรือเติมเอกสารภายนอก; เคส memory อ้างข้อมูลผู้ใช้ในบทสนทนาทดสอบแยกเป็นเลขเทิร์น",
        "", "ตัวเลือกเบื้องต้นจากเกณฑ์คะแนน/ต้นทุน AI: " + (recommendation["method"] or "ยังสรุปไม่ได้เพราะผลไม่ครบ"),
        "ผู้ใช้จะตรวจข้อดีข้อเสียและคำตอบจริงก่อนเลือกวิธีสำหรับเว็บ ไม่มีการเลือกหรือนำขึ้นเว็บอัตโนมัติ", "",
        "ผลต่างคะแนนใช้ paired bootstrap 5,000 รอบ สุ่มเป็นกลุ่มบทสนทนาหรือหลักฐานร่วม; ค่า recall/nDCG ไม่นับคำถาม history-only และ unanswerable",
        "", "ข้อจำกัด: AI ผู้สร้าง/ตรวจเฉลยและผู้ประเมินใช้โมเดลตระกูลเดียวกัน จึงอาจมีอคติร่วมกัน; ไม่ใช่ผลยืนยันโดยผู้เชี่ยวชาญมนุษย์ "
        "gold evidence อาจไม่ครอบคลุมหลักฐานทางเลือกที่ถูกต้องทุกชิ้น; latency ก่อนหัก cache เป็นค่าประมาณ ไม่ใช่ benchmark แบบ cold API; "
        "corpus ผ่านการยอมรับแบบรวมตามคำสั่งผู้ใช้ ยังเก็บคำเตือน OCR เดิมไว้", "",
        "ไฟล์หลัก: questions.csv, main_answers.csv, ablation_answers.csv, summary.csv, by_category.csv, comparisons.json, error_examples.json และ comparison.png"]
    for method, profile in profiles.items():
        report.extend(["", f"## {method}", "ข้อดี: " + "; ".join(profile["advantages"]),
            "ข้อจำกัด: " + "; ".join(profile["limitations"])])
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {"complete": complete, "main_answers": len(main), "ablation_answers": len(rows)-len(main), "recommendation": recommendation}


def plot(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = summary[(summary.split == "test") & summary.method.isin(MAIN_METHODS)]
    if selected.empty:
        selected = summary[(summary.split == "dev") & summary.method.isin(MAIN_METHODS)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(axes, ["correctness_completeness_0_4", "logical_cost_usd", "estimated_uncached_p50_seconds"],
        ["AI correctness/completeness (0-4)", "API cost before cache (USD)", "Estimated uncached p50 (seconds)"]):
        ax.bar(selected.method, selected[key], color=["#64748b", "#0891b2", "#8b5cf6"][:len(selected)])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylim(0,4)
    fig.suptitle("AI-evaluated Thai textbook RAG — " + ("test" if any(selected.split == "test") else "development"))
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
