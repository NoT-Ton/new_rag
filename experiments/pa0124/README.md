# PA0124 experiments

รันคำสั่งจากโฟลเดอร์หลักของ repo ใช้ Python 3.11 ขึ้นไปและติดตั้งแพ็กเกจของโปรเจกต์ด้วย `python -m pip install -e .` ข้อมูลใน `data/` และผลรันใน `outputs/` กับ `.tmp/` ใช้ชุดที่เก็บไว้ในเครื่อง ส่วนชุดคำถามเดิมและผล study_v2 ที่เก็บถาวรอยู่ใน [research_artifacts](../../research_artifacts/experiments/study_v2/).

| งาน | จุดเริ่ม |
| --- | --- |
| ทดลองซ้ำด้วย DR, LAHR และ LRR บนคำถามฉบับแก้ 200 ข้อ | [revised200/run_experiment.py](revised200/run_experiment.py) |
| วัดเวลา LRR แบบ 8 workers บน held-out เดิม 120 ข้อ | [lrr_latency/run_latency.py](lrr_latency/run_latency.py) |
| คำนวณผล retrieval ของคำถามเดิมที่เข้าเกณฑ์ 158 ข้อ | [retrieval/recompute_saved158.py](retrieval/recompute_saved158.py) |
| เปรียบเทียบแบบ paired bootstrap ครบสามคู่บน held-out 96 ข้อ | [retrieval/bootstrap_heldout_pairs.py](retrieval/bootstrap_heldout_pairs.py) |

## ทดลองซ้ำ 200 คำถามฉบับแก้

ใช้ [freeze_reviewed_cases.py](revised200/freeze_reviewed_cases.py) กับ `.tmp/pa0124_hard_questions_v1_20261115/review_data.json` เพื่อสร้างชุดคำถามและข้อมูลแก้รูปแบบข้อความอ้างอิงในโฟลเดอร์ผลรัน ชุดข้อมูลที่ใช้รันประกอบด้วย `snapshot.json`, `evaluation_questions.json` และ `gold_quote_format_overlay.json` ตัวรันตรวจ run lock และ snapshot เดิมของ study_v2 รวมถึง corpus, vector index, glossary และ tokenizer ในเครื่อง

```sh
python experiments/pa0124/revised200/freeze_reviewed_cases.py --outdir outputs/pa0124-revised200-repeat
python experiments/pa0124/revised200/run_experiment.py --prepare-only --outdir outputs/pa0124-revised200-repeat
python experiments/pa0124/revised200/run_experiment.py --run --outdir outputs/pa0124-revised200-repeat
```

`--run` ใช้ OpenRouter และมีค่าใช้จ่าย เมื่อรันเสร็จให้ส่ง `results.jsonl` และ `snapshot.json` ในโฟลเดอร์รันให้ [analyze_results.py](revised200/analyze_results.py) พร้อม `--output-dir` สำหรับผลสรุป ชุดนี้มีคำถามที่เข้าเกณฑ์ retrieval 180 ข้อ

## วัดเวลา LRR แบบ 8 workers

```sh
python experiments/pa0124/lrr_latency/run_latency.py --prepare-only --outdir outputs/pa0124-lrr8-repeat
python experiments/pa0124/lrr_latency/run_latency.py --run --outdir outputs/pa0124-lrr8-repeat
python experiments/pa0124/lrr_latency/analyze_latency.py --run-dir outputs/pa0124-lrr8-repeat
python experiments/pa0124/lrr_latency/compare_retrieval.py --run-dir outputs/pa0124-lrr8-repeat
```

ตัววิเคราะห์ใช้ผล LRR4 เดิมจาก `outputs/study_v2/final_projection/results.jsonl` และข้อมูลคำตอบของรอบ LRR8 ที่รันเสร็จแล้ว `--run` ใช้ OpenRouter และมีค่าใช้จ่าย เวลา LRR4 กับ LRR8 มาจากคนละรอบที่เงื่อนไขของ backend, cache และงาน grading ต่างกัน

## คำนวณผล retrieval และ paired bootstrap จากผลที่บันทึกไว้

ใช้ผลจัดอันดับเดิมจาก archive, `data/corpus.json`, ผล LRR8 ใน `outputs/lrr_latency_8w_20261115/` และไฟล์แก้รูปแบบข้อความอ้างอิงจากรอบ 200 คำถามฉบับแก้ ขั้นตอนด้านล่างอ่านผลจัดอันดับที่บันทึกไว้โดยไม่เรียก API

1. รัน [recompute_retrieval.py](retrieval/recompute_retrieval.py) เพื่อสร้างผลอ้างอิงจาก archive ใน `outputs/review_pa0124_20261105/analysis/`
2. รัน [compare_retrieval.py](lrr_latency/compare_retrieval.py) กับ LRR8 เดิมเพื่อสร้าง `non_latency_per_question.csv` ถ้ายังไม่มี แล้วรัน [recompute_all_pair_intervals.py](retrieval/recompute_all_pair_intervals.py) และ [recompute_updated_intervals.py](retrieval/recompute_updated_intervals.py) ตามลำดับเพื่อคำนวณช่วงอ้างอิงก่อนแก้รูปแบบข้อความอ้างอิง
3. รัน [audit_gold_reachability.py](revised200/audit_gold_reachability.py) โดยส่ง `outputs/pa0124_hard_rerun_20261115/evaluation_questions.json` และ `--historical-compare` เพื่อสร้าง `historical_format_comparison.json` ใน `.tmp/pa0124_hard_rerun_20261115/`
4. รัน `python experiments/pa0124/retrieval/recompute_saved158.py` เพื่อคำนวณผลสำหรับคำถามเดิมที่เข้าเกณฑ์ 158 ข้อ ผลรายข้อและกลุ่ม held-out จะอยู่ใน `.tmp/pa0124_quoteformat_v9_20261115/`
5. รัน `python experiments/pa0124/retrieval/bootstrap_heldout_pairs.py` เพื่อดูผลทั้งสามคู่เป็น JSON หรือระบุไฟล์ด้วย `--metrics` และ `--clusters` หากใช้ผลที่อยู่คนละตำแหน่ง

Bootstrap ใช้ 96 ข้อใน 62 กลุ่ม สุ่ม 10,000 รอบด้วย seed `20261004` และใช้ชุดสุ่มเดียวกันทั้งสามคู่ ช่วง 95% เป็นรายคู่และรายตัวชี้วัดโดยไม่มีการปรับสำหรับการเปรียบเทียบหลายครั้ง
