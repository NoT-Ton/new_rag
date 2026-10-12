"""Meaningful offline fixtures for separate, high-precision repetition flags."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.study_v2.report import answer_repetition_diagnostics


def main():
    thai = ("การประเมินความเชื่อมั่นของเครื่องมือวิจัยต้องพิจารณาความสม่ำเสมอของผลการวัด "
            "ผู้วิจัยควรเลือกวิธีที่เหมาะสมกับลักษณะข้อคำถามและกลุ่มตัวอย่าง "
            "เมื่อรายงานค่าที่คำนวณได้ต้องอธิบายเงื่อนไขและข้อจำกัดของการตีความให้ครบถ้วน")
    english = ("The researcher should examine the consistency of the measurement and document the conditions "
               "under which the instrument was used. A complete interpretation must identify the sample, "
               "limitations, and evidence supporting each conclusion.")
    fixtures = {
        "duplicated_thai_paragraph": (thai + "\n\n" + thai, True),
        "duplicated_english_paragraph": (english + "\n\n" + english, True),
        "long_fragment_inside_one_paragraph": ("คำอธิบายก่อน " + thai + " ข้อจำกัดเพิ่มเติม " + thai + " จบคำตอบ", True),
        "different_chunk_citations": (thai + " [abcdef0123456789.p0001.u.c000]\n\n" +
                                      thai + " [abcdef0123456789.p0002.u.c001]", True),
        "same_variables_many_times": ("r t n p q x y = 1 2 3\n" * 40, False),
        "same_latex_formula_many_times": ((r"\[ r_t = \frac{n}{n-1} \left(1-\frac{\sum p q}{s_t^2}\right) \]" + "\n") * 30, False),
        "same_math_block_with_thai_comment": ("$$" + thai + "$$\n\n$$" + thai + "$$", False),
        "short_definition_repeated": ("n คือจำนวนข้อของแบบทดสอบ\n\n" * 5, False),
        "distinct_substantial_paragraphs": (thai + "\n\n" + english, False),
        "empty_answer": ("", False),
    }
    for name, (answer, expected) in fixtures.items():
        result = answer_repetition_diagnostics(answer)
        assert result["detected"] == expected, (name, result)
        assert result["heuristic"] and result["ai_score_unchanged"]
        assert result["answer_sha256"] == hashlib.sha256(answer.encode("utf-8")).hexdigest()
        assert 0 <= result["repeated_prose_fraction"] <= 1
        assert result == answer_repetition_diagnostics(answer), "Non-deterministic diagnostic"
        if expected:
            assert result["longest_repeated_fragment_chars"] >= 160 and result["excerpt"]
    paragraph = answer_repetition_diagnostics(fixtures["duplicated_thai_paragraph"][0])
    assert paragraph["duplicate_paragraph_count"] == 1
    assert paragraph["duplicate_paragraph_extra_occurrences"] == 1
    assert .45 <= paragraph["repeated_prose_fraction"] <= .51, "Overlap counted twice"
    print({"status": "passed", "fixtures": len(fixtures), "external_api_calls": 0,
           "answer_or_grade_mutations": 0, "version": paragraph["version"]})


if __name__ == "__main__":
    main()
