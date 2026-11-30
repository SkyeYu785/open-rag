from __future__ import annotations

from openrag.services.pdf_text import clean_text, detect_boilerplate, reflow, strip_boilerplate
from openrag.services.text import normalize


def test_normalize_replaces_control_characters_with_spaces():
    assert normalize("RAG\x01测试语料\x01V3.0") == "RAG 测试语料 V3.0"


def test_normalize_maps_kangxi_and_radical_glyphs():
    assert normalize("⽂档部⻔与员⼯") == "文档部门与员工"
    assert normalize("⻓期⻋辆⻬全") == "长期车辆齐全"


def test_reflow_joins_soft_wrapped_lines():
    raw = clean_text("本文档用于检索系统的切\n分、召回与问答。\x01\n下一段内容。")
    assert reflow(raw) == "本文档用于检索系统的切分、召回与问答。\n下一段内容。"


def test_reflow_keeps_headings_on_their_own_line():
    raw = clean_text("1. 文档说明\x01\n1.1 边界\x01\n正文开始。")
    assert reflow(raw).split("\n") == ["1. 文档说明", "1.1 边界", "正文开始。"]


def test_reflow_keeps_list_items_separate():
    raw = clean_text("• 公司名称：云启科技\x01\n• 业务线：智能硬件\x01\n")
    assert reflow(raw).split("\n") == ["• 公司名称：云启科技", "• 业务线：智能硬件"]


def test_reflow_does_not_join_across_sentence_end():
    raw = "第一段结束。\n第二段开始。"
    assert reflow(raw).split("\n") == ["第一段结束。", "第二段开始。"]


def test_reflow_joins_latin_words_with_a_space():
    raw = "retrieval augmented\ngeneration pipeline"
    assert reflow(raw) == "retrieval augmented generation pipeline"


def test_clean_text_strips_soft_hyphen_and_zero_width():
    assert clean_text("检\u00ad索\u200b系统") == "检索系统"


def test_boilerplate_detection_finds_repeated_headers():
    texts = ["内部资料\n第一页正文。", "内部资料\n第二页正文。", "内部资料\n第三页正文。"]
    boilerplate = detect_boilerplate(texts, 3)

    assert "内部资料" in boilerplate
    assert "第一页正文。" not in boilerplate


def test_boilerplate_stripping_removes_headers_and_page_numbers():
    boilerplate = {"内部资料"}
    cleaned, removed = strip_boilerplate("内部资料\n正文内容。\n- 3 -", boilerplate)

    assert "内部资料" not in cleaned
    assert "3" not in cleaned
    assert "正文内容。" in cleaned
    assert removed == 2

