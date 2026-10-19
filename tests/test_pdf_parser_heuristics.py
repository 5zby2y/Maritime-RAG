"""pdf_parser 文本启发式回归测试：不读 PDF，只测纯文本判定。"""
import pytest

from pdf_parser import (
    TextBlock,
    _looks_like_caption,
    _looks_like_numbered_heading,
    _looks_like_page_number,
    _mark_headers_footers,
    _mark_roles,
    _normalize_repeated_pattern,
    normalize_text,
)


def make_block(text, y, *, page_height=800.0, size=10.0):
    return TextBlock(
        block_index=0,
        x0=50.0,
        y0=y - 6.0,
        x1=550.0,
        y1=y + 6.0,
        text=text,
        char_count=len(text),
        max_font_size=size,
        median_font_size=size,
        bold_ratio=0.0,
    )


class TestNormalizeText:
    def test_collapses_runs_of_whitespace(self):
        assert normalize_text("船舶   is\t远洋\u3000运输") == "船舶 is 远洋 运输"

    def test_joins_hyphenated_line_break(self):
        assert normalize_text("transpor-\ntation") == "transportation"

    def test_keeps_single_blank_line(self):
        assert normalize_text("a\n\n\n\nb") == "a\n\nb"

    def test_handles_crlf(self):
        assert normalize_text("a\r\nb") == "a\nb"


class TestPageNumber:
    @pytest.mark.parametrize("text", [
        "3", " 12 ", "Page 3", "page 3 of 10", "p. 7", "3 / 10",
        "- 12 -", "第 3 页", "iv", "XII",
    ])
    def test_accepts_page_numbers(self, text):
        assert _looks_like_page_number(text)

    @pytest.mark.parametrize("text", [
        "", "3. Introduction", "Table 2", "2020", "I", "abc",
    ])
    def test_rejects_non_page_text(self, text):
        assert not _looks_like_page_number(text)


class TestNumberedHeading:
    @pytest.mark.parametrize("text", [
        "1. Introduction",
        "2.1 Materials and methods",
        "1.Introduction",
        "3.2.1. Results and discussion",
        "(2) Discussion",
        "4. Conclusion.",
        "1.2 研究背景",
    ])
    def test_accepts(self, text):
        assert _looks_like_numbered_heading(text)

    @pytest.mark.parametrize("text", [
        "1.2.3",
        "1. 2. 3. 4.",
        "2020.11",
        "1.",
        "12.5% increase",
        "Chapter 2",
    ])
    def test_rejects(self, text):
        assert not _looks_like_numbered_heading(text)


class TestCaption:
    @pytest.mark.parametrize("text", [
        "Figure 3. Map of the study area",
        "Fig. 2 Map of the port",
        "Figure 3a. Wave heights",
        "TABLE 1. Material properties",
        "表2 参数设置",
        "图 3 船舶总布置图",
        "图3-1 锚泊方式",
        "图3 中尺度涡分布",
        "图3为船舶总布置图",
        "Table 4",
    ])
    def test_accepts_captions(self, text):
        assert _looks_like_caption(text)

    @pytest.mark.parametrize("text", [
        "Table 2 lists the measured draughts for all five ships.",
        "Figure 4 shows the trend over the last decade.",
        "图3的分布表明该海域以涌浪为主。",
        "表2所示参数取自船级社规范。",
        "Table of contents",
        "The table below is not a caption.",
    ])
    def test_rejects_prose_starting_with_label(self, text):
        assert not _looks_like_caption(text)

    def test_rejects_overlong_block(self):
        assert not _looks_like_caption("Figure 3. " + "x" * 600)


class TestRepeatedPattern:
    def test_numbers_collapse_to_placeholder(self):
        assert _normalize_repeated_pattern("Page 3") == _normalize_repeated_pattern("Page 4")

    def test_cache_returns_equal_values(self):
        assert _normalize_repeated_pattern("Journal  of  Navigation") == \
            _normalize_repeated_pattern("Journal  of  Navigation")


class TestHeaderFooterMarking:
    def test_marks_only_blocks_inside_zone(self):
        header = make_block("Journal of Navigation", 10)
        body = make_block("Journal of Navigation", 400)
        footer = make_block("12", 780)
        repeated = {_normalize_repeated_pattern("Journal of Navigation")}

        _mark_headers_footers(
            [header, body, footer],
            page_height=800.0,
            repeated_patterns=repeated,
        )

        assert header.role == "header"
        assert body.role == "body"      # 正文里同样的文本不能被当页眉
        assert footer.role == "footer"  # 页码兜底

    def test_body_never_becomes_header(self):
        block = make_block("Some repeated sentence", 400)
        _mark_headers_footers(
            [block],
            page_height=800.0,
            repeated_patterns={_normalize_repeated_pattern("Some repeated sentence")},
        )
        assert block.role == "body"


class TestRoleMarking:
    def test_caption_paragraph_is_not_caption(self):
        block = make_block(
            "Table 2 lists the measured draughts for all five ships in the study.",
            200,
        )
        _mark_roles(
            [block],
            body_font_size=10.0,
            page_num=2,
            metadata_title=None,
        )
        assert block.role == "body"

    def test_real_caption_is_caption(self):
        block = make_block("Table 2. Measured draughts", 200)
        _mark_roles(
            [block],
            body_font_size=10.0,
            page_num=2,
            metadata_title=None,
        )
        assert block.role == "caption"
