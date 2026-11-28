from __future__ import annotations

from app.ingestion.tables import parse_structured_table


def test_html_table_expands_rowspan_and_colspan() -> None:
    text = (
        "表3 准入标准\n"
        "<table>"
        "<tr><td rowspan=\"2\">序号</td><td rowspan=\"2\">姓名</td>"
        "<td colspan=\"3\">准入标准</td></tr>"
        "<tr><td>学历</td><td>经验</td><td>证书</td></tr>"
        "<tr><td>1</td><td>张三</td><td>本科</td><td>3年</td><td>基金</td></tr>"
        "</table>"
    )

    table = parse_structured_table(text)

    assert table is not None
    assert table.before == ["表3 准入标准"]
    assert table.column_labels == [
        "序号",
        "姓名",
        "准入标准/学历",
        "准入标准/经验",
        "准入标准/证书",
    ]
    assert table.header_rows == [
        ["序号", "姓名", "准入标准", "准入标准", "准入标准"],
        ["序号", "姓名", "学历", "经验", "证书"],
    ]
    assert table.body_rows == [["1", "张三", "本科", "3年", "基金"]]
    assert table.markdown().startswith(
        "| 序号 | 姓名 | 准入标准/学历 | 准入标准/经验 | 准入标准/证书 |"
    )


def test_markdown_table_is_parsed_with_surrounding_text() -> None:
    text = (
        "表4 财务数据\n"
        "| 项目 | 金额 |\n"
        "| --- | --- |\n"
        "| 收入 | 578 |\n"
        "| 利润 | 120 |\n"
        "说明：单位亿元"
    )

    table = parse_structured_table(text)

    assert table is not None
    assert table.header_rows == [["项目", "金额"]]
    assert table.body_rows == [["收入", "578"], ["利润", "120"]]
    assert table.column_labels == ["项目", "金额"]
    assert table.before == ["表4 财务数据"]
    assert table.after == ["说明：单位亿元"]


def test_markdown_rendering_escapes_pipes_and_newlines() -> None:
    table = parse_structured_table(
        "<table><tr><td>列|一</td><td>列二</td></tr>"
        "<tr><td>a|b\nc</td><td>d</td></tr></table>"
    )

    assert table is not None
    markdown = table.markdown()
    assert "列\\|一" in markdown
    assert "a\\|b c" in markdown


def test_plain_text_table_still_returns_none() -> None:
    assert parse_structured_table("项目 金额\n收入 578") is None
