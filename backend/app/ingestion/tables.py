from __future__ import annotations

# MinerU 的 table_body 是 HTML，Markdown 解析器也可能直接给出管道表格。
# 直接索引原始标记会把标签切进切片，因此先还原 rowspan/colspan 的层级表头，
# 再转换成“单元格 | 单元格”的文本与 Markdown 预览。
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

WHITESPACE = re.compile(r"\s+")
CELL_SEPARATOR = " | "
_MD_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")


@dataclass(frozen=True)
class StructuredTable:
    """保留层级表头与数据行的表格表示，供切片和引用展示复用。"""

    header_rows: list[list[str]]
    body_rows: list[list[str]]
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)

    @property
    def column_labels(self) -> list[str]:
        width = max((len(row) for row in self.header_rows), default=0)
        labels: list[str] = []
        for column in range(width):
            parts: list[str] = []
            for row in self.header_rows:
                value = row[column].strip() if column < len(row) else ""
                # 合并表头会在多列重复同一值；同一列只保留一次层级名。
                if value and (not parts or parts[-1] != value):
                    parts.append(value)
            labels.append("/".join(parts))
        return labels

    def markdown(self) -> str:
        width = max(
            [len(self.header_rows[0]) if self.header_rows else 0]
            + [len(row) for row in self.body_rows]
        )
        if width == 0:
            return ""
        labels = self.column_labels or [""] * width
        labels = _fit(labels, width)
        lines = [
            _markdown_row(labels),
            _markdown_row(["---"] * width),
        ]
        lines.extend(_markdown_row(_fit(row, width)) for row in self.body_rows)
        return "\n".join(lines)


@dataclass(frozen=True)
class _RawCell:
    text: str
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False


@dataclass(frozen=True)
class _RawRow:
    cells: tuple[_RawCell, ...]


def parse_structured_table(text: str) -> StructuredTable | None:
    """解析 HTML 或 Markdown 表格；普通文本返回 None，由调用方按文本处理。"""
    if "<table" in text.lower():
        return _parse_html_table(text)
    return _parse_markdown_table(text)


class _StructuredHTMLParser(HTMLParser):
    """收集单元格文本与合并跨度；表格外文本按位置归入 before/after。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[_RawRow] = []
        self.before: list[str] = []
        self.after: list[str] = []
        self._in_table = False
        self._saw_table = False
        self._row: list[_RawCell] | None = None
        self._cell: list[str] | None = None
        self._rowspan = 1
        self._colspan = 1
        self._cell_is_header = False
        self._outside: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self._flush_outside()
            self._in_table = True
            self._saw_table = True
        elif tag == "tr" and self._in_table:
            self._flush_row()
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            attributes = dict(attrs)
            self._cell = []
            self._rowspan = _span_value(attributes.get("rowspan"))
            self._colspan = _span_value(attributes.get("colspan"))
            self._cell_is_header = tag == "th"
        elif tag in {"br", "p", "div"}:
            self._add_separator(" " if self._cell is not None else "\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None:
            if self._row is not None:
                self._row.append(
                    _RawCell(
                        text=_clean_cell("".join(self._cell)),
                        rowspan=self._rowspan,
                        colspan=self._colspan,
                        is_header=self._cell_is_header,
                    )
                )
            self._cell = None
        elif tag == "tr" and self._in_table:
            self._flush_row()
        elif tag == "table":
            self._flush_row()
            self._flush_outside()
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)
        elif not self._in_table:
            self._outside.append(data)

    def close(self) -> None:
        super().close()
        self._flush_row()
        self._flush_outside()

    def _flush_row(self) -> None:
        if self._row is None:
            return
        if any(cell.text for cell in self._row):
            self.rows.append(_RawRow(tuple(self._row)))
        self._row = None

    def _flush_outside(self) -> None:
        text = "".join(self._outside)
        self._outside.clear()
        if not text.strip():
            return
        target = self.after if self._saw_table else self.before
        target.extend(_clean_lines(text))

    def _add_separator(self, separator: str) -> None:
        if self._cell is not None:
            self._cell.append(separator)
        elif not self._in_table:
            self._outside.append(separator)


def _parse_html_table(text: str) -> StructuredTable | None:
    parser = _StructuredHTMLParser()
    parser.feed(text)
    parser.close()
    if not parser.rows:
        return None

    expanded = _expand_rows(parser.rows)
    header_count = _html_header_count(parser.rows)
    return StructuredTable(
        header_rows=expanded[:header_count],
        body_rows=expanded[header_count:],
        before=parser.before,
        after=parser.after,
    )


def _span_value(value: str | None) -> int:
    try:
        return max(1, int(value or 1))
    except (TypeError, ValueError):
        return 1


def _expand_rows(rows: list[_RawRow]) -> list[list[str]]:
    """把 rowspan/colspan 展开成规整网格，跨行单元格在每行重复其值。"""
    grid: list[list[str | None]] = []
    for row_index, row in enumerate(rows):
        while len(grid) <= row_index:
            grid.append([])
        column = 0
        for cell in row.cells:
            while column < len(grid[row_index]) and grid[row_index][column] is not None:
                column += 1
            for offset in range(cell.rowspan):
                target_row = row_index + offset
                while len(grid) <= target_row:
                    grid.append([])
                target = grid[target_row]
                if len(target) < column + cell.colspan:
                    target.extend([None] * (column + cell.colspan - len(target)))
                for position in range(column, column + cell.colspan):
                    if target[position] is None:
                        target[position] = cell.text
            column += cell.colspan

    width = max((len(row) for row in grid), default=0)
    return [
        [value if value is not None else "" for value in row]
        + [""] * (width - len(row))
        for row in grid
    ]


def _html_header_count(rows: list[_RawRow]) -> int:
    """首行无合并/表头标记时沿用“首行即表头”；有层级结构时吃到跨度结束。"""
    if len(rows) <= 1:
        return 0
    if not _is_header_row(rows[0]):
        return 1

    count = 1
    covered_until = max((cell.rowspan - 1 for cell in rows[0].cells), default=0)
    index = 1
    while index < len(rows):
        row = rows[index]
        if index <= covered_until or _is_header_row(row):
            count += 1
            covered_until = max(
                covered_until,
                index + max((cell.rowspan - 1 for cell in row.cells), default=0),
            )
            index += 1
            continue
        break
    return count


def _is_header_row(row: _RawRow) -> bool:
    return any(
        cell.is_header or cell.rowspan > 1 or cell.colspan > 1 for cell in row.cells
    )


def _parse_markdown_table(text: str) -> StructuredTable | None:
    lines = text.splitlines()
    start = next(
        (
            index
            for index in range(len(lines) - 1)
            if _is_markdown_row(lines[index])
            and _is_markdown_separator(lines[index + 1])
        ),
        None,
    )
    if start is None:
        return None

    header = _split_markdown_row(lines[start])
    if not header:
        return None
    body: list[list[str]] = []
    end = start + 2
    while end < len(lines) and _is_markdown_row(lines[end]):
        body.append(_split_markdown_row(lines[end]))
        end += 1
    return StructuredTable(
        header_rows=[header],
        body_rows=body,
        before=_clean_lines("\n".join(lines[:start])),
        after=_clean_lines("\n".join(lines[end:])),
    )


def _is_markdown_row(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 2 and stripped.startswith("|") and stripped.endswith("|")


def _is_markdown_separator(line: str) -> bool:
    if not _is_markdown_row(line):
        return False
    cells = _split_markdown_row(line)
    return bool(cells) and all(_MD_SEPARATOR_CELL.fullmatch(cell) for cell in cells)


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]

    cells: list[str] = []
    buffer: list[str] = []
    escaped = False
    for char in stripped:
        if escaped:
            buffer.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append(_clean_cell("".join(buffer)))
            buffer = []
        else:
            buffer.append(char)
    cells.append(_clean_cell("".join(buffer)))
    return cells


def _markdown_row(cells: list[str]) -> str:
    return "| " + " | ".join(_escape_markdown_cell(cell) for cell in cells) + " |"


def _escape_markdown_cell(value: str) -> str:
    return WHITESPACE.sub(" ", value).strip().replace("|", "\\|")


def _fit(row: list[str], width: int) -> list[str]:
    return list(row[:width]) + [""] * max(0, width - len(row))


def _clean_cell(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def _clean_lines(text: str) -> list[str]:
    lines = [WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return [line for line in lines if line]
