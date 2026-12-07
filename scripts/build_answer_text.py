#!/usr/bin/env python3
"""Add answer_text to every TKB JSON from cleaned body.storage."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, quote_plus, unquote, urljoin

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

BASE = os.getenv("CONFLUENCE_BASE", "https://confluence.example.com").rstrip("/")
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}
BLOCK_TAGS = {
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "table", "pre", "blockquote", "hr",
}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".wmv", ".mkv", ".webm", ".flv", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".wma", ".ogg", ".m4a", ".aac", ".flac"}
EMOTICONS = {
    "tick": "✓",
    "cross": "✗",
    "warning": "⚠",
    "information": "ℹ",
    "plus": "+",
    "minus": "−",
    "question": "?",
    "light-on": "●",
    "light-off": "○",
    "smile": ":)",
    "sad": ":(",
    "thumbs-up": "(+1)",
    "thumbs-down": "(-1)",
    "yellow-star": "★",
    "red-star": "★",
    "green-star": "★",
    "blue-star": "★",
}


class Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: dict[str, str] | None = None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[Node | str] = []


class StorageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#document")
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag in VOID_TAGS or tag.startswith("ri:") or tag == "ac:emoticon":
            return
        self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data: str) -> None:
        if data:
            self.stack[-1].children.append(data)

    def unknown_decl(self, data: str) -> None:
        if data.startswith("CDATA["):
            self.stack[-1].children.append(data[6:])

    def handle_comment(self, data: str) -> None:
        return

    def handle_decl(self, decl: str) -> None:
        return

    def handle_pi(self, data: str) -> None:
        return


def norm_filename(value: str) -> str:
    value = html.unescape(value or "")
    try:
        value = unquote(value)
    except Exception:
        pass
    return value.strip()


def clean_text(value: str) -> str:
    value = value.replace("\xa0", " ")
    value = re.sub(r"[\r\n\t]+", " ", value)
    value = re.sub(r" {2,}", " ", value)
    return value


def raw_text(node: Node | str) -> str:
    if isinstance(node, str):
        return node
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            parts.append(child)
        elif child.tag in {"ac:parameter", "colgroup", "col"}:
            continue
        else:
            parts.append(raw_text(child))
    return "".join(parts)


def find_descendant(node: Node, tags: set[str]) -> Node | None:
    for child in node.children:
        if isinstance(child, Node):
            if child.tag in tags:
                return child
            found = find_descendant(child, tags)
            if found is not None:
                return found
    return None


def find_children(node: Node, tag: str) -> list[Node]:
    return [c for c in node.children if isinstance(c, Node) and c.tag == tag]


def longest_backtick_run(text: str) -> int:
    runs = re.findall(r"`+", text)
    return max((len(r) for r in runs), default=0)


class Renderer:
    def __init__(self, page: dict, title_as_heading: bool) -> None:
        self.page = page
        self.title = (page.get("title") or "").strip()
        self.space = ((page.get("space") or {}).get("key") or "TKB").strip()
        self.title_as_heading = title_as_heading
        self.attachments: dict[str, str] = {}
        for item in page.get("attachments") or []:
            filename = item.get("filename") or ""
            url = item.get("downloadUrl") or ""
            if not filename or not url:
                continue
            for key in {filename, norm_filename(filename)}:
                self.attachments.setdefault(key, url)
        self.protected: list[str] = []
        self.list_indent = ""
        self.stats = Counter()

    def protect(self, text: str) -> str:
        key = f"\x00P{len(self.protected)}\x00"
        self.protected.append(text)
        return key

    def attachment_url(self, filename: str) -> str:
        if not filename:
            return ""
        candidates = [
            filename,
            norm_filename(filename),
            unquote(filename),
            html.unescape(filename),
        ]
        for key in candidates:
            url = self.attachments.get(key)
            if url:
                return url
        self.stats["unresolved_attachments"] += 1
        return ""

    def page_url(self, title: str, space: str) -> str:
        title = (title or "").strip()
        space = (space or self.space).strip()
        if not title:
            return ""
        if title == self.title and space == self.space:
            return self.page.get("url") or ""
        return f"{BASE}/display/{quote(space, safe='')}/{quote_plus(title, safe='')}"

    def render(self) -> str:
        parser = StorageParser()
        parser.feed(self.page.get("body", {}).get("storage") or "")
        parser.close()
        parts = [self.render_node(child, "block") for child in parser.root.children]
        text = "".join(parts)
        text = text.replace("\xa0", " ")
        text = re.sub(r"\n[ \t]+\n", "\n\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = self.cleanup_boilerplate_text(text).strip()
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        text = re.sub(r"\*\*\s*\*\*", "", text)
        for i, value in enumerate(self.protected):
            text = text.replace(f"\x00P{i}\x00", value)
        text = self.normalize_fenced_code_indent(text)
        if self.title_as_heading and self.title:
            text = f"# {self.title}\n\n{text}".strip()
        return text

    @staticmethod
    def normalize_fenced_code_indent(text: str) -> str:
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            opening = re.match(r"^(\s*)(`{3,})([^`]*)$", lines[i])
            if opening is None:
                i += 1
                continue
            indent = opening.group(1)
            fence = opening.group(2)
            closing = re.compile(r"^\s*" + re.escape(fence) + r"\s*$")
            j = i + 1
            while j < len(lines) and not closing.match(lines[j]):
                j += 1
            if j >= len(lines):
                break
            body_indents = [
                len(line) - len(line.lstrip(" "))
                for line in lines[i + 1:j]
                if line.strip()
            ]
            if body_indents:
                target = min(body_indents)
                if len(indent) > target:
                    lines[i] = lines[i][len(indent) - target:]
                    lines[j] = " " * target + lines[j].lstrip(" ")
            i = j + 1
        return "\n".join(lines)

    def cleanup_boilerplate_text(self, text: str) -> str:
        page_url = self.page.get("url") or ""
        if page_url:
            text = re.sub(r"\[[^\]]*\]\(" + re.escape(page_url) + r"\)", "", text)
        template_keywords = (
            "描述客户需求场景", "提供用户能用来", "截图规范", "参考如下截图",
            "格式规范", "清晰描述该问题", "例如：“在绘图空间", "分析该问题存在",
            "如果不是bug", "可选项", "拖拽视频", "多步骤时", "对于命令以及选项",
            "注意图片格式", "命令行提示", "内容结尾", "内容中如果有备注", "标签：",
        )
        kept: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                kept.append(line)
                continue
            if stripped == "//":
                continue
            if stripped.startswith("//") and any(k in stripped for k in template_keywords):
                continue
            if re.fullmatch(r"[:：]?https?://[^/\s]+/pages/viewpage\.action\?pageId=\d+", stripped):
                continue
            if re.fullmatch(r"(英文空间链接|原文链接|页面链接|本文链接)[:：]?\s*(https?://\S+)?", stripped):
                continue
            if page_url and stripped.endswith(page_url) and re.fullmatch(r".*[:：]\s*" + re.escape(page_url), stripped):
                continue
            kept.append(line)
        return "\n".join(kept)

    def inline_children(self, node: Node) -> str:
        return "".join(self.render_node(child, "inline") for child in node.children)

    def cell_children(self, node: Node) -> str:
        return "".join(self.render_node(child, "cell") for child in node.children)

    def macro_param_text(self, node: Node, name: str) -> str:
        for param in find_children(node, "ac:parameter"):
            if param.attrs.get("ac:name") == name:
                return raw_text(param).strip()
        return ""

    def macro_param_attachment(self, node: Node, name: str) -> str:
        for param in find_children(node, "ac:parameter"):
            if param.attrs.get("ac:name") != name:
                continue
            target = find_descendant(param, {"ri:attachment"})
            if target is not None:
                return target.attrs.get("ri:filename", "")
        target = find_descendant(node, {"ri:attachment"})
        return target.attrs.get("ri:filename", "") if target is not None else ""

    def render_node(self, node: Node | str, ctx: str) -> str:
        if isinstance(node, str):
            return clean_text(node)

        tag = node.tag
        if tag in {"script", "style"}:
            return ""
        if tag == "br":
            return "<br>" if ctx == "cell" else "\n"
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            text = re.sub(r"\s+", " ", self.inline_children(node)).strip()
            if not text:
                return ""
            if ctx == "cell":
                return f"**{text}**"
            return self.block(f"{'#' * level} {text}")
        if tag == "p":
            text = self.inline_children(node).strip()
            if not text or self.is_boilerplate_paragraph(text):
                return ""
            return text if ctx == "cell" else self.block(text)
        if tag == "div":
            text = self.cell_children(node) if ctx == "cell" else self.inline_children(node)
            text = text.strip()
            if not text:
                return ""
            return text if ctx == "cell" else self.block(text)
        if tag in {"ul", "ol"}:
            text = self.render_list(node, ctx, 0)
            if not text:
                return ""
            return text if ctx == "cell" else self.block(text)
        if tag == "li":
            return self.render_li(node, ctx, 1)
        if tag == "table":
            text = self.render_table(node, ctx)
            if not text:
                return ""
            return text if ctx == "cell" else self.block(text)
        if tag in {"thead", "tbody", "tfoot", "tr", "th", "td"}:
            text = self.cell_children(node) if ctx == "cell" else self.inline_children(node)
            return text
        if tag in {"colgroup", "col"}:
            return ""
        if tag == "pre":
            code = raw_text(node).strip("\n")
            if not code:
                return ""
            return self.render_code_block(code, "", self.list_indent)
        if tag == "blockquote":
            text = self.inline_children(node).strip()
            if not text:
                return ""
            quoted = "\n".join("> " + line if line else ">" for line in text.splitlines())
            return quoted if ctx == "cell" else self.block(quoted)
        if tag in {"strong", "b"}:
            text = self.inline_children(node).strip()
            return f"**{text}**" if text else ""
        if tag in {"em", "i"}:
            text = self.inline_children(node).strip()
            return f"*{text}*" if text else ""
        if tag in {"s", "del", "strike"}:
            text = self.inline_children(node).strip()
            return f"~~{text}~~" if text else ""
        if tag in {"u", "ins"}:
            return self.inline_children(node)
        if tag == "sup":
            text = self.inline_children(node).strip()
            return f"<sup>{text}</sup>" if text else ""
        if tag == "sub":
            text = self.inline_children(node).strip()
            return f"<sub>{text}</sub>" if text else ""
        if tag == "code":
            text = raw_text(node).strip("\n")
            if not text:
                return ""
            ticks = "`" * max(1, longest_backtick_run(text) + 1)
            return f"{ticks}{text}{ticks}"
        if tag == "a":
            return self.render_anchor(node)
        if tag == "img":
            src = node.attrs.get("src", "")
            alt = node.attrs.get("alt", "") or "图片"
            if not src:
                return ""
            src = urljoin(BASE + "/", src)
            return f"![{alt}]({src})"
        if tag == "ac:image":
            return self.render_image(node)
        if tag == "ac:link":
            return self.render_ac_link(node)
        if tag in {"ac:link-body", "ac:plain-text-link-body"}:
            return raw_text(node) if tag == "ac:plain-text-link-body" else self.inline_children(node)
        if tag == "ac:inline-comment-marker":
            return self.inline_children(node)
        if tag == "ac:placeholder":
            return self.inline_children(node)
        if tag == "ac:emoticon":
            name = node.attrs.get("ac:name", "")
            return EMOTICONS.get(name, f"[{name}]" if name else "")
        if tag == "ac:structured-macro":
            return self.render_macro(node, ctx)
        if tag == "ac:parameter":
            return ""
        if tag == "ac:plain-text-body":
            return raw_text(node)
        if tag.startswith("ri:"):
            return node.attrs.get("ri:filename", "")
        if tag.startswith("ac:"):
            return self.inline_children(node) if ctx == "cell" else self.inline_children(node)
        text = self.cell_children(node) if ctx == "cell" else self.inline_children(node)
        return text

    @staticmethod
    def block(text: str) -> str:
        text = text.strip("\n")
        return f"\n\n{text}\n\n" if text else ""

    def is_boilerplate_paragraph(self, text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        if not compact:
            return True
        if compact in {"：", ":", "。", "；", ";"}:
            return True
        if re.fullmatch(r"(英文空间链接|原文链接|页面链接|本文链接)[:：]?(https?://\S+)?", compact):
            return True
        if re.fullmatch(r"[:：]?https?://[^/\s]+/pages/viewpage\.action\?pageId=\d+", compact):
            return True
        return False

    def render_anchor(self, node: Node) -> str:
        href = (node.attrs.get("href") or "").strip()
        text = self.inline_children(node).strip()
        if not text:
            text = href
        if not href:
            return text
        if href.startswith("/"):
            href = urljoin(BASE + "/", href)
        if text == href:
            return text
        return f"[{text}]({href})"

    def render_image(self, node: Node) -> str:
        url = ""
        filename = ""
        target = find_descendant(node, {"ri:url", "ri:attachment"})
        if target is not None:
            if target.tag == "ri:url":
                url = target.attrs.get("ri:value", "")
            else:
                filename = target.attrs.get("ri:filename", "")
                url = self.attachment_url(filename)
        alt = node.attrs.get("ac:alt", "").strip() or filename or "图片"
        alt = alt.replace("]", "\\]")
        if url:
            return f"![{alt}]({url})"
        if filename:
            return f"[图片: {filename}]"
        return ""

    def render_ac_link(self, node: Node) -> str:
        target = None
        body: list[Node | str] = []
        for child in node.children:
            if isinstance(child, Node) and child.tag in {"ri:page", "ri:attachment", "ri:url"}:
                target = child
            else:
                body.append(child)

        text = "".join(self.render_node(child, "inline") for child in body).strip()
        text = re.sub(r"\s+", " ", text)
        if target is None:
            return text

        if target.tag == "ri:attachment":
            filename = target.attrs.get("ri:filename", "")
            url = self.attachment_url(filename)
            if not text:
                text = filename
            return f"[{text}]({url})" if url else text

        if target.tag == "ri:url":
            url = target.attrs.get("ri:value", "")
            if not text:
                text = url
            return f"[{text}]({url})" if url else text

        title = target.attrs.get("ri:content-title", "")
        space = target.attrs.get("ri:space-key", "")
        if not text:
            text = title
        url = self.page_url(title, space)
        return f"[{text}]({url})" if url else text

    def render_macro(self, node: Node, ctx: str) -> str:
        name = node.attrs.get("ac:name", "")
        if name == "code":
            code = raw_text(find_descendant(node, {"ac:plain-text-body"}) or Node("x"))
            code = code.strip("\n")
            if not code:
                return ""
            language = self.macro_param_text(node, "language").split()[0] if self.macro_param_text(node, "language") else ""
            title = self.macro_param_text(node, "title")
            if ctx == "cell":
                return f"<code>{html.escape(code).replace(chr(10), '<br>')}</code>"
            body = self.render_code_block(code, language, self.list_indent)
            out = f"**{title}**\n\n{body}" if title else body
            return out if ctx == "cell" else self.block(out)
        if name == "multimedia":
            filename = self.macro_param_attachment(node, "name")
            url = self.attachment_url(filename)
            ext = Path(filename).suffix.lower()
            label = "视频" if ext in VIDEO_EXTS else "音频" if ext in AUDIO_EXTS else "媒体"
            if not filename:
                return ""
            return f"[{label}: {filename}]({url})" if url else f"[{label}: {filename}]"
        if name == "view-file":
            filename = self.macro_param_attachment(node, "name")
            url = self.attachment_url(filename)
            if not filename:
                return ""
            return f"[附件: {filename}]({url})" if url else f"[附件: {filename}]"
        if name == "jira":
            key = self.macro_param_text(node, "key")
            return f"Jira: {key}" if key else ""
        if name in {"create-from-template", "pagetreesearch", "sql"}:
            return ""
        self.stats[f"macro_unknown:{name}"] += 1
        return ""

    def render_code_block(self, code: str, language: str, indent: str = "") -> str:
        fence = "`" * max(3, longest_backtick_run(code) + 1)
        lang = re.sub(r"[^A-Za-z0-9_+.-]", "", language or "")
        fenced = f"{fence}{lang}\n{code}\n{fence}"
        if indent:
            fenced = "\n".join(indent + line if line else line for line in fenced.splitlines())
        return self.protect(fenced)

    def render_li(self, node: Node, ctx: str, depth: int) -> str:
        parts: list[str] = []
        previous_indent = self.list_indent
        self.list_indent = "  " * depth
        try:
            for child in node.children:
                if isinstance(child, Node) and child.tag in {"ul", "ol"}:
                    parts.append("\n" + self.render_list(child, ctx, depth))
                elif isinstance(child, Node) and child.tag == "p":
                    parts.append(self.inline_children(child).strip())
                else:
                    parts.append(self.render_node(child, "inline"))
        finally:
            self.list_indent = previous_indent
        return "".join(parts).strip("\n")

    def render_list(self, node: Node, ctx: str, depth: int) -> str:
        ordered = node.tag == "ol"
        lines: list[str] = []
        index = 1
        for child in node.children:
            if not isinstance(child, Node) or child.tag != "li":
                continue
            content = self.render_li(child, ctx, depth + 1)
            if not content:
                continue
            indent = "  " * depth
            prefix = f"{index}. " if ordered else "- "
            content = content.replace("\n", "\n" + indent + "  ")
            lines.append(f"{indent}{prefix}{content}")
            index += 1
        if ctx == "cell":
            return "<br>".join(line.strip() for line in lines)
        return "\n".join(lines)

    def collect_rows(self, table: Node) -> list[Node]:
        rows: list[Node] = []

        def walk(node: Node) -> None:
            for child in node.children:
                if not isinstance(child, Node):
                    continue
                if child.tag == "tr":
                    rows.append(child)
                elif child.tag == "table":
                    continue
                else:
                    walk(child)

        walk(table)
        return rows

    def row_cells(self, row: Node) -> list[Node]:
        cells: list[Node] = []

        def walk(node: Node) -> None:
            for child in node.children:
                if not isinstance(child, Node):
                    continue
                if child.tag in {"td", "th"}:
                    cells.append(child)
                elif child.tag == "table":
                    continue
                else:
                    walk(child)

        walk(row)
        return cells

    def cell_text(self, cell: Node) -> str:
        text = self.cell_children(cell).strip()
        text = text.replace("\r", " ").replace("\n", "<br>")
        text = re.sub(r"(?:<br>\s*)+", "<br>", text, flags=re.I)
        text = re.sub(r"^(?:\s*<br>\s*)+", "", text, flags=re.I)
        text = re.sub(r"(?:\s*<br>\s*)+$", "", text, flags=re.I)
        if not text.strip():
            return ""
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.replace("|", "\\|")

    def row_is_boilerplate(self, row: Node) -> bool:
        cells = self.row_cells(row)
        if not cells:
            return False
        first = re.sub(r"\s+", "", self.cell_text(cells[0]))
        return "英文" in first and "空间链接" in first

    def table_grid(self, rows: list[Node]) -> list[list[str]]:
        grid: list[list[str]] = []
        rowspans: dict[int, tuple[int, str]] = {}
        max_cols = 0
        for row in rows:
            values: dict[int, str] = {}
            for col, (remaining, value) in list(rowspans.items()):
                values[col] = value
                if remaining <= 1:
                    del rowspans[col]
                else:
                    rowspans[col] = (remaining - 1, value)

            col = 0
            for cell in self.row_cells(row):
                while col in values:
                    col += 1
                value = self.cell_text(cell)
                colspan = max(1, int(cell.attrs.get("colspan") or 1))
                rowspan = max(1, int(cell.attrs.get("rowspan") or 1))
                values[col] = value
                for extra in range(1, colspan):
                    values[col + extra] = ""
                if rowspan > 1:
                    for extra in range(colspan):
                        rowspans[col + extra] = (rowspan - 1, value if extra == 0 else "")
                col += colspan

            width = max(values) + 1 if values else 0
            max_cols = max(max_cols, width)
            grid.append([values.get(i, "") for i in range(width)])

        for row in grid:
            row.extend([""] * (max_cols - len(row)))
        return grid

    def render_table(self, table: Node, ctx: str) -> str:
        rows = []
        for row in self.collect_rows(table):
            if self.row_is_boilerplate(row):
                self.stats["boilerplate_rows_removed"] += 1
                continue
            rows.append(row)
        rendered_rows = self.table_grid(rows)
        if not rendered_rows:
            self.stats["boilerplate_tables_removed"] += 1
            return ""
        if len(rendered_rows) == 1:
            values = [cell for cell in rendered_rows[0] if cell]
            if len(values) == 2:
                return f"{values[0]}：{values[1]}"
            return " | ".join(values).replace("<br>", "\n")

        ncols = len(rendered_rows[0])
        if ncols < 2:
            return "\n".join(
                " | ".join(cell for cell in row if cell)
                for row in rendered_rows
            ).replace("<br>", "\n")

        header_index = 0
        best_score = -1
        for index, row in enumerate(rows):
            cells = self.row_cells(row)
            score = sum(1 for cell in cells if self.cell_text(cell).strip())
            if any(cell.tag == "th" for cell in cells):
                score += 10
            if score > best_score:
                best_score = score
                header_index = index

        preamble: list[str] = []
        for row in rendered_rows[:header_index]:
            values = [cell for cell in row if cell]
            if values:
                preamble.append(" | ".join(values))
        header = rendered_rows[header_index]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in range(ncols)) + " |",
        ]
        for row in rendered_rows[header_index + 1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n\n".join(preamble + ["\n".join(lines)])


def iter_json_files(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.rglob("*.json") if p.is_file())


def process_file(path: Path, data_dir: Path, out_dir: Path | None, title_as_heading: bool) -> dict:
    page = json.loads(path.read_text(encoding="utf-8"))
    renderer = Renderer(page, title_as_heading)
    answer = renderer.render()
    page["answer_text"] = answer
    if out_dir is not None:
        rel = path.relative_to(data_dir)
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target = path
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(page, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return {"answer_len": len(answer), "stats": renderer.stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="source-data", help="JSON tree root")
    parser.add_argument("--out", default=None, help="write to a separate tree instead of in place")
    parser.add_argument("--limit", type=int, default=None, help="process only first N files")
    parser.add_argument("--dry-run", action="store_true", help="parse and report without writing")
    parser.add_argument("--include-title", action="store_true", help="prefix answer_text with '# title'")
    parser.add_argument("--quiet", action="store_true", help="only print the final report")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"data dir not found: {data_dir}", file=sys.stderr)
        return 2
    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    files = iter_json_files(data_dir)
    if args.limit:
        files = files[: args.limit]

    total = 0
    empty = 0
    errors: list[tuple[str, str]] = []
    lengths: list[int] = []
    stats = Counter()

    for i, path in enumerate(files, 1):
        try:
            page = json.loads(path.read_text(encoding="utf-8"))
            renderer = Renderer(page, args.include_title)
            answer = renderer.render()
            lengths.append(len(answer))
            if not answer.strip():
                empty += 1
            stats.update(renderer.stats)
            page["answer_text"] = answer
            if not args.dry_run:
                if out_dir is not None:
                    target = out_dir / path.relative_to(data_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                else:
                    target = path
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_text(json.dumps(page, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, target)
            total += 1
        except Exception as exc:
            errors.append((str(path), repr(exc)))
        if not args.quiet and (i % 500 == 0 or i == len(files)):
            print(f"processed {i}/{len(files)}", file=sys.stderr)

    lengths.sort()
    def pct(p: float) -> int:
        if not lengths:
            return 0
        return lengths[min(len(lengths) - 1, int(len(lengths) * p))]
    report = {
        "files": len(files),
        "processed": total,
        "empty_answer_text": empty,
        "errors": len(errors),
        "answer_chars_total": sum(lengths),
        "answer_chars_min": lengths[0] if lengths else 0,
        "answer_chars_p50": pct(0.50),
        "answer_chars_p90": pct(0.90),
        "answer_chars_p99": pct(0.99),
        "answer_chars_max": lengths[-1] if lengths else 0,
        "stats": dict(sorted(stats.items())),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        for path, err in errors[:20]:
            print(f"ERROR {path}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
