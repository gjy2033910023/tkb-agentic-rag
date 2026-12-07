#!/usr/bin/env python3
"""Generate a synthetic evaluation set from the local TKB page JSON files."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import jieba
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "source-data" / "Technical Knowledge Base"
DEFAULT_OUTPUT = ROOT / "eval" / "data"
DEFAULT_MODEL = "qwen-plus"

SINGLE_FAMILY_TARGETS = {
    "ZW3D": 24,
    "ZWCAD": 21,
    "教育产品": 5,
    "ZWSIM": 5,
    "ZWCAD Linux": 4,
    "PLM": 3,
    "BCSTD": 3,
    "ZWCAD API": 3,
    "Cloud2D": 2,
    "ZW3D Linux": 2,
    "订阅版": 2,
    "CAD看图大师": 1,
}

SINGLE_VERSION_TARGETS = {
    "ZW3D": 20,
    "ZWSIM": 5,
    "ZWCAD": 2,
    "PLM": 1,
    "ZW3D Linux": 1,
}

MULTI_CONTRAST_TARGETS = {
    "ZW3D": 7,
    "ZWSIM": 1,
}

MULTI_GENERAL_TARGETS = {
    "ZW3D": 2,
    "ZWCAD": 6,
    "教育产品": 2,
    "ZWCAD Linux": 1,
    "PLM": 1,
    "BCSTD": 1,
    "ZWCAD API": 1,
    "Cloud2D": 1,
    "ZW3D Linux": 1,
    "订阅版": 1,
}

RELAXED_FAMILIES = {"订阅版", "CAD看图大师"}
STOPWORDS = {
    "中望", "如何", "怎么", "怎样", "什么", "为什么", "处理", "解决", "方法",
    "问题", "可以", "进行", "使用", "出现", "提示", "无法", "应该", "需要",
    "一个", "这个", "那个", "是否", "以及", "或者", "还是", "已经有", "没有",
}

VERSION_PAREN_RE = re.compile(r"[（(]([^（）()]{0,50}?20\d{2}[^（）()]{0,50}?)[）)]")
VERSION_APPLY_RE = re.compile(r"适用(?:于)?\s*([^，。；\s]{0,50}?20\d{2}[^，。；\s]{0,50})")
VERSION_OPERATOR_RE = re.compile(r"(及以上|以上|及以下|以下|以前|之前|以后|之后|版|适用|SP|X)")
TITLE_YEAR_RE = re.compile(r"(?<!\d)(20(?:19|2[0-7]))(?:\s*(SP\d*|X))?(?!\d)")
YEAR_RE = re.compile(r"20\d{2}")
YEAR_EXCLUDE_RE = re.compile(
    r"vcredist|Visual Studio|ObjectArx|Windows|Excel|Office|\.NET|Framework|驱动|显卡",
    re.I,
)
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
URL_RE = re.compile(r"https?://\S+")

SYSTEM_PROMPT = (
    "你是中望软件技术支持知识库的测试数据设计师。"
    "你的任务是生成真实、自然、可用于召回评测的用户问题。"
    "只输出合法 JSON，不要输出 Markdown 代码块或解释。"
)

JUDGE_SYSTEM_PROMPT = (
    "你是检索评测数据审核员。判断一个用户问题是否必须同时参考给定的两条知识页面"
    "才能完整回答。只输出 MULTI 或 SINGLE，不要解释。"
)


@dataclass(frozen=True)
class Page:
    page_id: str
    title: str
    title_clean: str
    url: str
    family: str
    line: str
    category: str
    path: tuple[str, ...]
    answer_text: str
    version_hint: str | None
    quality: int
    tokens: frozenset[str]


@dataclass
class Task:
    task_id: str
    kind: str
    mode: str
    pages: list[Page]


def clean_title(title: str) -> str:
    return title.replace("★", "").strip()


def extract_version_hint(title: str) -> str | None:
    for regex in (VERSION_PAREN_RE, VERSION_APPLY_RE):
        for match in regex.finditer(title):
            hint = match.group(1).strip(" ，,、。;；")
            hint = re.sub(r"^[^0-9]*(?=20\d{2})", "", hint)
            hint = re.sub(r"(版本)?适用$", "", hint).strip()
            if hint and VERSION_OPERATOR_RE.search(hint):
                return hint

    for match in TITLE_YEAR_RE.finditer(title):
        context = title[max(0, match.start() - 12) : match.end() + 12]
        if YEAR_EXCLUDE_RE.search(context):
            continue
        return match.group(0).strip()
    return None


def tokenize_title(title: str) -> frozenset[str]:
    raw = {
        token.lower()
        for token in jieba.lcut(clean_title(title))
        if len(token) >= 2 and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token)
    }
    useful = raw - STOPWORDS
    return frozenset(useful or raw)


def clean_content(text: str) -> str:
    text = IMAGE_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def quality_score(title: str, answer_text: str) -> int:
    score = min(len(answer_text), 5000) // 100
    if "解决方案" in answer_text:
        score += 5
    if "原因分析" in answer_text:
        score += 2
    if "步骤" in answer_text:
        score += 2
    score += max(0, 4 - len(clean_title(title)) // 30)
    return score


def load_pages(source: Path) -> tuple[list[Page], int]:
    candidates: dict[str, Page] = {}
    total = 0
    for path in source.rglob("*.json"):
        total += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        title = str(data.get("title") or "")
        title_clean = clean_title(title)
        family = str(data.get("product_family") or "")
        line = str(data.get("product_line") or "")
        answer_text = str(data.get("answer_text") or "")
        page_id = str(data.get("id") or "")

        if not title_clean or not page_id or not family:
            continue
        min_len = 120 if family in RELAXED_FAMILIES else 150
        if len(answer_text) < min_len:
            continue

        path_list = tuple(str(item) for item in (data.get("path") or []))
        category = path_list[2] if len(path_list) > 2 else (line or family)
        page = Page(
            page_id=page_id,
            title=title,
            title_clean=title_clean,
            url=str(data.get("url") or ""),
            family=family,
            line=line,
            category=category,
            path=path_list,
            answer_text=answer_text,
            version_hint=extract_version_hint(title),
            quality=quality_score(title, answer_text),
            tokens=tokenize_title(title),
        )

        key = title_clean.lower()
        previous = candidates.get(key)
        if previous is None or page.quality > previous.quality:
            candidates[key] = page

    return sorted(candidates.values(), key=lambda page: (page.family, page.title_clean)), total


def pick_diverse(
    candidates: list[Page],
    count: int,
    excluded: set[str],
) -> list[Page]:
    pool = [page for page in candidates if page.page_id not in excluded]
    if count <= 0 or not pool:
        return []

    buckets: dict[str, list[Page]] = defaultdict(list)
    for page in sorted(pool, key=lambda item: (-item.quality, item.title_clean)):
        buckets[page.line or page.category].append(page)

    order = sorted(buckets, key=lambda key: (-len(buckets[key]), key))
    selected: list[Page] = []
    while len(selected) < count:
        progressed = False
        for key in order:
            if not buckets[key]:
                continue
            selected.append(buckets[key].pop(0))
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def select_singles(pages: list[Page], excluded: set[str] | None = None) -> list[Page]:
    by_family: dict[str, list[Page]] = defaultdict(list)
    for page in pages:
        by_family[page.family].append(page)

    selected: list[Page] = []
    used: set[str] = set(excluded or ())
    for family, target in SINGLE_FAMILY_TARGETS.items():
        family_pages = by_family.get(family, [])
        chosen: list[Page] = []

        version_target = min(SINGLE_VERSION_TARGETS.get(family, 0), target)
        version_pages = [page for page in family_pages if page.version_hint]
        version_chosen = pick_diverse(version_pages, version_target, used)
        chosen.extend(version_chosen)
        used.update(page.page_id for page in version_chosen)

        remaining = target - len(chosen)
        rest = pick_diverse(family_pages, remaining, used)
        chosen.extend(rest)
        used.update(page.page_id for page in rest)

        if len(chosen) < target:
            print(
                f"warning: family {family} only selected {len(chosen)}/{target}",
                file=sys.stderr,
            )
        selected.extend(chosen)

    if len(selected) < 75:
        selected.extend(pick_diverse(pages, 75 - len(selected), {p.page_id for p in selected}))
    return selected[:75]

def jaccard(left: Page, right: Page) -> float:
    union = left.tokens | right.tokens
    if not union:
        return 0.0
    return len(left.tokens & right.tokens) / len(union)


def pair_candidates(
    pages: list[Page],
    require_version_contrast: bool,
    limit_per_group: int = 40,
) -> list[tuple[float, Page, Page]]:
    groups: dict[tuple[str, str], list[Page]] = defaultdict(list)
    for page in pages:
        groups[(page.family, page.category)].append(page)

    pairs: list[tuple[float, Page, Page]] = []
    for docs in groups.values():
        if require_version_contrast:
            docs = [page for page in docs if page.version_hint]
        docs = sorted(docs, key=lambda item: (-item.quality, item.title_clean))[:limit_per_group]
        for left, right in itertools.combinations(docs, 2):
            if require_version_contrast:
                if not left.version_hint or not right.version_hint:
                    continue
                if left.version_hint == right.version_hint:
                    continue
            similarity = jaccard(left, right)
            if similarity < 0.03:
                continue
            score = similarity + (left.quality + right.quality) / 2000
            pairs.append((score, left, right))

    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def select_contrast_pairs(pages: list[Page], excluded: set[str]) -> list[tuple[Page, Page]]:
    available = [page for page in pages if page.page_id not in excluded]
    by_family: dict[str, list[Page]] = defaultdict(list)
    for page in available:
        by_family[page.family].append(page)

    selected: list[tuple[Page, Page]] = []
    for family, target in MULTI_CONTRAST_TARGETS.items():
        candidates = pair_candidates(
            by_family.get(family, []),
            require_version_contrast=True,
            limit_per_group=80,
        )
        used: set[str] = set()
        category_counts: Counter[str] = Counter()
        chosen: list[tuple[Page, Page]] = []
        for score, left, right in candidates:
            left_years = set(YEAR_RE.findall(left.version_hint or ""))
            right_years = set(YEAR_RE.findall(right.version_hint or ""))
            if left_years == right_years or score < 0.15:
                continue
            if left.page_id in used or right.page_id in used:
                continue
            if category_counts[left.category] >= 2:
                continue
            chosen.append((left, right))
            used.update((left.page_id, right.page_id))
            category_counts[left.category] += 1
            if len(chosen) >= target:
                break
        if len(chosen) < target:
            print(
                f"warning: family {family} only selected {len(chosen)}/{target} contrast pairs",
                file=sys.stderr,
            )
        selected.extend(chosen)
    return selected


def select_general_pairs(pages: list[Page], excluded: set[str]) -> list[tuple[Page, Page]]:
    available = [page for page in pages if page.page_id not in excluded]
    by_family: dict[str, list[Page]] = defaultdict(list)
    for page in available:
        by_family[page.family].append(page)

    selected: list[tuple[Page, Page]] = []
    used = set(excluded)
    for family, target in MULTI_GENERAL_TARGETS.items():
        family_pages = by_family.get(family, [])
        candidates = pair_candidates(family_pages, require_version_contrast=False)

        by_category: dict[str, list[tuple[float, Page, Page]]] = defaultdict(list)
        for score, left, right in candidates:
            by_category[left.category].append((score, left, right))
        order = sorted(by_category, key=lambda key: (-len(by_category[key]), key))

        chosen: list[tuple[Page, Page]] = []
        while len(chosen) < target:
            progressed = False
            for category in order:
                bucket = by_category[category]
                while bucket:
                    _, left, right = bucket.pop(0)
                    if left.page_id in used or right.page_id in used:
                        continue
                    chosen.append((left, right))
                    used.update((left.page_id, right.page_id))
                    progressed = True
                    break
                if len(chosen) >= target:
                    break
            if not progressed:
                break

        if len(chosen) < target:
            remaining = [page for page in family_pages if page.page_id not in used]
            fallback = sorted(remaining, key=lambda item: (-item.quality, item.title_clean))
            while len(chosen) < target and len(fallback) >= 2:
                left = fallback.pop(0)
                right = fallback.pop(0)
                chosen.append((left, right))
                used.update((left.page_id, right.page_id))
            if len(chosen) < target:
                print(
                    f"warning: family {family} only selected {len(chosen)}/{target} multi pairs",
                    file=sys.stderr,
                )
        selected.extend(chosen)

    return selected


def page_meta(page: Page) -> str:
    lines = [
        f"标题：{page.title}",
        f"产品家族：{page.family}",
        f"产品线：{page.line or '未标注'}",
        f"目录：{page.category}",
    ]
    if page.version_hint:
        lines.append(f"版本范围：{page.version_hint}")
    else:
        lines.append("版本范围：未标注")
    return "\n".join(lines)


def page_block(index: int, page: Page, limit: int = 2200) -> str:
    content = clean_content(page.answer_text)[:limit]
    return f"【页面 {index}】\n{page_meta(page)}\n\n内容：\n{content}"


def build_single_messages(page: Page) -> list[Any]:
    prompt = f"""请根据下面这条知识页面，模拟一个真实用户会在单轮咨询中提出的问题。

要求：
1. 使用自然、口语化的中文，像真实用户描述现象或询问操作方法。
2. 问题必须能由该页面内容回答，但不要直接复制标题，也不要泄露答案。
3. 不要出现“根据资料”“知识库”“参考文档”“页面”等评测痕迹。
4. 如果页面有版本范围，问题中必须自然带上对应年份；如果没有版本范围，不要自行编造版本号。
5. 产品名称必须与元数据一致，不要把中望流体仿真写成中望3D，也不要把 ZWCAD 和 ZW3D 混用。
6. 只输出 JSON：{{"question":"..."}}

{page_block(1, page)}"""
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]


def build_multi_messages(pages: list[Page], contrast: bool) -> list[Any]:
    if contrast:
        task = """下面两条页面来自同一产品模块或相近功能领域，但标注了不同的版本范围。请生成一个真实用户单轮问题，询问用户在不同版本下应如何分别处理或有哪些差异。
问题必须同时依赖两条页面才能回答，必须同时提到两条页面涉及的版本，并使用“区别”“差异”“分别”等表达。"""
    else:
        task = """下面两条页面来自同一产品/模块。请生成一个真实用户单轮问题，该问题必须同时参考两条页面才能完整回答。
可以把两个相关疑问自然地放进同一个用户场景，但不要写成生硬的拼接。"""

    prompt = f"""{task}

要求：
1. 使用自然、口语化的中文，像真实用户在一次咨询中提出的问题。
2. 不要直接复制标题，不要出现“知识库”“页面”“根据资料”等评测痕迹。
3. 如果页面有版本范围，问题中要自然带上对应年份；如果两条页面都没有版本范围，不要自行编造版本号。
4. 产品名称必须与元数据一致，不要把中望流体仿真写成中望3D，也不要把 ZWCAD 和 ZW3D 混用。
5. 只输出 JSON：{{"question":"..."}}

{page_block(1, pages[0])}

{page_block(2, pages[1])}"""
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]


def normalize_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.replace("★", "").lower())


def validate_question(
    question: str,
    pages: list[Page],
    contrast: bool = False,
    max_length: int = 120,
) -> str:
    question = question.strip()
    if len(question) < 10:
        raise ValueError("问题过短")
    if len(question) > max_length:
        raise ValueError("问题过长")

    normalized = normalize_text(question)
    for page in pages:
        if SequenceMatcher(None, normalized, normalize_text(page.title_clean)).ratio() > 0.9:
            raise ValueError("问题过于接近页面标题")

    question_years = set(YEAR_RE.findall(question))
    hint_years = [set(YEAR_RE.findall(page.version_hint or "")) for page in pages]
    all_hint_years = set().union(*hint_years) if hint_years else set()
    if all_hint_years and not (question_years & all_hint_years):
        raise ValueError("问题缺少版本范围")
    if not all_hint_years and question_years:
        raise ValueError("问题包含了来源中不存在的版本号")

    if contrast:
        if not re.search(r"区别|差异|不同|分别|对比|版本", question):
            raise ValueError("版本对比问题缺少对比表达")
        for years in hint_years:
            if years and not (question_years & years):
                raise ValueError("版本对比问题没有同时提到两个版本")

    families = {page.family for page in pages}
    if "ZWSIM" in families and "中望3D" in question:
        raise ValueError("把仿真产品误写成了中望3D")
    if any(family.startswith("ZW3D") for family in families):
        if "中望CAD" in question or "ZWCAD" in question:
            raise ValueError("把 ZW3D 产品误写成了 ZWCAD")
    if any(family.startswith("ZWCAD") for family in families):
        if "中望3D" in question or "ZW3D" in question:
            raise ValueError("把 ZWCAD 产品误写成了 ZW3D")

    return question


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型没有返回 JSON")
    return json.loads(text[start : end + 1])


def invoke_json(
    llm: ChatOpenAI,
    messages: list[Any],
    validator: Callable[[dict[str, Any]], str],
    retries: int = 3,
) -> str:
    conversation = list(messages)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = llm.invoke(conversation)
            payload = parse_json(_message_text(response))
            return validator(payload)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                conversation = list(messages) + [
                    HumanMessage(
                        content=f"上一次输出不符合要求：{exc}。请严格执行要求，重新生成，只输出 JSON。"
                    )
                ]
                time.sleep(0.5 * (attempt + 1))
    raise ValueError(str(last_error) if last_error else "模型生成失败")


def judge_multi(llm: ChatOpenAI, question: str, pages: list[Page]) -> bool:
    prompt = f"""用户问题：
{question}

{page_block(1, pages[0], limit=1500)}

{page_block(2, pages[1], limit=1500)}

要完整回答这个问题，是否必须同时参考两条页面？只输出 MULTI 或 SINGLE。"""
    try:
        response = llm.invoke(
            [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        text = _message_text(response).upper()
        match = re.search(r"\b(MULTI|SINGLE)\b", text)
        if match:
            return match.group(1) == "MULTI"
    except Exception as exc:
        print(f"warning: multi judge failed: {exc}", file=sys.stderr)
    return True


def fallback_single(page: Page) -> str:
    product = page.line or page.family
    return f"我在使用{product}时遇到“{page.title_clean}”这个情况，应该怎么处理？"


def fallback_multi(pages: list[Page], contrast: bool) -> str:
    product = pages[0].line or pages[0].family
    if contrast:
        years = []
        for page in pages:
            years.extend(YEAR_RE.findall(page.version_hint or ""))
        unique_years = list(dict.fromkeys(years))
        topic = re.sub(r"[（(][^）)]*20\d{2}[^）)]*[）)]", "", pages[0].title_clean).strip()
        if len(unique_years) >= 2:
            return f"{product}在{unique_years[0]}和{unique_years[1]}版本中，{topic}的操作有什么区别？"
        return f"{product}在不同版本中，{topic}的操作有什么区别？"

    left = pages[0].title_clean[:45]
    right = pages[1].title_clean[:45]
    return f"我在使用{product}时遇到两个问题：一个是“{left}”，另一个是“{right}”，分别应该怎么处理？"


def generate_single(llm: ChatOpenAI, page: Page) -> tuple[str, bool, str]:
    try:
        question = invoke_json(
            llm,
            build_single_messages(page),
            lambda payload: validate_question(str(payload.get("question") or ""), [page]),
        )
        return question, False, ""
    except Exception as exc:
        print(f"warning: single fallback {page.page_id}: {exc}", file=sys.stderr)
        return fallback_single(page), True, str(exc)


def generate_multi(llm: ChatOpenAI, pages: list[Page], contrast: bool) -> tuple[str, bool, str]:
    messages = build_multi_messages(pages, contrast)
    last_error = ""
    for attempt in range(3):
        try:
            question = invoke_json(
                llm,
                messages,
                lambda payload: validate_question(
                    str(payload.get("question") or ""),
                    pages,
                    contrast=contrast,
                ),
                retries=2,
            )
        except Exception as exc:
            last_error = str(exc)
            print(f"warning: multi generation failed {pages[0].page_id}: {exc}", file=sys.stderr)
            break

        if contrast or judge_multi(llm, question, pages):
            return question, False, ""

        last_error = "问题只依赖单条知识"
        messages = list(messages) + [
            HumanMessage(
                content="上一次问题可以只靠其中一条页面回答。请重新生成一个必须同时依赖两条页面才能完整回答的问题，只输出 JSON。"
            )
        ]

    print(f"warning: multi fallback {pages[0].page_id}: {last_error}", file=sys.stderr)
    return fallback_multi(pages, contrast), True, last_error


def reference_payload(page: Page) -> dict[str, Any]:
    return {
        "page_id": page.page_id,
        "title": page.title,
        "title_clean": page.title_clean,
        "url": page.url,
        "product_family": page.family,
        "product_line": page.line or None,
        "category": page.category,
        "version_hint": page.version_hint,
        "path": list(page.path),
    }


def build_record(task: Task, question: str, fallback: bool, error: str) -> dict[str, Any]:
    references = [reference_payload(page) for page in task.pages]
    families = {page.family for page in task.pages}
    lines = {page.line for page in task.pages}
    hints = list(dict.fromkeys(page.version_hint for page in task.pages if page.version_hint))

    return {
        "id": task.task_id,
        "question": question,
        "question_type": task.kind,
        "generation_mode": task.mode,
        "num_references": len(references),
        "reference_ids": [page.page_id for page in task.pages],
        "references": references,
        "product_family": next(iter(families)) if len(families) == 1 else "mixed",
        "product_line": next(iter(lines)) if len(lines) == 1 and next(iter(lines)) else None,
        "category": task.pages[0].category if len({p.category for p in task.pages}) == 1 else "mixed",
        "version_hint": "；".join(hints) if hints else None,
        "version_hints": hints,
        "has_version": bool(hints),
        "fallback": fallback,
        "generation_error": error or None,
    }


def build_llm(model: str) -> ChatOpenAI:
    api_key = os.getenv("MAIN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MAIN_API_KEY is not set in .env")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=os.getenv(
            "MAIN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        temperature=0.7,
        max_tokens=512,
        timeout=90,
        max_retries=2,
    )


def validate_dataset(records: list[dict[str, Any]], expected_single: int, expected_multi: int) -> None:
    if len(records) != expected_single + expected_multi:
        raise ValueError(f"expected {expected_single + expected_multi} records, got {len(records)}")

    singles = [record for record in records if record["question_type"] == "single"]
    multis = [record for record in records if record["question_type"] == "multi"]
    if len(singles) != expected_single or len(multis) != expected_multi:
        raise ValueError(
            f"expected {expected_single} singles and {expected_multi} multis, "
            f"got {len(singles)} and {len(multis)}"
        )

    seen_questions: set[str] = set()
    seen_pages: set[str] = set()
    for record in records:
        question = record["question"]
        key = normalize_text(question)
        if not key or key in seen_questions:
            raise ValueError(f"duplicate or empty question: {question}")
        seen_questions.add(key)

        page_ids = record["reference_ids"]
        if len(page_ids) != record["num_references"]:
            raise ValueError(f"reference count mismatch: {record['id']}")
        for page_id in page_ids:
            if page_id in seen_pages:
                raise ValueError(f"page reused across questions: {page_id}")
            seen_pages.add(page_id)

        if record["question_type"] == "multi" and len(page_ids) < 2:
            raise ValueError(f"multi question has fewer than 2 references: {record['id']}")


def write_outputs(
    output_dir: Path,
    records: list[dict[str, Any]],
    stats: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "questions.jsonl"
    json_path = output_dir / "questions.json"
    stats_path = output_dir / "stats.json"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(records)} questions to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=os.getenv("MAIN_MODEL", DEFAULT_MODEL))
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Select pages only, without calling the LLM")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / ".env")
    random.seed(args.seed)

    pages, source_total = load_pages(args.source)
    print(f"loaded {len(pages)} usable pages from {source_total} JSON files")
    if len(pages) < 200:
        raise RuntimeError("not enough usable pages")

    contrast_pairs = select_contrast_pairs(pages, set())
    used = {page.page_id for pair in contrast_pairs for page in pair}
    singles = select_singles(pages, used)
    used.update(page.page_id for page in singles)
    general_pairs = select_general_pairs(pages, used)

    if len(singles) != 75 or len(contrast_pairs) + len(general_pairs) != 25:
        raise RuntimeError(
            f"selection mismatch: {len(singles)} singles, "
            f"{len(contrast_pairs) + len(general_pairs)} multis"
        )

    tasks: list[Task] = []
    for index, page in enumerate(singles, start=1):
        tasks.append(Task(f"single-{index:03d}", "single", "single", [page]))
    multi_index = 1
    for pair in contrast_pairs:
        tasks.append(Task(f"multi-{multi_index:03d}", "multi", "version_contrast", list(pair)))
        multi_index += 1
    for pair in general_pairs:
        tasks.append(Task(f"multi-{multi_index:03d}", "multi", "multi_knowledge", list(pair)))
        multi_index += 1

    print(
        f"selected {len(singles)} singles, {len(contrast_pairs)} contrast pairs, "
        f"{len(general_pairs)} general pairs"
    )
    version_singles = sum(1 for page in singles if page.version_hint)
    print(f"version-specific singles: {version_singles}")

    if args.dry_run:
        for task in tasks[:3]:
            print(task.task_id, task.pages[0].title, task.pages[0].version_hint)
        return

    llm = build_llm(args.model)
    results: dict[str, tuple[str, bool, str]] = {}

    def run(task: Task) -> tuple[str, tuple[str, bool, str]]:
        if task.kind == "single":
            return task.task_id, generate_single(llm, task.pages[0])
        return task.task_id, generate_multi(llm, task.pages, task.mode == "version_contrast")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                task_id, result = future.result()
            except Exception as exc:
                print(f"error: {task.task_id}: {exc}", file=sys.stderr)
                task_id = task.task_id
                result = (fallback_single(task.pages[0]) if task.kind == "single" else fallback_multi(task.pages, task.mode == "version_contrast"), True, str(exc))
            results[task_id] = result
            if done % 10 == 0 or done == len(tasks):
                print(f"generated {done}/{len(tasks)}", file=sys.stderr)

    records = [build_record(task, *results[task.task_id]) for task in tasks]
    validate_dataset(records, 75, 25)

    family_counts = Counter(record["product_family"] for record in records)
    mode_counts = Counter(record["generation_mode"] for record in records)
    version_count = sum(1 for record in records if record["has_version"])
    fallback_count = sum(1 for record in records if record["fallback"])
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(args.source),
        "source_json_files": source_total,
        "usable_pages": len(pages),
        "llm_model": args.model,
        "seed": args.seed,
        "total": len(records),
        "question_types": dict(Counter(record["question_type"] for record in records)),
        "generation_modes": dict(mode_counts),
        "families": dict(family_counts),
        "version_questions": version_count,
        "fallback_questions": fallback_count,
        "unique_reference_pages": len({pid for r in records for pid in r["reference_ids"]}),
    }
    write_outputs(args.output_dir, records, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
