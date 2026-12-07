#!/usr/bin/env python3
"""Add product tags to leaf JSON files, derived from the page path."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Product/module folder names. Topic folders (启动/安装/授权/打印/图层/...) are
# deliberately excluded: they stay in the path but do not become product tags.
PRODUCT_COMPONENTS = {
    # ZWCAD sub-products / modules
    "ZWCAD机械版",
    "ZWCAD建筑版",
    "ZWCAD水暖电",
    "ZWCAD EC",
    "ZWCAD地理信息",
    "中望景园",
    "ZWPlant",
    "ZWCAD龙腾冲压模具",
    # ZW3D modules
    "ZW3D零件设计",
    "ZW3D工程图",
    "ZW3D装配",
    "ZW3D钣金",
    "ZW3D模具设计",
    "ZW3D电极设计",
    "ZW3D焊件",
    "ZW3D点云",
    "ZW3D运动",
    "CAM加工",
    "ZW3D数据转换",
    "ZW3D查询测量",
    # ZWSIM modules
    "中望结构仿真",
    "中望流体仿真",
    "中望电磁仿真",
    "ZWMeshWorks",
    # PLM products / integration products
    "ZWTeammate",
    "ZWTeamworks",
    "集成接口产品",
    "Teamcenter集成接口",
    "Windchill集成接口",
    # Education products
    "机械CAD教育版",
    "建筑CAD教育版",
    "水暖电CAD教育版",
    "中望3D教育版",
    "CADBro教育版",
    "3D One AI",
    "3D One Cut",
    "3D One Plus",
    "3DOne软件",
    "Cloud 3D One",
    "i3DOne社区",
    "中望机械答题软件",
    "中望机械识图软件",
    "中望三视图考评软件",
    "CAD图纸评分软件（机械版）",
    "中望龙腾塑胶，冲压模具",
    # Subscription product
    "ZWCAD个人订阅版",
}

# Education products that are editions of a base product.
EDU_BASE = {
    "机械CAD教育版": ["ZWCAD", "ZWCAD机械版"],
    "建筑CAD教育版": ["ZWCAD", "ZWCAD建筑版"],
    "水暖电CAD教育版": ["ZWCAD", "ZWCAD水暖电"],
    "中望3D教育版": ["ZW3D"],
    "中望龙腾塑胶，冲压模具": ["ZWCAD", "ZWCAD龙腾冲压模具"],
}

# Families that are themselves the product line when no module folder exists.
NARROW_FAMILIES = {
    "BCSTD",
    "BCTLD",
    "Cloud2D",
    "CAD看图大师",
    "ZWCAD API",
    "ZWCAD Linux",
    "ZW3D Linux",
}


def build_tags(path):
    if len(path) < 3 or path[0] != "Technical Knowledge Base":
        raise ValueError(f"unexpected path: {path}")
    family = path[1]
    tags = []

    def add(tag):
        if tag and tag not in tags:
            tags.append(tag)

    add(family)

    if family == "ZWCAD Linux":
        add("ZWCAD")
        add("Linux")
    elif family == "ZW3D Linux":
        add("ZW3D")
        add("Linux")
    elif family == "ZWCAD API":
        add("ZWCAD")
        add("API")

    components = [part for part in path[2:-1] if part in PRODUCT_COMPONENTS]

    if family == "教育产品":
        add("教育产品")
        for component in components:
            add(component)
            for base in EDU_BASE.get(component, []):
                add(base)
    elif family == "订阅版":
        for component in components:
            add(component)
        if "ZWCAD个人订阅版" in components:
            add("ZWCAD")
    else:
        for component in components:
            add(component)

    if components:
        line = components[-1]
    elif family in NARROW_FAMILIES:
        line = family
    else:
        line = None

    return family, tags, line


def process_file(path, out_root, data_root, dry_run):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    family, tags, line = build_tags(data.get("path", []))
    data["product_family"] = family
    data["product_tags"] = tags
    data["product_line"] = line

    if dry_run:
        return data

    if out_root:
        target = out_root / path.relative_to(data_root)
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target = path

    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, target)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="source-data")
    parser.add_argument("--out", default=None, help="write tagged copies here instead of in-place")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()

    data_root = Path(args.data_dir).resolve()
    out_root = Path(args.out).resolve() if args.out else None
    files = sorted(data_root.rglob("*.json"))

    if not files:
        sys.exit(f"no json files under {data_root}")

    families = Counter()
    lines = Counter()
    tag_counts = Counter()
    warnings = []
    samples = []
    processed = 0

    for path in files:
        try:
            data = process_file(path, out_root, data_root, args.dry_run)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{path}: {exc}")
            continue

        processed += 1
        families[data["product_family"]] += 1
        lines[data["product_line"] or "(none)"] += 1
        tag_counts.update(data["product_tags"])
        if len(samples) < args.samples:
            samples.append(
                {
                    "file": str(path.relative_to(data_root)),
                    "family": data["product_family"],
                    "tags": data["product_tags"],
                    "line": data["product_line"],
                }
            )

    print(f"processed: {processed}/{len(files)}")
    print(f"mode: {'dry-run' if args.dry_run else ('out=' + str(out_root) if out_root else 'in-place')}")
    print("\nfamilies:")
    for name, count in families.most_common():
        print(f"  {name}: {count}")
    print("\nproduct_line (top 25):")
    for name, count in lines.most_common(25):
        print(f"  {name}: {count}")
    print("\ntags (top 30):")
    for name, count in tag_counts.most_common(30):
        print(f"  {name}: {count}")
    print("\nsamples:")
    for sample in samples:
        print(
            f"  {sample['file']}\n"
            f"    family={sample['family']} line={sample['line']} tags={sample['tags']}"
        )
    if warnings:
        print(f"\nwarnings: {len(warnings)}")
        for warning in warnings[:20]:
            print(f"  {warning}")
        sys.exit(1)


if __name__ == "__main__":
    main()
