"""Build publication SVG and PNG from the operation scoring prompt and rubric."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
WIDTH = 2000
LEFT, RIGHT, MAIN_X = 54, 1946, 364
MAIN_WIDTH = RIGHT - MAIN_X - 20
GREEN, RED, BLACK = "#548235", "#c00000", "#111111"


def locate_font(explicit, candidates):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError("Font file does not exist: " + str(path))
        return path
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return path
    raise ValueError("Specify an installed Chinese font with --font and --bold-font.")


def build_figure(output_dir, font_path, bold_path):
    prompt_path = ROOT / "prompts/judge_operation.txt"
    rubric_path = ROOT / "configs/rubrics.json"
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))["操作方案生成"]
    dimensions = rubric["dimensions"]
    if len(dimensions) != 5 or not math.isclose(sum(d["weight"] for d in dimensions), 1):
        raise ValueError("The figure requires five dimensions whose weights sum to 1.")
    for dimension in dimensions:
        signature = f'{dimension["key"]}，权重{dimension["weight"]:.2f}'
        if signature not in prompt or dimension["description"] not in prompt:
            raise ValueError("Prompt and rubric disagree for " + dimension["key"])

    fonts = {
        "body": ImageFont.truetype(str(font_path), 34),
        "heading": ImageFont.truetype(str(bold_path), 35),
        "side": ImageFont.truetype(str(font_path), 45),
        "title": ImageFont.truetype(str(bold_path), 49),
    }
    events = []

    def text_event(x, y, value, style="body", color=BLACK):
        events.append(("text", x, y, value, style, color))

    def wrap(value, style="body", width=MAIN_WIDTH):
        lines, current = [], ""
        for character in re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|.', value):
            if current and fonts[style].getlength(current + character) > width:
                lines.append(current)
                current = character
            else:
                current += character
        if current:
            lines.append(current)
        return lines or [""]

    def paragraph(value, y, style="body", color=BLACK, indent=0):
        for line in wrap(value, style, MAIN_WIDTH - indent):
            text_event(MAIN_X + indent, y, line, style, color)
            y += 46
        return y + 8

    title = "评分提示词工程构建示例——操作方案生成层"
    title_width = fonts["title"].getlength(title)
    text_event((WIDTH - title_width) / 2, 69, title, "title")
    events.extend([("line", LEFT, 52, RIGHT, 52, 5), ("line", LEFT, 135, RIGHT, 135, 5)])
    y = 168
    sections = []
    current = []
    for line in prompt.splitlines():
        if line in ("【评分维度与权重】", "【评分规则】") and current:
            sections.append(current)
            current = []
        current.append(line)
    sections.append(current)
    labels = [("提示词构成", "元素"), ("评分维度", "与权重"), ("评分规则", "与输出")]
    for index, (section, label) in enumerate(zip(sections, labels)):
        color = GREEN if index == 0 else RED
        top = y
        for line in section:
            if not line:
                continue
            if line.startswith("【") and line.endswith("】"):
                y = paragraph(line[1:-1] + "：", y, "heading", color)
            elif line.startswith("维度") and "）：" in line:
                heading, details = line.split("）：", 1)
                y = paragraph(heading + "）：", y, "heading", RED)
                y = paragraph(details, y, indent=24)
            else:
                y = paragraph(line, y)
        for number, word in enumerate(label):
            text_event(LEFT + 20, top + 4 + number * 61, word, "side", color)
        y += 23
        if index < 2:
            events.append(("line", MAIN_X, y - 9, RIGHT, y - 9, 1.2, "#d9d9d9"))
    bottom = y + 5
    events.append(("line", LEFT, bottom, RIGHT, bottom, 5))
    height = math.ceil(bottom + 42)

    metadata = {
        "title": title,
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "rubric_sha256": hashlib.sha256(rubric_path.read_bytes()).hexdigest(),
        "weights": {d["key"]: d["weight"] for d in dimensions},
        "prompt": prompt,
    }
    svg = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">',
        "<title>" + escape(title) + "</title>",
        "<desc>以方案任务覆盖度为核心，五维权重为0.20、0.40、0.20、0.10、0.10。</desc>",
        "<metadata>" + escape(json.dumps(metadata, ensure_ascii=False)) + "</metadata>",
        f'<rect width="{WIDTH}" height="{height}" fill="white"/>',
    ]
    scale = 2
    canvas = Image.new("RGB", (WIDTH * scale, height * scale), "white")
    draw = ImageDraw.Draw(canvas)
    png_fonts = {name: ImageFont.truetype(str(bold_path if name in ("title", "heading") else font_path), f.size * scale) for name, f in fonts.items()}
    for event in events:
        if event[0] == "text":
            _, x, yy, value, style, color = event
            font = fonts[style]
            family = "SimHei, Noto Sans CJK SC, sans-serif" if style in ("title", "heading") else "SimSun, Noto Serif CJK SC, serif"
            svg.append(f'<text x="{x:.2f}" y="{yy:.2f}" dominant-baseline="text-before-edge" font-family="{family}" font-size="{font.size}" fill="{color}">{escape(value)}</text>')
            draw.text((round(x * scale), round(yy * scale)), value, fill=color, font=png_fonts[style], anchor="lt")
        else:
            _, x1, y1, x2, y2, width, *color_value = event
            color = color_value[0] if color_value else BLACK
            svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
            draw.line((round(x1*scale), round(y1*scale), round(x2*scale), round(y2*scale)), fill=color, width=max(1,round(width*scale)))
    svg.append("</svg>")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / "figure2_scoring_prompt.svg"
    png_path = output_dir / "figure2_scoring_prompt.png"
    svg_path.write_text("\n".join(svg)+"\n", encoding="utf-8")
    canvas.save(png_path, dpi=(600, 600), optimize=True)
    return {"svg": str(svg_path), "png": str(png_path), "svg_dimensions": [WIDTH, height], "png_dimensions": list(canvas.size), "weights": metadata["weights"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--bold-font", type=Path)
    args = parser.parse_args()
    regular = locate_font(args.font, ["C:/Windows/Fonts/simsun.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", "/System/Library/Fonts/Supplemental/Songti.ttc"])
    bold = locate_font(args.bold_font, ["C:/Windows/Fonts/simhei.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", str(regular)])
    print(json.dumps(build_figure(args.output_dir, regular, bold), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
