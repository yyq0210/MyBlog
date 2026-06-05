import re
from pathlib import Path

SRC = Path(r"C:\Users\Yuyan\Desktop\my-blog\source\_posts\linear-attention.md.bak")
OUT = Path(r"C:\Users\Yuyan\Desktop\my-blog\source\_posts\linear-attention.md")


def wrap_long_lines(body: str, max_len: int = 95) -> str:
    lines: list[str] = []
    for raw in body.split("\n"):
        line = raw.rstrip()
        if len(line) <= max_len or "\\\\" in line or line.strip().startswith("\\begin"):
            lines.append(line)
            continue
        if "\\quad" in line:
            parts = line.split("\\quad")
            chunk = ""
            for i, part in enumerate(parts):
                piece = ("\\quad " if i else "") + part.lstrip()
                if len(chunk) + len(piece) > max_len and chunk.strip():
                    lines.append(chunk.rstrip() + " \\\\")
                    chunk = piece
                else:
                    chunk += piece
            if chunk.strip():
                lines.append(chunk.rstrip())
        else:
            lines.append(line)
    return "\n".join(lines)


def collapse_math_blocks(text: str) -> str:
    """Join each $$...$$ block into one line so Markdown won't break math."""
    lines = text.split("\n")
    out: list[str] = []
    in_math = False
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        body = " ".join(line.strip() for line in buf if line.strip())
        out.append("$$")
        out.append(body)
        out.append("$$")
        out.append("")
        buf = []

    for line in lines:
        if line.strip() == "$$":
            if in_math:
                flush()
                in_math = False
            else:
                if out and out[-1] != "":
                    out.append("")
                in_math = True
        elif in_math:
            buf.append(line)
        else:
            out.append(line.rstrip())

    if in_math:
        flush()

    return "\n".join(out).rstrip() + "\n"


def apply_content_fixes(text: str) -> str:
    text = text.replace("![DeltaBet](./linear-attention/1.png)", "![DeltaNet](1.png)")
    text = text.replace("![DeltaBet](./linear-attention/2.png)", "![DeltaNet](2.png)")
    text = text.replace("![DeltaBet](./linear-attention/3.png)", "![DeltaNet](3.png)")

    text = text.replace(
        r"\mathbf{H}_{[t]}^r = \sum_{t=1}^r \mathbf{u}_{[t]}^i \mathbf{k}_{[t]}^{i^T}",
        r"\mathbf{H}_{[t]}^r = \sum_{i=1}^r \mathbf{u}_{[t]}^i \mathbf{k}_{[t]}^{i^T}",
    )

    text = text.replace(
        "其中u、w的求解采用**UT变换**求解如下\n$$\n其中 M_{-1} = M - I 表示对角线元素为 0 的严格下三角掩码矩阵。\n$$",
        "其中 u、w 的求解采用 **UT 变换**，其中 $M_{-1} = M - I$ 表示对角线元素为 0 的严格下三角掩码矩阵。",
    )

    text = text.replace(
        "因此，要求 \n$$\n\\mathbf{U}_{[t]}、\\mathbf{W}_{[t]}\n$$\n核心在于计算：",
        "因此，要求 $\\mathbf{U}_{[t]}$、$\\mathbf{W}_{[t]}$，核心在于计算：",
    )

    text = text.replace(
        "接下来处理 U、W，采用**UT变换**求解如下\n$$\n\\mathbf u_{[t]} 和 \\mathbf w_{[t]}\n$$\n\n\n"
        "其中\n$$\nM_{-1}=M-I\n$$\n表示主对角线为零的严格下三角掩码。",
        "接下来处理 U、W，采用 **UT 变换**求解 $\\mathbf{u}_{[t]}$ 和 $\\mathbf{w}_{[t]}$。\n\n"
        "其中 $M_{-1}=M-I$ 表示主对角线为零的严格下三角掩码。",
    )

    text = text.replace(
        "最终的 chunk-wise 表达式\n$$\n\n$$\n",
        "最终的 chunk-wise 表达式\n",
    )

    text = text.replace(
        "S_t^r = S_{[t]}^0 - \\left( S_{[t]}^0 \\sum_{i=1}^r w_i^t k_i^r \\right) + \\sum_{i=1}^r u_i^t k_i^r = S_{[t]}^0 + \\sum_{i=1}^r \\left( u_i^t - S_{[t]}^0 w_i^t \\right) k_i^r,",
        "\\mathbf{S}_{[t]}^r = \\mathbf{S}_{[t]}^0 + \\sum_{i=1}^r \\left( \\mathbf{u}_{[t]}^i - \\mathbf{S}_{[t]}^0 \\mathbf{w}_{[t]}^i \\right) \\mathbf{k}_{[t]}^{i\\top},",
    )
    text = text.replace(
        "\\sigma_t^r = S_t^r q_t^r = S_{[t]}^0 q_t^r + \\sum_{i=1}^r \\left( u_i^t - S_{[t]}^0 w_i^t \\right) \\left( k_i^r q_i^t \\right).",
        "\\mathbf{o}_{[t]}^r = \\mathbf{S}_{[t]}^r \\mathbf{q}_{[t]}^r = \\mathbf{S}_{[t]}^0 \\mathbf{q}_{[t]}^r + \\sum_{i=1}^r \\left( \\mathbf{u}_{[t]}^i - \\mathbf{S}_{[t]}^0 \\mathbf{w}_{[t]}^i \\right) \\left( \\mathbf{k}_{[t]}^{i\\top} \\mathbf{q}_{[t]}^r \\right).",
    )

    text = text.replace("P_{a}^{c}=P_{a}^{b}*P_{b}^c", "P_{a}^{c}=P_{a}^{b} P_{b}^c")
    text = text.replace("S_n = \\sum_{t=1}^n u_t k_t^T", "S_n = \\sum_{i=1}^n u_i k_i^T")

    text = text.replace(
        r"\in \mathbb{R}^d" + "\n" + r"\mathbf{u}_{[t]}^r",
        r"\in \mathbb{R}^d" + "\n\n$$\n\n$$\n" + r"\mathbf{u}_{[t]}^r",
    )

    text = text.replace(
        "=\beta_{2}v_{2}k_{2}^T\nS_{t}=\\sum",
        "=\beta_{2}v_{2}k_{2}^T\n$$\n\n$$\nS_{t}=\\sum",
    )

    return text


def validate(text: str) -> list[str]:
    issues = []
    if "\\_" in text:
        issues.append("found \\_ escape (breaks KaTeX subscripts)")
    lines = text.split("\n")
    in_math = False
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if s == "$$":
            in_math = not in_math
            continue
        if in_math and not s:
            issues.append(f"line {i}: blank line inside math block")
        if not in_math and s == "=":
            issues.append(f"line {i}: standalone '=' outside math")
    if in_math:
        issues.append("unclosed $$ at EOF")
    return issues


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    text = apply_content_fixes(text)
    text = collapse_math_blocks(text)
    issues = validate(text)
    OUT.write_text(text, encoding="utf-8")
    delim = sum(1 for line in text.splitlines() if line.strip() == "$$")
    print(f"Wrote {OUT} ({len(text.splitlines())} lines, {delim // 2} math blocks)")
    if issues:
        print(f"Warnings: {len(issues)}")
        for item in issues[:10]:
            print(" ", item)
    else:
        print("Validation passed")


if __name__ == "__main__":
    main()
