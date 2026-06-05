"""Collapse multi-line $$ blocks so Markdown does not break math rendering."""
from pathlib import Path

SRC = Path(r"C:\Users\Yuyan\Desktop\my-blog\source\_posts\linear-attention.md")


def collapse_math_blocks(text: str) -> str:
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


def validate(text: str) -> list[str]:
    issues: list[str] = []
    in_math = False
    for i, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        if s == "$$":
            in_math = not in_math
            continue
        if in_math and not s:
            issues.append(f"line {i}: blank inside math")
        if in_math and s == "=":
            issues.append(f"line {i}: standalone = inside math")
        if not in_math and s == "=":
            issues.append(f"line {i}: standalone = outside math")
    if in_math:
        issues.append("unclosed $$")
    return issues


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    fixed = collapse_math_blocks(text)
    issues = validate(fixed)
    SRC.write_text(fixed, encoding="utf-8")
    blocks = sum(1 for line in fixed.splitlines() if line.strip() == "$$") // 2
    print(f"Fixed {SRC} ({blocks} math blocks)")
    if issues:
        print(f"Remaining issues: {len(issues)}")
        for item in issues[:15]:
            print(" ", item)
    else:
        print("Validation passed")


if __name__ == "__main__":
    main()
