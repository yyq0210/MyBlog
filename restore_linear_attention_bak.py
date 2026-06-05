# -*- coding: utf-8 -*-
"""Reconstruct original linear-attention.md from the broken fixed version."""
import re
from pathlib import Path

SRC = Path(r"C:\Users\Yuyan\Desktop\my-blog\source\_posts\linear-attention.md")
OUT = Path(r"C:\Users\Yuyan\Desktop\my-blog\source\_posts\linear-attention.md.bak")


def unescape_underscores(text: str) -> str:
    return text.replace("\\_", "_")


def reverse_content_fixes(text: str) -> str:
    text = text.replace("![DeltaNet](1.png)", "![DeltaBet](./linear-attention/1.png)")
    text = text.replace("![DeltaNet](2.png)", "![DeltaBet](./linear-attention/2.png)")
    text = text.replace("![DeltaNet](3.png)", "![DeltaBet](./linear-attention/3.png)")

    text = text.replace(
        r"\mathbf{H}_{[t]}^r = \sum_{i=1}^r \mathbf{u}_{[t]}^i \mathbf{k}_{[t]}^{i^T}",
        r"\mathbf{H}_{[t]}^r = \sum_{t=1}^r \mathbf{u}_{[t]}^i \mathbf{k}_{[t]}^{i^T}",
    )

    text = text.replace(
        "其中 u、w 的求解采用 **UT 变换**，其中 $M_{-1} = M - I$ 表示对角线元素为 0 的严格下三角掩码矩阵。",
        "其中u、w的求解采用**UT变换**求解如下\n$$\n其中 M_{-1} = M - I 表示对角线元素为 0 的严格下三角掩码矩阵。\n$$",
    )

    text = text.replace(
        "因此，要求 $\\mathbf{U}_{[t]}$、$\\mathbf{W}_{[t]}$，核心在于计算：",
        "因此，要求 \n$$\n\\mathbf{U}_{[t]}、\\mathbf{W}_{[t]}\n$$\n核心在于计算：",
    )

    new_25 = (
        "接下来处理 U、W，采用 **UT 变换**求解 $\\mathbf{u}_{[t]}$ 和 $\\mathbf{w}_{[t]}$。\n\n"
        "其中 $M_{-1}=M-I$ 表示主对角线为零的严格下三角掩码。"
    )
    old_25 = (
        "接下来处理 U、W，采用**UT变换**求解如下\n$$\n\\mathbf u_{[t]} 和 \\mathbf w_{[t]}\n$$\n\n\n"
        "其中\n$$\nM_{-1}=M-I\n$$\n表示主对角线为零的严格下三角掩码。"
    )
    text = text.replace(new_25, old_25)

    text = text.replace("P_{a}^{c}=P_{a}^{b} P_{b}^c", "P_{a}^{c}=P_{a}^{b}*P_{b}^c")
    text = text.replace("S_n = \\sum_{i=1}^n u_i k_i^T", "S_n = \\sum_{t=1}^n u_t k_t^T")
    return text


def close_open() -> str:
    return "\n$$\n\n$$\n"


def split_merged_blocks(text: str) -> str:
    """Split known merged display-math blocks using exact string anchors."""
    reps: list[tuple[str, str]] = []

    def add(old: str, new: str) -> None:
        reps.append((old, new))

    # 1.1 S_t | P+H
    add(
        "S_t = S_{t-1}(\\mathbf{I} - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top = \\sum_{i=1}^t \\beta_i(v_i k_i^\\top) \\left( \\prod_{j=i+1}^t (\\mathbf{I} - \\beta_j k_j k_j^\\top) \\right).\nP_j^i =",
        "S_t = S_{t-1}(\\mathbf{I} - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top = \\sum_{i=1}^t \\beta_i(v_i k_i^\\top) \\left( \\prod_{j=i+1}^t (\\mathbf{I} - \\beta_j k_j k_j^\\top) \\right).\n"
        + close_open()
        + "P_j^i =",
    )

    # 1.1 expansion
    add("S_{1}=\\beta_{1}v_{1}k_{1}^T\nS_{2}=", "S_{1}=\\beta_{1}v_{1}k_{1}^T\n" + close_open() + "S_{2}=")
    add(
        "=\beta_{1}v_{1}k_{1}^T(I-\\beta_{2}k_{2}k_{2}^T)+\\beta_{2}v_{2}k_{2}^T\nS_{t}=",
        "=\beta_{1}v_{1}k_{1}^T(I-\\beta_{2}k_{2}k_{2}^T)+\\beta_{2}v_{2}k_{2}^T\n" + close_open() + "S_{t}=",
    )

    # 1.2 definitions
    add(
        "P_{i}^j=\\prod_{t=i}^j(I-\\beta_{t}k_{t}k_{t}^T)\\in\\mathbb{R}^{d\\times d}\nH_{i}^j=",
        "P_{i}^j=\\prod_{t=i}^j(I-\\beta_{t}k_{t}k_{t}^T)\\in\\mathbb{R}^{d\\times d}\n" + close_open() + "H_{i}^j=",
    )
    add(
        "H_{i}^j=\\sum_{t=i}^j\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^j\\in\\mathbb{R}^{d\\times d}\n\\mathbf{S}_{[t]}^r =",
        "H_{i}^j=\\sum_{t=i}^j\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^j\\in\\mathbb{R}^{d\\times d}\n"
        + close_open()
        + "\\mathbf{S}_{[t]}^r =",
    )

    # 1.2 derivation
    add(
        "P_{t+1}^{tC+r}+\sum_{t=tC+1}^{tC+r}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC+r}\nP_{a}^{c}=",
        "P_{t+1}^{tC+r}+\\sum_{t=tC+1}^{tC+r}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC+r}\n" + close_open() + "P_{a}^{c}=",
    )
    add("P_{a}^{c}=P_{a}^{b}*P_{b}^c\nS_{tC+r}=", "P_{a}^{c}=P_{a}^{b}*P_{b}^c\n" + close_open() + "S_{tC+r}=")
    add(
        "S_{tC+r}=[\\sum_{t=1}^{tC}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC}]P_{tC+1}^{tC+r}+\\sum_{t=tC+1}^{tC+r}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC+r}=S_{tC}P_{tC+1}^{tC+r}+H_{tC+1}^{tC+r}\nS_{[t]}^{r}=",
        "S_{tC+r}=[\\sum_{t=1}^{tC}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC}]P_{tC+1}^{tC+r}+\\sum_{t=tC+1}^{tC+r}\\beta_{t}(v_{t}k_{t}^T)P_{t+1}^{tC+r}=S_{tC}P_{tC+1}^{tC+r}+H_{tC+1}^{tC+r}\n"
        + close_open()
        + "S_{[t]}^{r}=",
    )

    # 1.3 intro
    add(
        "\\mathbf{P}_{[t]}^r = \\mathbf{I} - \\sum_{i=1}^r \\mathbf{w}_{[t]}^i \\mathbf{k}_{[t]}^{i^T}, \\quad \\mathbf{H}_{[t]}^r = \\sum_{t=1}^r \\mathbf{u}_{[t]}^i \\mathbf{k}_{[t]}^{i^T} \\quad \\in \\mathbb{R}^{d \\times d}\n\\mathbf{w}_{[t]}^r =",
        "\\mathbf{P}_{[t]}^r = \\mathbf{I} - \\sum_{i=1}^r \\mathbf{w}_{[t]}^i \\mathbf{k}_{[t]}^{i^T}, \\quad \\mathbf{H}_{[t]}^r = \\sum_{t=1}^r \\mathbf{u}_{[t]}^i \\mathbf{k}_{[t]}^{i^T} \\quad \\in \\mathbb{R}^{d \\times d}\n"
        + close_open()
        + "\\mathbf{w}_{[t]}^r =",
    )
    add(
        "\\mathbf{w}_{[t]}^r = \\beta_{[t]}^r \\left( \\mathbf{k}_{[t]}^r - \\sum_{i=1}^{r-1} \\left( \\mathbf{w}_{[t]}^i (\\mathbf{k}_{[t]}^{i^T} \\mathbf{k}_{[t]}^r) \\right) \\right) \\quad \\in \\mathbb{R}^d \n\\mathbf{u}_{[t]}^r =",
        "\\mathbf{w}_{[t]}^r = \\beta_{[t]}^r \\left( \\mathbf{k}_{[t]}^r - \\sum_{i=1}^{r-1} \\left( \\mathbf{w}_{[t]}^i (\\mathbf{k}_{[t]}^{i^T} \\mathbf{k}_{[t]}^r) \\right) \\right) \\quad \\in \\mathbb{R}^d \n"
        + close_open()
        + "\\mathbf{u}_{[t]}^r =",
    )

    # S_n proof
    add(
        "S_n = \\sum_{t=1}^n u_t k_t^T \nS_n = S_{n-1}",
        "S_n = \\sum_{t=1}^n u_t k_t^T \n" + close_open() + "S_n = S_{n-1}",
    )

    # 1.4 merged S/O (if still merged)
    add(
        "$$\nS_t^r = S_{[t]}^0 - \\left( S_{[t]}^0 \\sum_{i=1}^r w_i^t k_i^r \\right) + \\sum_{i=1}^r u_i^t k_i^r = S_{[t]}^0 + \\sum_{i=1}^r \\left( u_i^t - S_{[t]}^0 w_i^t \\right) k_i^r,\n\\sigma_t^r =",
        "$$\nS_t^r = S_{[t]}^0 - \\left( S_{[t]}^0 \\sum_{i=1}^r w_i^t k_i^r \\right) + \\sum_{i=1}^r u_i^t k_i^r = S_{[t]}^0 + \\sum_{i=1}^r \\left( u_i^t - S_{[t]}^0 w_i^t \\right) k_i^r,\n"
        + close_open()
        + "\\sigma_t^r =",
    )
    add(
        "S_{[t+1]} = S_{[t]} + \\left( U_{[t+1]} - W_{[t+1]} S_{[t]}^T \\right)^T K_{[t+1]}\nO_{[t+1]} =",
        "S_{[t+1]} = S_{[t]} + \\left( U_{[t+1]} - W_{[t+1]} S_{[t]}^T \\right)^T K_{[t+1]}\n" + close_open() + "O_{[t+1]} =",
    )

    # 1.5 UT: split at each \Rightarrow step (specific anchors)
    add(")\n\\Rightarrow\n\\mathbf{U}_{[t]}", ")\n" + close_open() + "\\Rightarrow\n\\mathbf{U}_{[t]}")
    add(
        "\\mathbf{U}_{[t]}\n\\Rightarrow\n\\left(\nI",
        "\\mathbf{U}_{[t]}\n" + close_open() + "\\Rightarrow\n\\left(\nI",
    )
    add(
        "\\mathbf{V}_{[t]}\n\\Rightarrow\n\\mathbf{U}_{[t]}",
        "\\mathbf{V}_{[t]}\n" + close_open() + "\\Rightarrow\n\\mathbf{U}_{[t]}",
    )

    # 2.1 P/gamma | H
    add(
        "\\alpha_i\n\\mathbf{H}_{[t]}^{\\,r}",
        "\\alpha_i\n" + close_open() + "\\mathbf{H}_{[t]}^{\\,r}",
    )

    # 2.2 eta | u0
    add(
        "\\mathbf k_t\n\\mathbf H_t\n=\n\\sum_{i=1}^{t}\n\\frac{\\gamma_t}{\\gamma_i}",
        "\\mathbf k_t\n" + close_open() + "\\mathbf H_t\n=\n\\sum_{i=1}^{t}\n\\frac{\\gamma_t}{\\gamma_i}",
    )

    # 2.2 H equiv | P
    add(
        "\\right)\n\\mathbf P_{[t]}^{\\,r}",
        "\\right)\n" + close_open() + "\\mathbf P_{[t]}^{\\,r}",
    )

    # 2.3 at o
    add(
        "\\right)\n\\mathbf o_{[t]}^{\\,r}",
        "\\right)\n" + close_open() + "\\mathbf o_{[t]}^{\\,r}",
    )

    # 2.5 UT (gated) — same \Rightarrow anchors with \mathbf U
    add(")\n\\Rightarrow\n\\mathbf U_{[t]}", ")\n" + close_open() + "\\Rightarrow\n\\mathbf U_{[t]}")
    add(
        "\\mathbf U_{[t]}\n\\Rightarrow\n\\left(\n\\mathbf I",
        "\\mathbf U_{[t]}\n" + close_open() + "\\Rightarrow\n\\left(\n\\mathbf I",
    )
    add(
        "\\mathbf V_{[t]}\n\\Rightarrow\n\\mathbf U_{[t]}",
        "\\mathbf V_{[t]}\n" + close_open() + "\\Rightarrow\n\\mathbf U_{[t]}",
    )

    # 2.5 T and T_tilde
    add(
        "\\operatorname{Diag}(\\beta_{[t]})\n\\widetilde{\\mathbf T}_{[t]}",
        "\\operatorname{Diag}(\\beta_{[t]})\n" + close_open() + "\\widetilde{\\mathbf T}_{[t]}",
    )

    # 3.1 S | o
    add(
        "\\in \\mathbb R^{d_v\\times d_k}\n\\mathbf o_t\n=\\mathbf S_t \\mathbf q_t",
        "\\in \\mathbb R^{d_v\\times d_k}\n" + close_open() + "\\mathbf o_t\n=\\mathbf S_t \\mathbf q_t",
    )
    add(
        "\\in \\mathbb R^{d_k\\times d_k}\n\\mathbf H_{[t]}^{\\,r}",
        "\\in \\mathbb R^{d_k\\times d_k}\n" + close_open() + "\\mathbf H_{[t]}^{\\,r}",
    )

    # 3.2 w/u (P/H stay together)
    add(
        "u_{[t]}^{\\,i\\top}\n$$\n\n其中",
        "u_{[t]}^{\\,i\\top}\n$$\n\n其中",
    )
    add(
        "u_{[t]}^{\\,i\\top}\n$$\n\n$$\n其中",
        "u_{[t]}^{\\,i\\top}\n$$\n\n其中",
    )
    add(
        "u_{[t]}^{\\,i\\top}\n其中",
        "u_{[t]}^{\\,i\\top}\n" + close_open().strip() + "\n\n其中",
    )
    add(
        "u_{[t]}^{\\,i\\top}\n\n$$\n\n$$\n\n其中",
        "u_{[t]}^{\\,i\\top}\n" + close_open().strip() + "\n\n其中",
    )
    add(
        "u_{[t]}^{\\,i\\top}\n$$\n\n$$\n其中",
        "u_{[t]}^{\\,i\\top}\n" + close_open().strip() + "\n\n其中",
    )
    # simpler 3.2 split between P/H block and w/u block
    add(
        "u_{[t]}^{\\,i\\top}\n$$",
        "u_{[t]}^{\\,i\\top}\n$$",
    )

    # 3.3 W/U split after M block
    add(
        "\\operatorname{Diag}(\\beta_{[t]})\nW_{[t]}\n=\nM_{[t]}",
        "\\operatorname{Diag}(\\beta_{[t]})\n" + close_open() + "W_{[t]}\n=\nM_{[t]}",
    )

    # 3.4 S | O
    add(
        "\\mathbb{R}^{d_k\\times d_v}\nO_{[t]}",
        "\\mathbb{R}^{d_k\\times d_v}\n" + close_open() + "O_{[t]}",
    )

    for old, new in reps:
        if old in text:
            text = text.replace(old, new)
    return text


def restore_empty_blocks(text: str) -> str:
    old = "## 3.4\n\n最终的 chunk-wise 表达式\n$$\nS_{[t+1]}"
    new = "## 3.4\n\n最终的 chunk-wise 表达式\n$$\n\n$$\n\n$$\nS_{[t+1]}"
    if old in text:
        text = text.replace(old, new, 1)
    return text


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    text = unescape_underscores(text)
    text = reverse_content_fixes(text)
    text = split_merged_blocks(text)
    text = restore_empty_blocks(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.rstrip() + "\n"

    OUT.write_text(text, encoding="utf-8")
    lines = text.count("\n") + 1
    pairs = sum(1 for l in text.split("\n") if l.strip() == "$$") // 2
    print(f"Written: {OUT}")
    print(f"Lines: {lines}")
    print(f"Math pairs: {pairs}")
    checks = [
        ("DeltaBet 1.png", "![DeltaBet](./linear-attention/1.png)" in text),
        ("sum t=1 r", r"\mathbf{H}_{[t]}^r = \sum_{t=1}^r" in text),
        ("Chinese in $$ M_-1", "其中u、w的求解采用**UT变换**求解如下\n$$\n其中 M_{-1}" in text),
        ("empty $$ blocks", "$$\n\n$$\n" in text),
        ("no escaped _", "\\_" not in text),
        ("DeltaBet 2.png", "![DeltaBet](./linear-attention/2.png)" in text),
        ("DeltaBet 3.png", "![DeltaBet](./linear-attention/3.png)" in text),
        ("P+H together", "P_j^i = \\prod" in text and "mathbf{H}_i^j" in text),
    ]
    for name, ok in checks:
        print(f"  [{('OK' if ok else 'FAIL')}] {name}")


if __name__ == "__main__":
    main()
