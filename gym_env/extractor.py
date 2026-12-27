"""Extract and statically validate Python code from raw LLM completions."""

import ast
import re
from dataclasses import dataclass

_FENCED_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*)$",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractionResult:
    """Result of extracting and syntax-checking generated Python code."""

    code: str
    had_code_block: bool
    syntax_ok: bool
    has_entry_point: bool
    error: str | None = None


def _has_defined_symbol(tree: ast.AST, entry_point: str) -> bool:
    """Check whether top-level AST nodes define the expected function/class/name."""
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == entry_point:
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == entry_point:
                    return True
    return False


def extract_python_code(text: str) -> tuple[str, bool]:
    """Extract Python code from fenced markdown blocks, falling back to raw text.

    When multiple fenced blocks exist (e.g. reasoning example + final solution),
    prefer the last syntactically valid block, or otherwise the last block.
    """
    if not text or not text.strip():
        return "", False

    blocks = [match.strip() for match in _FENCED_BLOCK_RE.findall(text) if match.strip()]
    if blocks:
        for block in reversed(blocks):
            try:
                ast.parse(block)
                return block, True
            except SyntaxError:
                continue
        return blocks[-1], True

    # Handle truncated generations where opening fence never closed before max_tokens.
    unclosed = _UNCLOSED_FENCE_RE.search(text)
    if unclosed:
        return unclosed.group(1).strip(), True

    return text.strip(), False


def extract_and_validate(
    completion: str,
    entry_point: str | None = None,
) -> ExtractionResult:
    """Extract Python code, parse its AST, and verify the target entry point exists."""
    code, had_code_block = extract_python_code(completion)
    if not code:
        return ExtractionResult(
            code="",
            had_code_block=had_code_block,
            syntax_ok=False,
            has_entry_point=False,
            error="Empty completion or empty code block",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ExtractionResult(
            code=code,
            had_code_block=had_code_block,
            syntax_ok=False,
            has_entry_point=False,
            error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )

    has_ep = True if not entry_point else _has_defined_symbol(tree, entry_point)
    err = None if has_ep else f"Missing expected entry point: {entry_point}"
    return ExtractionResult(
        code=code,
        had_code_block=had_code_block,
        syntax_ok=True,
        has_entry_point=has_ep,
        error=err,
    )
