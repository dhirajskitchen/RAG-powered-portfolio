"""In-memory BM25 retriever over context_documents/.

No embedding model, no vector DB, no network: the index builds in milliseconds at
startup and a query takes well under a millisecond. The corpus is small, so this
is both the cheapest and the fastest option; the LLM bridges any vocabulary gap.

Chunking is heading-aware: each markdown file is parsed into a heading tree, a
section that fits in one chunk is kept whole (so short lists such as "Favorite
Food: Biryani" stay together with their siblings instead of being dropped), and
larger sections are split along their sub-headings. Lists of sample questions
and keyword lines are indexed as search aliases but never shown to the LLM.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

DOCS_DIR = Path(__file__).resolve().parent.parent / "context_documents"

CHUNK_LIMIT = 1200  # a section up to this size stays one chunk
MERGE_TARGET = 600  # small sibling sections are merged up to about this size
MIN_CHUNK = 12

_STOP = set(
    "a an the and or but of to in on at for with about from by is are was were be been am do does did "
    "i me my you your he she it we they this that these those what which who how why when where can could "
    "would should will tell please give talk any some".split()
)
_SPELLING = {"favourite": "favorite", "favourites": "favorites", "colour": "color", "colours": "colors"}
_YAML_BLOCK = re.compile(r"```ya?ml.*?```", re.S)
_HEADING = re.compile(r"(#{1,6})\s+(.+)")
_ALIAS_HEADING = re.compile(r"(question variants|interview questions)$", re.I)
_ALIAS_LABEL = re.compile(r"(keywords|alternate terms|alternate phrases):\s*(.*)$", re.I)
_QUESTION_LINE = re.compile(r"question:\s*(.+)$", re.I)


def stem(w: str) -> str:
    """Very light stemmer: makes plurals and -ing/-ed forms meet their base word."""
    if len(w) <= 3:
        return w
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    else:
        if w.endswith("ies"):
            w = w[:-3] + "i"
        elif w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
    if w.endswith("y"):
        w = w[:-1] + "i"
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9+#.]+", text.lower()):
        w = w.strip(".")
        w = _SPELLING.get(w, w)
        if w and w not in _STOP:
            out.append(stem(w))
    return out


_SYNONYMS = {
    stem(k): [stem(v) for v in vs]
    for k, vs in {
        "stack": ["skill", "technical", "technology", "language"],
        "tech": ["technical", "skill"],
        "intern": ["experience", "work"],
        "internship": ["experience", "intern", "work"],
        "job": ["experience", "work", "intern"],
        "hackathon": ["competition"],
        "sih": ["smart", "india", "hackathon"],
        "film": ["movie"],
        "song": ["music"],
        "sport": ["badminton", "cricket", "swimming"],
    }.items()
}
_PROJECT_WORDS = {
    stem(w)
    for w in "knight retinal fundus coincradle glitchcon persona chatbot kisaan kyc360 hacknow rng fractal tomato".split()
}


def expand_query(tokens: list[str]) -> list[str]:
    """Add near-synonyms so "tech stack" also finds the Technical Skills sections."""
    if "project" in tokens or any(t in _PROJECT_WORDS for t in tokens):
        return tokens  # asking about one project: keep its name dominant
    return tokens + [s for t in tokens for s in _SYNONYMS.get(t, [])]


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    text: str
    aliases: str = ""  # sample questions / keywords for the same topic; indexed but never shown


# ---- parsing -----------------------------------------------------------------
@dataclass
class _Node:
    title: str
    level: int
    parent: "_Node | None" = None
    lines: list[str] = field(default_factory=list)
    children: list["_Node"] = field(default_factory=list)
    text: str = ""
    aliases: list[str] = field(default_factory=list)


def _clean(lines: list[str]) -> tuple[str, list[str]]:
    """Split a section body into the text shown to the LLM and search-only aliases."""
    out, aliases = [], []
    grab = None  # None | "wait" (label seen, skip blanks) | "in" (collecting until a blank line)
    for line in lines:
        s = line.strip()
        if grab:
            if not s:
                if grab == "in":
                    grab = None
                continue
            grab = "in"
            aliases.append(s.lstrip("-* ").strip())
            continue
        m = _ALIAS_LABEL.match(s)
        if m:
            if m.group(2):
                aliases.append(m.group(2))
            else:
                grab = "wait"
            continue
        m = _QUESTION_LINE.match(s)
        if m:
            aliases.append(m.group(1))
            continue
        if re.fullmatch(r"-{3,}|\*{3,}", s) or s.lower() == "answer:":
            continue
        if s.lower().startswith("answer:"):
            line = s[len("answer:"):].strip()
        out.append(line.rstrip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text, aliases


def _subtree_aliases(node: _Node) -> list[str]:
    return [a for c in node.children for a in (*c.aliases, *_subtree_aliases(c))]


def _parse(text: str) -> _Node:
    """Build a heading tree. A heading ending in ':' ("## Answer:", "## Tech Stack:") is a
    sub-part of the last ordinary heading, whatever its level."""
    root = _Node("", 0)
    cur = last_plain = root
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        m = None if in_code else _HEADING.fullmatch(line.rstrip())
        if not m:
            cur.lines.append(line)
            continue
        level, title = len(m.group(1)), m.group(2).strip()
        parent = last_plain
        if not title.endswith(":"):
            while parent is not root and parent.level >= level:
                parent = parent.parent
        node = _Node(title, level, parent)
        parent.children.append(node)
        cur = node
        if not title.endswith(":"):
            last_plain = node

    def finish(node: _Node) -> None:
        node.text, node.aliases = _clean(node.lines)
        kept = []
        for child in node.children:
            finish(child)
            if _ALIAS_HEADING.search(child.title):  # question lists hold no facts
                node.aliases += [child.text, *child.aliases, *_subtree_aliases(child)]
            else:
                kept.append(child)
        node.children = kept

    finish(root)
    return root


def _render(node: _Node, with_title: bool) -> str:
    parts = [f"{node.title.rstrip(':')}:"] if with_title else []
    if node.text:
        parts.append(node.text)
    body = "\n".join(parts)
    kids = "\n\n".join(_render(c, True) for c in node.children)
    return f"{body}\n\n{kids}".strip() if kids else body


def _pack(body: str, limit: int = CHUNK_LIMIT) -> list[str]:
    """Pack paragraphs into pieces of at most ~limit chars."""
    pieces, cur = [], ""
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if cur and len(cur) + len(para) + 2 > limit:
            pieces.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pieces.append(cur)
    return pieces


def _emit(node: _Node, path: list[str], inherited: list[str], out: list[tuple[str, str, str]]) -> None:
    """Append (section, text, aliases) for node: whole if it fits, else split by sub-heading."""
    path = path + [node.title.rstrip(":")] if node.title else path
    aliases = inherited + node.aliases
    whole = _render(node, with_title=False)
    if len(whole) <= CHUNK_LIMIT:
        out.append((" > ".join(path), whole, " ".join(aliases + _subtree_aliases(node))))
        return

    # Too big: the node's own text, then its children, merging small neighbours.
    buf: list[tuple[str | None, str, list[str]]] = []

    def flush() -> None:
        if not buf:
            return
        if len(buf) == 1:
            title, text, extra = buf[0]
            section = path + [title.rstrip(":")] if title else path
        else:
            section = path
            text = "\n\n".join(f"{t.rstrip(':')}:\n{x}" if t else x for t, x, _ in buf)
            extra = [a for _, _, al in buf for a in al]
        for piece in _pack(text):
            out.append((" > ".join(section), piece, " ".join(aliases + extra)))
        buf.clear()

    if node.text:
        buf.append((None, node.text, []))
    for child in node.children:
        rendered = _render(child, with_title=False)
        if len(rendered) > CHUNK_LIMIT:
            flush()
            _emit(child, path, aliases, out)
            continue
        size = sum(len(x) + len(t or "") for t, x, _ in buf)
        if buf and size + len(rendered) > MERGE_TARGET:
            flush()
        buf.append((child.title, rendered, child.aliases + _subtree_aliases(child)))
    flush()


def _load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(DOCS_DIR.glob("**/*.md")):
        root = _parse(_YAML_BLOCK.sub("", path.read_text(encoding="utf-8")))
        parts: list[tuple[str, str, str]] = []
        if root.text:
            parts.append(("", root.text, ""))
        for top in root.children:
            _emit(top, [], root.aliases, parts)
        for section, text, aliases in parts:
            if len(text) < MIN_CHUNK:
                continue
            chunks.append(Chunk(f"C{len(chunks) + 1:04d}", path.name, section, text, aliases))
    return chunks


class Retriever:
    def __init__(self) -> None:
        self.chunks = _load_chunks()
        # Index the section title and topic questions too so heading/question words match.
        self.bm25 = BM25Okapi([tokenize(f"{c.section} {c.text} {c.aliases}") for c in self.chunks])

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        """Top-k chunks with a positive BM25 score; empty if nothing matches."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(expand_query(tokens))
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [self.chunks[i] for i in ranked if scores[i] > 0]
