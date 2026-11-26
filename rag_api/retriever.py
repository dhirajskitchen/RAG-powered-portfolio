"""In-memory BM25 retriever over context_documents/.

No embedding model, no vector DB, no network: the index builds in milliseconds at
startup and a query takes well under a millisecond. The corpus is ~20 KB, so this
is both the cheapest and the fastest option; the LLM bridges any vocabulary gap.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

DOCS_DIR = Path(__file__).resolve().parent.parent / "context_documents"

_STOP = set(
    "a an the and or but of to in on at for with about from by is are was were be been am do does did "
    "i me my you your he she it we they this that these those what which who how why when where can could "
    "would should will tell please give talk any some".split()
)
_YAML_BLOCK = re.compile(r"```ya?ml.*?```", re.S)


_SYNONYMS = {"stack": ["skill", "technical", "technolog", "language"], "tech": ["technical", "skill"]}


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9+#.]+", text.lower()):
        w = w.strip(".")
        if not w or w in _STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):  # light stemming
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


_PROJECT_WORDS = {"knight", "retinal", "fundus", "coincradle", "glitchcon", "persona", "chatbot"}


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
    aliases: str = ""  # sample questions for the same topic; indexed but never shown


def _sections(text: str):
    """Yield (section_title, body) split on '#', '##' and '###' headings.

    The title is the heading path, e.g. "FAQ > Question: Why should we hire you? > Answer:".
    """
    path: list[str] = []
    body: list[str] = []
    in_code = False

    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"(#{1,3}) (.+)", line)
        if m:
            if body:
                yield " > ".join(path), "\n".join(body)
            body = []
            level = len(m.group(1))
            title = m.group(2).strip()
            if title.endswith(":") and path:
                # "## Answer:" / "## Tech Stack:" are sub-parts of the heading before them
                while path[-1].endswith(":") and len(path) > 1:
                    path.pop()
                path.append(title)
            else:
                path = path[: level - 1] + [title]
        else:
            body.append(line)
    if body:
        yield " > ".join(path), "\n".join(body)


def _is_variants(section: str) -> bool:
    return section.rsplit(" > ", 1)[-1].strip().lower() == "question variants"


def _pack(body: str, limit: int = 1200) -> list[str]:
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


def _load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(DOCS_DIR.glob("**/*.md")):
        text = _YAML_BLOCK.sub("", path.read_text(encoding="utf-8"))
        parts = list(_sections(text))
        # "Question Variants" lists hold no facts; fold them into the other chunks of the
        # same top-level topic so questions phrased like them find the real answer.
        variants: dict[str, str] = {}
        for section, body in parts:
            if _is_variants(section):
                top = section.split(" > ", 1)[0]
                variants[top] = f"{variants.get(top, '')} {body}"
        for section, body in parts:
            if _is_variants(section):
                continue
            aliases = variants.get(section.split(" > ", 1)[0], "")
            for piece in _pack(body):
                piece = piece.strip().strip("-").strip()
                if len(piece) < 30:
                    continue
                chunks.append(Chunk(f"C{len(chunks) + 1:04d}", path.name, section, piece, aliases))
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
