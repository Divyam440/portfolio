"""Turn the Markdown files in data/ into searchable chunks.

Each "## " heading and the text under it becomes one chunk, saved with its embedding.
Run from the project folder:

    python scripts/ingest.py            build data/chunks.json
    python scripts/ingest.py --show     also print every chunk
"""
import argparse
import json
import re
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT = DATA_DIR / "chunks.json"
sys.path.insert(0, str(DATA_DIR.parent))
MAX_WORDS = 300  # the embedding model reads about 512 tokens, so keep chunks well below that


def slugify(text: str) -> str:
    """'Photo privacy' -> 'photo-privacy' (used to build chunk ids)."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_markdown(markdown: str, source: str) -> list[dict]:
    """Split one Markdown file into chunks, one per '## ' heading."""
    title, section, lines, chunks = "", None, [], []

    def save_section():
        text = " ".join(" ".join(lines).split())
        if section is None:
            if text:
                raise ValueError(f"{source}: text found before the first '## ' heading")
            return
        if not text:
            raise ValueError(f"{source}: section '{section}' is empty")
        chunks.append({
            "id": f"{source}#{slugify(section)}",
            "title": title,
            "section": section,
            "text": text,
        })

    for line in markdown.splitlines():
        if line.startswith("## "):
            save_section()
            section, lines = line[3:].strip(), []
        elif line.startswith("# "):
            title = line[2:].strip()
        else:
            lines.append(line)
    save_section()

    if not title:
        raise ValueError(f"{source}: missing a '# ' title")
    return chunks


def load_chunks(data_dir: Path = DATA_DIR) -> list[dict]:
    """Read every .md file under data_dir and return all chunks."""
    chunks = []
    for path in sorted(data_dir.rglob("*.md")):
        source = path.relative_to(data_dir).with_suffix("").as_posix()
        chunks += split_markdown(path.read_text(encoding="utf-8"), source)

    ids = [chunk["id"] for chunk in chunks]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"Repeated section headings: {', '.join(repeated)}")
    return chunks


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # so any character prints on Windows
    parser = argparse.ArgumentParser(description="Build data/chunks.json from data/*.md")
    parser.add_argument("--show", action="store_true", help="print every chunk")
    args = parser.parse_args()

    try:
        chunks = load_chunks()
    except ValueError as error:
        sys.exit(f"Error: {error}")

    try:
        from rag.embed import embed_document
        from rag.search import searchable_text
    except ModuleNotFoundError as error:
        sys.exit(f"Error: {error.name} is not installed. Run: python -m pip install -r requirements.txt")
    for chunk in chunks:
        chunk["embedding"] = [round(float(x), 5) for x in embed_document(searchable_text(chunk))]

    OUTPUT.write_text(json.dumps(chunks, ensure_ascii=False).replace("}, {", "},\n{") + "\n", encoding="utf-8")

    if args.show:
        for chunk in chunks:
            print(f"\n[{chunk['id']}]\n{chunk['title']} > {chunk['section']}\n{chunk['text']}")
        print()

    sizes = [len(chunk["text"].split()) for chunk in chunks]
    print(f"Saved {len(chunks)} chunks to {OUTPUT.relative_to(DATA_DIR.parent)}")
    print(f"Words per chunk: shortest {min(sizes)}, average {sum(sizes) / len(sizes):.0f}, longest {max(sizes)}")
    for chunk, size in zip(chunks, sizes):
        if size > MAX_WORDS:
            print(f"Warning: {chunk['id']} has {size} words; consider splitting it")


if __name__ == "__main__":
    main()
