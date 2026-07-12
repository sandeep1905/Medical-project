"""Parse MedQuAD XML files into cleaned, chunked passages.

Chunking strategy: most MedQuAD answers are a single short paragraph and
are kept as one chunk. Longer answers are split on a fixed word-count
sliding window (CHUNK_SIZE_WORDS with CHUNK_OVERLAP_WORDS overlap) so no
answer produces a passage too large for precise retrieval, while overlap
avoids severing a sentence's context at a chunk boundary.
"""
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

from src.config import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    CHUNKS_FILE,
    DATA_PROCESSED_DIR,
    MEDQUAD_COLLECTIONS,
    MEDQUAD_DIR,
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    focus: str
    source: str
    url: str
    question: str
    qtype: str
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\r", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def split_into_chunks(text: str, size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS):
    words = text.split()
    if len(words) <= size:
        return [text]
    stride = size - overlap
    chunks = []
    start = 0
    while start < len(words):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
        start += stride
    return chunks


def parse_document(collection: str, xml_path):
    # MedQuAD's internal Document "id" attribute is not unique across files
    # (CancerGov splits one logical document into several XML files that
    # all share the same internal id), so derive doc_id from the collection
    # + filename instead, which is guaranteed unique.
    doc_id = f"{collection}__{xml_path.stem}"

    tree = ET.parse(xml_path)
    root = tree.getroot()
    source = root.attrib.get("source", "")
    url = root.attrib.get("url", "")
    focus_el = root.find("Focus")
    focus = focus_el.text.strip() if focus_el is not None and focus_el.text else ""

    chunks = []
    qa_pairs = root.find("QAPairs")
    if qa_pairs is None:
        return chunks

    for qa_index, qa in enumerate(qa_pairs.findall("QAPair")):
        question_el = qa.find("Question")
        answer_el = qa.find("Answer")
        if question_el is None or answer_el is None:
            continue
        question = (question_el.text or "").strip()
        qtype = question_el.attrib.get("qtype", "")
        answer = clean_text(answer_el.text or "")
        if not question or not answer:
            continue
        for i, piece in enumerate(split_into_chunks(answer)):
            chunk_id = f"{doc_id}-{qa_index}-{i}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    focus=focus,
                    source=source,
                    url=url,
                    question=question,
                    qtype=qtype,
                    text=piece,
                )
            )
    return chunks


def iter_xml_files():
    for collection in MEDQUAD_COLLECTIONS:
        collection_dir = MEDQUAD_DIR / collection
        if not collection_dir.exists():
            continue
        for path in sorted(collection_dir.rglob("*.xml")):
            yield collection, path


def main():
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    n_docs = 0
    for collection, xml_path in iter_xml_files():
        n_docs += 1
        try:
            all_chunks.extend(parse_document(collection, xml_path))
        except ET.ParseError as e:
            print(f"skip {xml_path}: {e}")

    with open(CHUNKS_FILE, "w") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c)) + "\n")

    print(f"Parsed {n_docs} documents -> {len(all_chunks)} chunks -> {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
