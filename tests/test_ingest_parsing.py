from src.ingest import parse_document

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="dup-id" source="TestSrc" url="http://example.com/doc">
<Focus>Test Condition</Focus>
<QAPairs>
    <QAPair pid="1">
        <Question qid="q1" qtype="information">What is Test Condition ?</Question>
        <Answer>Test Condition is a condition used for testing.</Answer>
    </QAPair>
    <QAPair pid="1">
        <Question qid="q2" qtype="symptoms">What are the symptoms of Test Condition ?</Question>
        <Answer>Symptoms include testiness.</Answer>
    </QAPair>
</QAPairs>
</Document>
"""


def test_parse_document_generates_unique_chunk_ids_even_with_duplicate_pids(tmp_path):
    # MedQuAD has real files where the internal "id" attribute repeats
    # across files, and pid can repeat within a file. This was the cause
    # of a DuplicateIDError when first building the Chroma index.
    xml_path = tmp_path / "0000001.xml"
    xml_path.write_text(SAMPLE_XML)

    chunks = parse_document("TestCollection", xml_path)

    assert len(chunks) == 2
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.doc_id == "TestCollection__0000001" for c in chunks)


def test_parse_document_skips_empty_answers(tmp_path):
    xml = SAMPLE_XML.replace(
        "<Answer>Symptoms include testiness.</Answer>", "<Answer></Answer>"
    )
    xml_path = tmp_path / "0000002.xml"
    xml_path.write_text(xml)

    chunks = parse_document("TestCollection", xml_path)
    assert len(chunks) == 1
