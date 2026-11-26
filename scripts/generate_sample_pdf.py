"""
Script to generate sample_rag_primer.pdf with structured pages.
Uses minimal, compliant raw PDF 1.4 byte structures so it requires zero external dependencies.
"""

from pathlib import Path


def generate_raw_pdf(output_path: Path) -> None:
    """
    Constructs a valid multi-page PDF document containing benchmark content
    matching evaluation/test_dataset.json.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pages_content = [
        # Page 1
        [
            "Foundations of Retrieval-Augmented Generation (RAG)",
            "",
            "Retrieval-Augmented Generation (RAG) is an architectural pattern in modern",
            "artificial intelligence that enhances Large Language Models (LLMs) by retrieving",
            "relevant factual information from external knowledge bases before generating",
            "a response. The primary objective of RAG is context-grounding, mitigating factual",
            "hallucinations, and enabling models to access proprietary or rapidly evolving",
            "domain knowledge without requiring continuous retraining or fine-tuning.",
            "",
            "Standard parametric language models often suffer from hallucinations when",
            "queried on niche domains or specific documents. RAG introduces an external",
            "non-parametric memory system that supplies relevant evidence directly into",
            "the LLM context prompt.",
        ],
        # Page 2
        [
            "Dense Vector Embeddings and Semantic Representations",
            "",
            "Dense vector embeddings represent textual passages as high-dimensional continuous",
            "vectors in hyperspace, typically using transformer architectures such as",
            "sentence-transformers and all-MiniLM-L6-v2. Unlike traditional lexical search",
            "methods that rely solely on exact string matches, dense embeddings capture",
            "deep semantic relationships, synonyms, and conceptual intent. In this vector",
            "space, cosine similarity measures the directional alignment between two vectors,",
            "where a cosine distance near 0 indicates near identity.",
            "",
            "Text chunking is the process of breaking long documents into manageable segments.",
            "Without chunking, entire documents would dilute semantic vector representations and",
            "exceed token context limits. Text chunking with overlap (such as a 100-character",
            "sliding window) preserves sentence continuity across chunk boundaries, preventing",
            "context fragmentation.",
        ],
        # Page 3
        [
            "Vector Databases and Persistent Retrieval with ChromaDB",
            "",
            "ChromaDB acts as the persistent local storage vector database in the ResearchPilot",
            "architecture. It provides an embedded, developer-friendly vector indexing engine",
            "utilizing Hierarchical Navigable Small World (HNSW) graphs for approximate nearest",
            "neighbor (ANN) search. ChromaDB allows document metadata filtering, cosine",
            "distance calculations, and persistent on-disk storage across application restarts.",
            "",
            "When a user submits a query, it is vectorized using the exact same sentence-transformers",
            "model. ChromaDB performs an HNSW cosine search to return the top-K nearest chunk",
            "vectors. A similarity threshold check then discards weak matches to prevent",
            "misleading context from reaching the generator.",
        ],
        # Page 4
        [
            "Document Ingestion Safeguards and Unreadable Files",
            "",
            "The document ingestion pipeline validates PDF files, checking file size limits",
            "and cryptographic hashes. PyPDF extracts text page by page, tracking exact page",
            "numbers and document names for citations.",
            "",
            "What happens when an uploaded PDF is a scanned image without digitized text?",
            "When a PDF contains only scanned raster images or no extractable digital text,",
            "the system flags the file as scanned. Optical Character Recognition (OCR) is not",
            "supported in the initial version, and ResearchPilot alerts the user with an explicit",
            "warning rather than silently failing or hallucinating answers.",
        ],
    ]

    # Build objects
    objects = []
    # obj 1: Catalog
    # obj 2: Outlines
    # obj 3: Pages
    # For each page:
    # Page obj, Content stream obj

    num_pages = len(pages_content)
    page_obj_ids = [4 + i * 2 for i in range(num_pages)]

    # 1: Catalog
    objects.append("1 0 obj\n<< /Type /Catalog /Pages 3 0 R /Outlines 2 0 R >>\nendobj\n")
    # 2: Outlines
    objects.append("2 0 obj\n<< /Type /Outlines /Count 0 >>\nendobj\n")
    # 3: Pages
    kids_str = " ".join([f"{pid} 0 R" for pid in page_obj_ids])
    objects.append(f"3 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>\nendobj\n")

    for i, lines in enumerate(pages_content):
        page_id = 4 + i * 2
        content_id = page_id + 1

        # Text stream
        stream_lines = ["BT", "/F1 12 Tf", "50 720 Td", "16 TL"]
        for line_idx, line in enumerate(lines):
            clean = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if line_idx == 0:
                # Header in bold-ish font size
                stream_lines.append(f"/F1 16 Tf ({clean}) Tj /F1 12 Tf T*")
            else:
                stream_lines.append(f"({clean}) Tj T*")
        stream_lines.append("ET")
        stream_body = "\n".join(stream_lines)
        stream_len = len(stream_body.encode("latin1"))

        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>\n"
            f"endobj\n"
        )
        content_obj = (
            f"{content_id} 0 obj\n"
            f"<< /Length {stream_len} >>\n"
            f"stream\n{stream_body}\nendstream\n"
            f"endobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    # Calculate xref
    header = "%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    offsets = []
    current_offset = len(header.encode("latin1"))

    body_bytes = bytearray(header.encode("latin1"))
    for obj in objects:
        offsets.append(current_offset)
        b = obj.encode("latin1")
        body_bytes.extend(b)
        current_offset += len(b)

    xref_offset = len(body_bytes)
    total_objects = len(objects) + 1

    xref_lines = [f"xref\n0 {total_objects}\n0000000000 65535 f \n"]
    for off in offsets:
        xref_lines.append(f"{off:010d} 00000 n \n")

    trailer = (
        f"trailer\n<< /Size {total_objects} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )

    body_bytes.extend("".join(xref_lines).encode("latin1"))
    body_bytes.extend(trailer.encode("latin1"))

    with open(output_path, "wb") as f:
        f.write(body_bytes)

    print(f"Generated sample PDF at: {output_path} ({len(body_bytes)} bytes)")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "documents" / "sample_rag_primer.pdf"
    generate_raw_pdf(out)
