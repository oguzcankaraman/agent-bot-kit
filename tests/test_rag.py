import pathlib

import agent_bot_kit
from agent_bot_kit.agent import Agent
from agent_bot_kit.rag import (
    CallableAnswerer,
    EvalQuery,
    GraphRAG,
    HashingEmbedder,
    RagTool,
    chunk_text,
    cosine,
    evaluate,
    load_directory,
    load_file,
    load_text,
)
from agent_bot_kit.rag.graph import EntityRelationGraph
from agent_bot_kit.tools import ToolRegistry

DOCS_DIR = pathlib.Path(__file__).resolve().parents[1] / "examples" / "rag_docs"


# -- text / chunking ---------------------------------------------------
def test_public_exports_include_rag():
    assert "GraphRAG" in agent_bot_kit.__all__
    assert agent_bot_kit.GraphRAG is GraphRAG
    assert agent_bot_kit.RagTool is RagTool


def test_load_text_ids_are_deterministic():
    first = load_text("hello world")
    second = load_text("hello world")
    assert first.id == second.id
    assert first.title  # falls back to the first line / id


def test_load_file_and_directory(tmp_path):
    (tmp_path / "a.md").write_text("# Alpha\nAlpha text.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Beta text.", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"\x00")

    doc = load_file(str(tmp_path / "a.md"))
    assert doc.id == "a"
    assert "Alpha text" in doc.text

    docs = load_directory(str(tmp_path))
    assert {d.id for d in docs} == {"a", "b"}


def test_chunk_text_splits_and_indexes():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    chunks = chunk_text(text, "doc", max_chars=40, overlap_chars=0)
    assert len(chunks) > 1
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.doc_id == "doc" for c in chunks)
    assert chunks[0].chunk_id == "doc#0"
    assert "First sentence." in chunks[0].text


def test_chunk_text_empty_and_overlap():
    assert chunk_text("", "doc") == []
    text = ". ".join(f"Sentence number {i} is here" for i in range(10))
    chunks = chunk_text(text, "doc", max_chars=60, overlap_chars=30)
    assert len(chunks) > 1
    # An overlap means consecutive chunks share some text.
    assert chunks[0].text.split()[-1] in chunks[1].text


# -- embeddings --------------------------------------------------------
def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dim=64)
    a = embedder.embed_one("graph based retrieval")
    b = embedder.embed_one("graph based retrieval")
    c = embedder.embed_one("unrelated content here")
    assert a == b
    assert a != c
    assert abs(cosine(a, a) - 1.0) < 1e-9
    assert cosine(embedder.embed_one(""), embedder.embed_one("")) == 0.0


# -- entity relation graph --------------------------------------------
def test_entity_graph_relations_and_expansion():
    graph = EntityRelationGraph()
    graph.add_chunk("c1", "Jupiter is a gas giant. Jupiter has a storm called the Great Red Spot.")
    graph.add_chunk("c2", "The Great Red Spot was observed for centuries.")

    assert "jupiter" in graph.nodes
    assert "great red spot" in graph.nodes
    assert ("great red spot", "jupiter") in graph.edges or ("jupiter", "great red spot") in graph.edges

    neighbors = [key for key, _ in graph.neighbors("jupiter")]
    assert "great red spot" in neighbors

    assert "great red spot" in graph.match_entities("Tell me about the Great Red Spot")

    # Querying only "Jupiter" still reaches the chunk that only mentions the
    # related entity -- this is the graph half of the hybrid retriever.
    scores = graph.score_chunks("Jupiter")
    assert "c1" in scores
    assert scores.get("c2", 0.0) > 0.0


# -- hybrid RAG engine -------------------------------------------------
def _sample_rag(**kwargs):
    rag = GraphRAG(**kwargs)
    assert rag.ingest_directory(str(DOCS_DIR)) == 3
    assert rag.document_count == 3
    assert rag.chunk_count > 0
    return rag


def test_query_returns_cited_answer():
    rag = _sample_rag()
    answer = rag.query("Which planet is closest to the Sun?")

    assert answer.citations, "expected at least one citation"
    assert answer.citations[0].doc_id == "solar_system"
    assert "Mercury" in answer.text
    assert "[1]" in answer.text

    rendered = answer.render()
    assert "Sources:" in rendered
    assert "solar_system" in rendered


def test_query_uses_graph_expansion_for_related_entity():
    rag = _sample_rag()
    answer = rag.query("What is the Great Red Spot on Jupiter?")
    assert any(c.doc_id == "solar_system" for c in answer.citations)
    assert "Great Red Spot" in answer.text


def test_pluggable_answerer_is_used():
    seen = {}

    def fake_answerer(question, contexts):
        seen["question"] = question
        seen["count"] = len(contexts)
        return "custom answer [1]"

    rag = _sample_rag(answerer=CallableAnswerer(fake_answerer))
    answer = rag.query("How do you define a function in Python?")
    assert answer.text == "custom answer [1]"
    assert seen["question"].startswith("How do you define")
    assert seen["count"] >= 1


def test_query_without_documents():
    rag = GraphRAG()
    answer = rag.query("anything?")
    assert answer.citations == []
    assert "No documents" in answer.text


# -- evaluation --------------------------------------------------------
def test_evaluate_reports_recall_and_mrr():
    rag = _sample_rag()
    queries = [
        EvalQuery("Which planet is closest to the Sun?", "solar_system"),
        EvalQuery("How do you define a function in Python?", "python_basics"),
        EvalQuery("What does the Telegram bot send back?", "agent_bot_kit"),
    ]
    report = evaluate(rag, queries, k=5)
    assert report["queries"] == 3
    assert report["recall_at_k"] == 1.0
    assert 0.0 < report["mrr"] <= 1.0
    assert len(report["rows"]) == 3


# -- tool integration --------------------------------------------------
def test_rag_tool_run_and_usage():
    rag = _sample_rag()
    tool = RagTool(rag)
    out = tool.run("Which planet is closest to the Sun?")
    assert "Mercury" in out.text
    assert "Sources:" in out.text
    assert out.artifacts == []

    usage = tool.run("")
    assert "Usage" in usage.text


def test_rag_tool_through_agent():
    rag = _sample_rag()
    agent = Agent(ToolRegistry([RagTool(rag)]))
    out = agent.handle("/ask What does the Telegram bot send back?")
    assert "Telegram" in out.text
    assert "Sources:" in out.text
