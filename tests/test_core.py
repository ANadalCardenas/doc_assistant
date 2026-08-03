import sys
import os
import tempfile
from unittest.mock import MagicMock, patch

# src/ is not a package, so we add it to the path to import modules directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from retrieval import SimulatedRetriever
from tools import create_calculator_tool, ToolLogger
from assistant import DocumentAssistant


# --- SimulatedRetriever ---
# These tests cover the in-memory document store and retrieval logic,
# which is the core data layer of the assistant.

def test_loads_five_documents():
    # The retriever pre-loads 5 sample documents on init (3 invoices, 1 contract, 1 claim)
    r = SimulatedRetriever()
    assert len(r.documents) == 5


def test_retrieve_all():
    r = SimulatedRetriever()
    assert len(r.retrieve_all()) == 5


def test_retrieve_by_type_invoice():
    # Verify type filtering works and doesn't leak other document types
    r = SimulatedRetriever()
    results = r.retrieve_by_type("invoice")
    assert len(results) == 3
    assert all(c.metadata["doc_type"] == "invoice" for c in results)


def test_retrieve_by_type_contract():
    r = SimulatedRetriever()
    results = r.retrieve_by_type("contract")
    assert len(results) == 1


def test_get_document_by_id_found():
    r = SimulatedRetriever()
    doc = r.get_document_by_id("INV-001")
    assert doc is not None
    assert doc.doc_id == "INV-001"


def test_get_document_by_id_not_found():
    # Must return None (not raise) when the ID doesn't exist
    r = SimulatedRetriever()
    assert r.get_document_by_id("NONEXISTENT") is None


def test_retrieve_by_keyword():
    # "Acme" only appears in INV-001, so it should rank first
    r = SimulatedRetriever()
    results = r.retrieve_by_keyword("Acme")
    assert len(results) > 0
    assert results[0].doc_id == "INV-001"


def test_retrieve_by_amount_range_min():
    # All returned documents must have an amount >= the given minimum
    r = SimulatedRetriever()
    results = r.retrieve_by_amount_range(min_amount=50000)
    assert all(r._get_document_amount_from_chunk(c) >= 50000 for c in results)


def test_get_statistics():
    r = SimulatedRetriever()
    stats = r.get_statistics()
    assert stats["total_documents"] == 5
    assert stats["document_types"]["invoice"] == 3
    assert stats["document_types"]["contract"] == 1
    assert stats["document_types"]["claim"] == 1


# --- Calculator tool ---
# The calculator uses eval(), but validates the expression first with a regex
# to block anything that isn't plain arithmetic (numbers and + - * / operators).

def _make_calc():
    # ToolLogger requires a directory for session files; use a temp dir to avoid side effects
    tmpdir = tempfile.mkdtemp()
    logger = ToolLogger(logs_dir=tmpdir)
    return create_calculator_tool(logger)


def test_calculator_valid_expression():
    calc = _make_calc()
    assert calc.invoke({"math_expression": "2 + 3"}) == "5"


def test_calculator_complex_expression():
    calc = _make_calc()
    assert calc.invoke({"math_expression": "(10 * 3) / 2"}) == "15.0"


def test_calculator_invalid_expression():
    # Letters in the expression must be rejected before reaching eval()
    calc = _make_calc()
    result = calc.invoke({"math_expression": "import os"})
    assert "Invalid" in result


def test_calculator_division_by_zero():
    # eval() raises ZeroDivisionError; the tool must catch it and return an error string
    calc = _make_calc()
    result = calc.invoke({"math_expression": "1/0"})
    assert "Error" in result


# --- DocumentAssistant ---
# The assistant wraps ChatOpenAI and the LangGraph workflow, both of which are
# external dependencies. The mocks below replace them so these tests run without
# a real API key or network access.
# To run end-to-end integration tests, remove the mocks and supply a real
# OPENAI_API_KEY environment variable.

def _make_assistant(session_dir):
    # Patch ChatOpenAI and create_workflow at construction time so __init__
    # never touches the OpenAI API or builds a real LangGraph graph.
    with patch("assistant.ChatOpenAI"), patch("assistant.create_workflow") as mock_wf:
        mock_wf.return_value = MagicMock()
        return DocumentAssistant(openai_api_key="test-key", session_storage_path=session_dir)


def test_start_new_session():
    with tempfile.TemporaryDirectory() as tmpdir:
        assistant = _make_assistant(tmpdir)
        session_id = assistant.start_session("user1")
        assert assistant.current_session is not None
        assert assistant.current_session.user_id == "user1"
        assert assistant.current_session.session_id == session_id


def test_resume_existing_session():
    with tempfile.TemporaryDirectory() as tmpdir:
        assistant = _make_assistant(tmpdir)
        assistant.start_session("user1", session_id="test-session")
        assistant._save_session()

        # A second assistant instance must pick up the persisted session
        assistant2 = _make_assistant(tmpdir)
        resumed_id = assistant2.start_session("user1", session_id="test-session")
        assert resumed_id == "test-session"
        assert assistant2.current_session.user_id == "user1"


def test_process_message_success():
    with tempfile.TemporaryDirectory() as tmpdir:
        assistant = _make_assistant(tmpdir)
        assistant.start_session("user1")

        # Build a fake final state that mimics what the LangGraph workflow returns
        mock_msg = MagicMock()
        mock_msg.content = "The total amount is $22,000."
        mock_intent = MagicMock()
        mock_intent.dict.return_value = {"intent_type": "qa", "confidence": 0.95, "reasoning": ""}
        assistant.workflow.invoke.return_value = {
            "messages": [mock_msg],
            "intent": mock_intent,
            "tools_used": ["document_search"],
            "active_documents": ["INV-001"],
            "actions_taken": ["classify_intent", "qa_agent", "update_memory"],
            "conversation_summary": "User asked about invoice totals.",
        }

        # _save_session is patched to avoid serialising MagicMock objects to JSON
        with patch.object(assistant, "_save_session"):
            result = assistant.process_message("What is the total in INV-001?")

        assert result["success"] is True
        assert result["response"] == "The total amount is $22,000."


def test_process_message_failure():
    with tempfile.TemporaryDirectory() as tmpdir:
        assistant = _make_assistant(tmpdir)
        assistant.start_session("user1")

        # Simulate a workflow crash (e.g. network error reaching the LLM)
        assistant.workflow.invoke.side_effect = Exception("API unavailable")

        result = assistant.process_message("What is in INV-001?")
        assert result["success"] is False
        assert "API unavailable" in result["error"]
