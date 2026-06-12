# DocDacity Intelligent Document Assistant

A conversational AI assistant for querying, summarising, and performing calculations over a collection of business documents (invoices, contracts, and insurance claims). Built with LangChain, LangGraph, and OpenAI's GPT-4o.

## Features

- Natural language querying over business documents
- Automatic intent classification (Q&A, summarisation, calculation)
- Document search by keyword, type, or financial amount
- Arithmetic calculations over document data
- Persistent conversation memory across turns
- Session storage to resume previous conversations
- Tool usage logging per session

## Project Structure

```
doc_assistant_project/
├── main.py                  # Entry point and interactive CLI loop
├── requirements.txt
├── .env                     # API key and config (not committed)
└── src/
    ├── assistant.py         # DocumentAssistant class — orchestrates the workflow
    ├── agent.py             # LangGraph workflow, nodes, and ReAct agent logic
    ├── tools.py             # LangChain tools: calculator, document search/read/stats
    ├── retrieval.py         # In-memory document store and retrieval methods
    ├── schemas.py           # Pydantic models for state, responses, and documents
    └── prompts.py           # Prompt templates for intent classification and memory
```

## Requirements

- Python 3.10+
- An OpenAI API key (or a compatible proxy key)

## Setup

1. Clone the repository and navigate into it:
   ```bash
   git clone <repo-url>
   cd doc_assistant_project
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=sk-...
   ```

## Usage

```bash
python main.py
```

Enter your user ID when prompted (or press Enter to use `demo_user`), then type your query.

### Available commands

| Command | Description |
|---------|-------------|
| `/help` | Show available commands and example queries |
| `/docs` | List all loaded documents with their metadata |
| `/quit` | Exit the assistant |

### Example queries

```
What's the total amount in invoice INV-001?
Summarize all contracts
Calculate the sum of all invoice totals
Find documents with amounts over $50,000
```

## Architecture

The assistant uses a LangGraph state machine with four nodes:

1. **`classify_intent`** — classifies the user's message as `qa`, `summarization`, or `calculation`
2. **`qa_agent`** — answers document questions using a ReAct agent with search and read tools
3. **`summarization_agent`** — produces summaries across one or more documents
4. **`calculation_agent`** — performs arithmetic over document financial data
5. **`update_memory`** — summarises the conversation and updates the state after each turn

All agents share the same set of tools: `calculator`, `document_search`, `document_reader`, and `document_statistics`.

## Session Storage

Sessions are saved as JSON files under `./sessions/`. Pass a `session_id` to `start_session()` to resume a previous conversation.

## Tool Logging

Every tool invocation is logged to `./logs/session_<id>.json`, including inputs, outputs, and timestamps.
