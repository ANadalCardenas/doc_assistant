# Implementation Notes

This document explains the key implementation decisions behind Doc Assistant, how
conversation state and memory work, how structured outputs are enforced, and shows
example conversations for all three supported intents. For a full file-by-file
walkthrough of the codebase, see `ARCHITECTURE.md`.

## Implementation Decisions

- **Intent-based routing instead of a single monolithic agent.** A dedicated
  `classify_intent` node (`src/agent.py`) runs first and decides which specialised
  agent (`qa_agent`, `summarization_agent`, `calculation_agent`) handles the turn.
  This keeps each agent's system prompt focused on one task instead of one prompt
  trying to do everything.
- **LangGraph `StateGraph` over a plain function pipeline.** LangGraph gives
  conditional routing, per-node state updates, and — most importantly — a
  checkpointer that persists state between calls, which a hand-rolled pipeline
  would have to reimplement.
- **ReAct agents (`create_react_agent`) for all three task nodes.** Each task may
  require zero, one, or several tool calls (e.g. search a document, then read it,
  then calculate a total). ReAct lets the agent loop over tool calls until it has
  enough information, instead of hardcoding a fixed sequence of steps.
- **Factory functions for tools (`src/tools.py`).** LangChain's `@tool` decorator
  produces a plain function with no constructor, so the only way to give a tool
  access to shared objects (the `retriever`, the `ToolLogger`) is to create it
  inside a factory closure (`create_calculator_tool(logger)`, etc.).
- **Pydantic schemas as the single shared contract (`src/schemas.py`).** Every
  module that produces or consumes structured data imports from here, so the
  shape of an intent, an answer, or a session is defined exactly once.
- **`Literal` + `Field(ge=..., le=...)` constraints on `UserIntent` and
  `AnswerResponse`.** Restricting `intent_type` to `Literal["qa", "summarization",
  "calculation", "unknown"]` and `confidence` to `[0.0, 1.0]` means invalid values
  are rejected by Pydantic at parse time rather than silently propagating into the
  routing logic or being displayed as a nonsensical confidence score.
- **Tools return strings, not raw values.** `calculator_tool` returns
  `str(result)` instead of a `float`/`int`. LangChain tool outputs are fed back to
  the LLM as text, and returning a plain string avoids ambiguity between "the tool
  failed and returned an error string" and "the tool succeeded and returned a
  number" — the return type is uniform in both cases.
- **Errors are returned as strings, not raised.** Every tool catches its own
  exceptions (bad expression, missing document, etc.) and returns a descriptive
  error string instead of letting the exception propagate. This lets the ReAct
  agent see the error and react to it (e.g. try a different document ID) instead
  of crashing the whole turn.

## How State and Memory Work

There are two layers of state, at two different lifetimes:

**1. Turn-level / graph state (`AgentState`, `src/agent.py`)**

`AgentState` is a `TypedDict` shared by every node in the graph. Each node returns
a partial dict and LangGraph merges it into the state:

- `messages` uses the `add_messages` reducer, so every node's returned messages
  are *appended* to the running list rather than overwriting it.
- `actions_taken` uses `operator.add`, so each node's list of executed node names
  is concatenated, giving a full trace of what ran during the turn.
- `intent`, `next_step`, `current_response`, `tools_used` carry per-turn data
  used for routing and reporting.

**2. Cross-turn persistence**

- The compiled graph uses LangGraph's `InMemorySaver` checkpointer
  (`create_workflow`). Every call to `workflow.invoke()` is passed a `thread_id`
  equal to the session ID, so the checkpointer automatically restores the
  previous `messages`, `conversation_summary`, and `active_documents` before the
  new turn runs. This is what lets the user say "summarize it" and have "it"
  resolve to a document mentioned two turns earlier.
- After every task agent runs, the `update_memory` node asks the LLM to compress
  the full message history into a short `conversation_summary` plus a list of
  `document_ids` referenced. This keeps the context passed to the next turn's
  prompt bounded, instead of growing the raw transcript forever.
- `DocumentAssistant` (`src/assistant.py`) additionally persists a `SessionState`
  (session id, user id, conversation history, active documents) to
  `./sessions/<session_id>.json` after each message, so a session can be resumed
  in a new process by passing the same `session_id` to `start_session()`.

In short: LangGraph's checkpointer handles in-process memory across turns of the
same run, while the JSON files under `./sessions/` handle memory across process
restarts.

## How Structured Outputs Are Enforced

Every LLM call in the graph is forced into a Pydantic schema — the model never
returns free-form text that the rest of the code has to parse:

- **Intent classification**: `classify_intent` calls
  `llm.with_structured_output(UserIntent)`. The `UserIntent` schema restricts
  `intent_type` to `Literal["qa", "summarization", "calculation", "unknown"]` and
  `confidence` to `Field(ge=0.0, le=1.0)`, so the routing logic in
  `classify_intent`/`should_continue` can never receive an unexpected intent
  label or an out-of-range confidence value.
- **Task answers**: each task node calls `invoke_react_agent(response_schema,
  ...)`, which passes `response_format=response_schema` to LangGraph's
  `create_react_agent`. `qa_agent` uses `AnswerResponse` (with `confidence`
  similarly constrained to `[0.0, 1.0]`), `summarization_agent` uses
  `SummarizationResponse`, `calculation_agent` uses `CalculationResponse`. The
  ReAct agent's final message is validated against that schema before the node
  returns.
- **Memory updates**: `update_memory` calls
  `llm.with_structured_output(UpdateMemoryResponse)`, guaranteeing a `summary`
  string and a `document_ids` list every time, regardless of how the model phrases
  its output internally.

Because every boundary between the LLM and the rest of the system is a Pydantic
model, a malformed or out-of-range value raises a validation error immediately at
that boundary instead of surfacing later as a routing bug or a bad value shown to
the user.

## Example Conversations

The examples below use the sample documents loaded by `SimulatedRetriever`
(`INV-001`..`INV-003`, `CON-001`, `CLM-001`).

### 1. Question answering (`qa`)

```
User: What's the total amount on invoice INV-002?

[classify_intent] -> intent_type="qa", confidence=0.95
[qa_agent]
  -> document_search(query="INV-002", search_type="keyword")
  -> document_reader(doc_id="INV-002")

Assistant: Invoice INV-002 (Invoice #12346) has a total of $69,300.00.
```

`AnswerResponse` enforces `sources=["INV-002"]` and `confidence` in `[0, 1]` on
the final answer.

### 2. Summarization (`summarization`)

```
User: Summarize all the contracts we have on file.

[classify_intent] -> intent_type="summarization", confidence=0.92
[summarization_agent]
  -> document_search(search_type="type", doc_type="contract")
  -> document_reader(doc_id="CON-001")

Assistant: CON-001 (Service Agreement) is a $180,000 contract dated
January 1, 2024, covering annual professional services. Key parties and
terms are outlined in the agreement; no other contracts are currently on
file.
```

`SummarizationResponse` requires `key_points` and `document_ids`, so the answer
always names which document(s) were summarized.

### 3. Calculation (`calculation`)

```
User: What's the combined total of INV-002 and INV-003?

[classify_intent] -> intent_type="calculation", confidence=0.97
[calculation_agent]
  -> document_reader(doc_id="INV-002")   # total: 69300
  -> document_reader(doc_id="INV-003")   # total: 214500
  -> calculator_tool("69300 + 214500")   -> "283800"

Assistant: The combined total of INV-002 ($69,300.00) and INV-003
($214,500.00) is $283,800.00.
```

`calculator_tool` returns the result as a string (`"283800"`), and
`CalculationResponse.result` is the parsed numeric value the agent reports back,
with `explanation` showing the step-by-step arithmetic.

After each of these turns, `update_memory` compresses the exchange into
`conversation_summary` and records the touched document IDs in
`active_documents`, so a follow-up like "and what about CLM-001?" in the same
session has that context available.
