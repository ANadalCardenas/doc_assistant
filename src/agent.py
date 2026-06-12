from typing import TypedDict, Annotated, List, Dict, Any, Optional, Literal

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent, tools_condition, ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
import re
import operator
from schemas import (
    UserIntent, SessionState,
    AnswerResponse, SummarizationResponse, CalculationResponse, UpdateMemoryResponse
)
from prompts import get_intent_classification_prompt, get_chat_prompt_template, MEMORY_SUMMARY_PROMPT



class AgentState(TypedDict):
    """
    The agent state object
    """
    # --- Current turn features ---
    user_input: Optional[str]  # The latest message typed by the user; None before the first turn
    intent: Optional[UserIntent]  # Structured intent classified by the LLM (e.g. qa, summarization, calculation)
    next_step: str  # Name of the next graph node to execute, used by conditional edges for routing
    current_response: Optional[Dict[str, Any]]  # Raw output returned by the last agent node (qa, summarization, or calculation)
    tools_used: List[str]  # Names of tools called during the current turn, collected for logging/debugging

    # --- Session features ---
    messages: Annotated[List[BaseMessage], add_messages]  # Full conversation history; add_messages merges new messages instead of overwriting
    conversation_summary: str  # Rolling summary of the conversation, updated by update_memory after each turn
    active_documents: Optional[List[str]]  # IDs of documents currently referenced in the conversation
    session_id: Optional[str]  # Unique identifier for this conversation session, used by the checkpointer
    user_id: Optional[str]  # Identifier of the user, used to scope memory and permissions
    actions_taken: Annotated[List[str], operator.add]  # Append-only log of node names executed; operator.add concatenates lists across state updates

def invoke_react_agent(response_schema: type[BaseModel], messages: List[BaseMessage], llm, tools) -> (
    Dict[str, Any], List[str]):
    """
    Builds and runs a ReAct agent for a single turn, returning the raw result
    and the list of tool names that were called during execution.

    Args:
        response_schema: Pydantic model the agent must use to structure its final answer.
        messages:        Conversation messages (system prompt + history + user input) to pass to the agent.
        llm:             Base language model to use.
        tools:           List of tools the agent is allowed to call.

    Returns:
        result:      Full agent output dict, including the updated message list.
        tools_used:  Names of every tool that was actually invoked during this turn.
    """
    # Attach the available tools to the LLM so it knows it can call them
    llm_with_tools = llm.bind_tools(
        tools
    )

    # Build the ReAct agent: it will iteratively call tools until it can produce a final answer
    agent = create_react_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
        response_format=response_schema,  # Force the final answer to match the given Pydantic schema
    )

    # Run the agent with the provided messages and collect the full output
    result = agent.invoke({"messages": messages})

    # Extract the names of tools that were actually called by inspecting ToolMessage entries
    tools_used = [t.name for t in result.get("messages", []) if isinstance(t, ToolMessage)]

    return result, tools_used

 
def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.
    """

    llm = config.get("configurable").get("llm")
    history = state.get("messages", [])

    # Configures the llm to use structured output with the UserIntent schema
    structured_llm = llm.with_structured_output(UserIntent)

    # Creates a formatted prompt with conversation history and user input
    prompt = get_intent_classification_prompt()
    formatted_prompt = prompt.format(user_input = state["user_input"],
                                    conversation_history = history)
                                    
    intent = structured_llm.invoke(formatted_prompt)

    # Implements conditional logic that sets the next_step based on the classified intent:
    #"qa" --> "qa_agent"
    #"summarization" --> "summarization_agent"
    #·"calculation" --> "calculation_agent"
    #default --> "qa_agent"

    next_step = "qa"
    if intent.intent_type == "qa":
        next_step = "qa_agent"
    elif intent.intent_type == "summarization":
        next_step = "summarization_agent"
    elif intent.intent_type == "calculation":
        next_step = "calculation_agent"
    else:
        next_step = "qa_agent"

    return {
        "actions_taken": ["classify_intent"],
        "intent": intent,
        "next_step": next_step
    }

def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    # Retrieve the LLM and available tools from the run config
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    # Load the Q&A-specific system prompt template
    prompt_template = get_chat_prompt_template("qa")

    # Fill in the template with the current user input and conversation history, then convert to a list of messages
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    # Run the ReAct agent, forcing the final answer to follow the AnswerResponse schema
    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["qa_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",  # Always hand off to update_memory after the task is done
    }



def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.
    """
    # Retrieve the LLM and available tools from the run config
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    # Load the summarization-specific system prompt template
    prompt_template = get_chat_prompt_template("summarization")

    # Fill in the template with the current user input and conversation history, then convert to a list of messages
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    # Run the ReAct agent, forcing the final answer to follow the SummarizationResponse schema
    result, tools_used = invoke_react_agent(SummarizationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["summarization_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",  # Always hand off to update_memory after the task is done
    }



def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.
    """
    # Retrieve the LLM and available tools from the run config
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    # Load the calculation-specific system prompt template
    prompt_template = get_chat_prompt_template("calculation")

    # Fill in the template with the current user input and conversation history, then convert to a list of messages
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    # Run the ReAct agent, forcing the final answer to follow the CalculationResponse schema
    result, tools_used = invoke_react_agent(CalculationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["calculation_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",  # Always hand off to update_memory after the task is done
    }


def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.
    """

    llm = config.get("configurable").get("llm")
    
    prompt_with_history = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(MEMORY_SUMMARY_PROMPT),
        MessagesPlaceholder("chat_history"),
    ]).invoke({
        "chat_history": state.get("messages", []),
    })

    structured_llm = llm.with_structured_output(UpdateMemoryResponse)

    response = structured_llm.invoke(prompt_with_history)
    return {
        "conversation_summary":  response.summary,
        "active_documents":  response.document_ids,
        "next_step":  "END",
    }

def should_continue(state: AgentState) -> str:
        """Router function"""
        return state.get("next_step", "end")
        
def create_workflow(llm, tools):
    """
    Creates the LangGraph agents.
    Compiles the workflow with an InMemorySaver checkpointer to persist state.
    """
    workflow = StateGraph(AgentState)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("summarization_agent", summarization_agent)
    workflow.add_node("calculation_agent", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        should_continue,
        {
            "qa_agent": "qa_agent",
            "summarization_agent": "summarization_agent",
            "calculation_agent": "calculation_agent",
            "end": END
        }
    )
    # For each node adds an edge that connects it to the update_memory node
    # qa_agent -> update_memory
    # summarization_agent -> update_memory
    # calculation_agent -> update_memory
    workflow.add_edge("qa_agent", "update_memory")
    workflow.add_edge("summarization_agent", "update_memory")
    workflow.add_edge("calculation_agent", "update_memory")
    workflow.add_edge("update_memory", END)

    # Modifies the return values below by adding a checkpointer with InMemorySaver
    checkpointer = InMemorySaver()


    return workflow.compile(checkpointer=checkpointer)