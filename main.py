import os                         # Access environment variables and file paths
import sys                         # Modify the Python module search path at runtime
from datetime import datetime      # Available for timestamping if needed in future extensions
from dotenv import load_dotenv     # Load key=value pairs from a .env file into os.environ
from print_color import print      # Override built-in print to support the color= keyword argument

# Insert the project root's src/ directory at the front of sys.path so that
# 'from src.assistant import ...' resolves correctly regardless of where the
# script is launched from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.assistant import DocumentAssistant  # Core assistant class that wraps the LLM and retriever


def print_header():
    """Print a nice header"""
    print("\n" + "=" * 60)                                  # Top border line
    print("DocDacity Intelligent Document Assistant", color='blue')  # App title in blue
    print("=" * 60 + "\n")                                  # Bottom border line with trailing newline


def print_help():
    """Print help information"""
    print("\nAVAILABLE COMMANDS:", color='blue')            # Section heading
    print("  /help     - Show this help message")           # Command: show this help text again
    print("  /docs     - List available documents")         # Command: display loaded documents
    print("  /quit     - Exit the assistant")               # Command: terminate the session
    print("\nExample queries:")                             # Heading for sample natural-language inputs
    print("  - What's the total amount in invoice INV-001?")  # Single-document lookup example
    print("  - Summarize all contracts")                    # Multi-document summarisation example
    print("  - Calculate the sum of all invoice totals")    # Aggregation / calculation example
    print("  - Find documents with amounts over $50,000")   # Filtering / search example
    print()                                                 # Blank line for visual spacing


def list_documents(assistant: DocumentAssistant):
    """List all available documents"""
    print("\nAVAILABLE DOCUMENTS:", color='blue')           # Section heading
    print("-" * 40)                                         # Separator line before the first entry

    # Iterate over every document currently loaded into the retriever's store
    for doc_id, doc in assistant.retriever.documents.items():
        print(f"ID: {doc_id}")                              # Unique document identifier
        print(f"Title: {doc.title}")                        # Human-readable document title
        print(f"Type: {doc.doc_type}")                      # Document category (e.g. invoice, contract)
        # Different document types store their primary financial figure under different keys;
        # try each in order of specificity so the most appropriate label is shown
        if 'total' in doc.metadata:                         # Invoices typically use 'total'
            print(f"Total: ${doc.metadata['total']:,.2f}")
        elif 'amount' in doc.metadata:                      # Payments / transactions use 'amount'
            print(f"Amount: ${doc.metadata['amount']:,.2f}")
        elif 'value' in doc.metadata:                       # Contracts often use 'value'
            print(f"Value: ${doc.metadata['value']:,.2f}")
        print("-" * 40)                                     # Separator line after each entry


def main():
    """Main interactive loop"""
    load_dotenv()  # Read .env from the current working directory into os.environ

    
    api_key = os.getenv("OPENAI_API_KEY")   # Retrieve the OpenAI key set by load_dotenv (or the shell)
    if not api_key:                          # Abort early rather than getting a cryptic auth error later
        print("Error: OPENAI_API_KEY not found in environment variables")
        print("Please create a .env file with your OpenAI API key")
        return

    print_header()  # Display the application banner

    print(" INITIALIZING ASSISTANT...", color='green')  # Let the user know setup is in progress
    # Low temperature (0.1) keeps answers deterministic and factual for document Q&A;
    # higher values would introduce unwanted creative variation
    assistant = DocumentAssistant(
        openai_api_key=api_key,
        model_name="gpt-4o",   # Latest GPT-4o for best reasoning over document content
        temperature=0.1
    )

    # Allow a custom user ID for personalised session tracking; fall back to 'demo_user'
    user_id = input("Enter your user ID (or press Enter for 'demo_user'): ").strip() or "demo_user"
    session_id = assistant.start_session(user_id)  # Create a new session and get its ID
    print(f"Session started: {session_id}")         # Confirm the session ID to the user

    print_help()  # Show available commands before entering the loop

    while True:  # Keep the conversation going until the user explicitly quits
        try:
            user_input = input("\nEnter Message: ").strip()  # Prompt and remove surrounding whitespace

            if not user_input:   # Ignore empty submissions (e.g. accidental Enter press)
                continue

            # Dispatch slash commands before sending anything to the LLM
            if user_input.lower() == "/quit":
                print("\nGoodbye!", color='blue')
                break                            # Exit the while loop and end the program
            elif user_input.lower() == "/help":
                print_help()                     # Re-display the command reference
                continue                         # Skip LLM processing for this iteration
            elif user_input.lower() == "/docs":
                list_documents(assistant)        # Print the document catalogue
                continue                         # Skip LLM processing for this iteration

            print("\nProcessing...", color='yellow')      # Indicate that the LLM call is in flight
            result = assistant.process_message(user_input)  # Send the query and get a structured result dict

            if result["success"]:               # Only display output when the assistant succeeded
                print("\n🤖 Assistant:", end=" ")

                if result.get("response"):      # The main natural-language answer from the LLM
                    print(result["response"])
                if result.get("intent"):        # Parsed intent helps debug unexpected behaviour
                    intent = result["intent"]
                    print(f"\nINTENT: {intent['intent_type']}", color='green')
                # Show which documents were retrieved so the user can verify the sources
                if result.get("active_documents"):
                    print(f"\nSOURCES: {', '.join(result['active_documents'])}", color='blue')
                if result.get("tools_used"):    # Reveal which tools (e.g. calculator) were invoked
                    print(f"\nTOOLS USED: {', '.join(result['tools_used'])}", color='magenta')
                # Summary is only populated when the conversation history is compressed
                if result.get("summary"):
                    print(f"\nCONVERSATION SUMMARY: {result['summary']}", color='cyan')

            else:
                # Surface the error message returned by the assistant, or a generic fallback
                print(f"\nError: {result.get('error', 'Unknown error')}", color='red')

        except KeyboardInterrupt:               # Ctrl+C pressed — treat as a graceful quit
            print("\n\nGoodbye!", color='blue')
            break
        except Exception as e:                  # Catch-all for unexpected runtime errors
            print(f"\nUnexpected error: {str(e)}", color='red')


if __name__ == "__main__":
    main()  # Only run when executed directly, not when imported as a module
