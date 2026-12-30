from langchain_groq import ChatGroq
from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import  transcribe_all
from core.summarize import summarize
from core.extractor import extract_action_items,extract_key_decisions,extract_questiions
from core.rag_engine import build_vector_store,ask_question
from core.rag_engine import build_rag_chain
load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.6
)

def run_pipeline(source : str , language : str = "english") ->dict:
    print("starting AI Video Assistent")
    chunks = process_input(source)

    transcript = transcribe_all(chunks , language = language)
    print(f"raw transcription (first 300 char) {transcript[:300]}")
    summary =summarize(transcript)
    action_items = extract_action_items(transcript)
    decision = extract_key_decisions(transcript)
    question = extract_questiions(transcript)
    rag_chain = build_rag_chain(transcript)
    return {
        "transcript":transcript,
        "summary": summary,
        "action_items":action_items,
        "key_decisions":decision,
        "Open_questions" : question,
        "rag chain": rag_chain
    }

def main() -> None:
    """Prompt for inputs and run the meeting assistant."""
    source = input("Paste the meeting recording path or URL: ").strip()
    if not source:
        raise ValueError("A meeting recording path or URL is required")

    language = input("Transcription language (default: english): ").strip()
    if not language:
        language = "english"

    results = run_pipeline(source, language)

    print("\nSummary:")
    print(results["summary"])
    print("\nAction items:")
    print(results["action_items"])
    print("\nKey decisions:")
    print(results["key_decisions"])
    print("\nOpen questions:")
    print(results["Open_questions"])

    print("\nChat with the meeting (type 'exit' or 'quit' to stop):")
    rag_chain = results["rag chain"]
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        try:
            response = ask_question(rag_chain, query)
        except TypeError:
            response = rag_chain.invoke({"question": query})

        print(f"Assistant: {response}")


if __name__ == "__main__":
    main()