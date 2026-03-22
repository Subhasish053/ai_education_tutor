from retriever import Retriever
from qa_pipeline import answer_question
from llm_client import LLMClient

retriever = Retriever()
llm = LLMClient()

while True:
    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    answer, chunks = answer_question(
        user_question=query,
        user_class=10,
        retriever=retriever,
        llm_client=llm,
        top_k=20
    )

    print("\n===== ANSWER =====\n")
    print(answer)

    print("\n===== USED CONTEXT =====\n")
    for i, c in enumerate(chunks):
        print(f"{i+1}. {c['text'][:200]}")
