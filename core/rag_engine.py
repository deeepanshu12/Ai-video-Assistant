from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
if __package__:
    from .vector_store import build_vector_store, load_vector_store, get_retriever
else:
    from vector_store import build_vector_store, load_vector_store, get_retriever
from langchain_core.runnables import RunnablePassthrough,RunnableLambda

import os

def get_llm():
    return ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.6
)

def format_docs(docs):
    return "\n\n".join([f"Chunk {doc.metadata['chunk_index']}:\n{doc.page_content}" for doc in docs])

def build_rag_chain(transcript : str):
    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k = 5)
    llm = get_llm();

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant that answers questions based on the provided transcript chunks."),
            ("human", "Here are the relevant transcript chunks:\n{context}\n\nPlease answer the following question based on these chunks:\n{question}"),
        ]
    )
    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever()
 
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant that answers questions based on the provided transcript chunks."),
                ("human", "Here are the relevant transcript chunks:\n{context}\n\nPlease answer the following question based on these chunks:\n{question}"),
            ]
        )
    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def ask_question(rag_chain,question: str) -> str :
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer : {answer}")
    return answer