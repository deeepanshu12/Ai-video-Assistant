from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda


import os

def get_llm():
    return ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.6
)

def build_chain(system_prompt: str):
    llm = get_llm()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )
def extract_action_items(transcript: str)-> str :
    chain = build_chain("You are a helpful assistant that extracts action items from transcripts of audio recordings. Your task is to identify and list all actionable items mentioned in the transcript.")
    return chain.invoke(transcript)

def extract_key_decisions(transcript: str)-> str :
    chain =build_chain("You are a helpful assistant that extracts key decisions from transcripts of audio recordings. Your task is to identify and list all important decisions made during the conversation.")
    return chain.invoke(transcript)

def extract_questiions(transcript: str)-> str :
    chain = build_chain("You are a helpful assistant that extracts questions from transcripts of audio recordings. Your task is to identify and list all questions asked during the conversation.")
    return chain.invoke(transcript)
