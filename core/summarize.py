from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitter import RecursiveCharacterTextSplitter

from langchain_core.runnables import RunnablePassthrough,RunnableLambda

import os

def get_llm():
    return ChatMistralAI(model = "mistral-small-latest",mistral_api_key = os.getenv("MISTRAL_API_KEY"),temperature = 0.1)

def split_transcript(transcript:str)-> list:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_text(transcript)

def summarize(transcript:str)-> str:
    llm = get_llm()
    prompt_template = """You are a helpful assistant that summarizes transcripts of audio recordings. 
    Your task is to provide a concise summary of the following transcript:

    Transcript:
    {transcript}

    Summary:"""
    prompt = ChatPromptTemplate.from_template(prompt_template)
    output_parser = StrOutputParser()
    summary_runnable = RunnableLambda(lambda x: llm.invoke(prompt.format_prompt(transcript=x).to_messages()))
    summary_runnable = summary_runnable | output_parser
    return summary_runnable.invoke(transcript)
