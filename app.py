#LANGCHAIN_API_KEY=your_langchain_api_key_here
#OPENAI_API_KEY=your_openai_api_key_here
#LANGCHAIN_PROJECT


from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser ## manage response from LLM to be displayed

import streamlit as st
import os 
from dotenv import load_dotenv
load_dotenv();

## environment variables

#langsmith api key and tracing
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"


prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please provide response to user" ),
        ("user" , "Question : {question}" )
    ]
)

# ChatPromptTemplate ---> Interact with LLMs --> output parser via OutputParsers



#streamlit app
st.set_page_config(page_title="Chatbot App", layout="wide")
st.title("Chatbot Application using Gemma3:1b LLM")

# Initialize chat session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am a helpful assistant. Ask me anything."}
    ]


## LLM call

llm = ChatOllama(
    model="gemma3:1b"
)

output_parser = StrOutputParser()

## chain
chain = prompt | llm | output_parser


# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input box
if user_input := st.chat_input("Search the topic you want to know about"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": user_input})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(user_input)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke({"question": user_input})
            answer = response if isinstance(response, str) else str(response)
            st.markdown(answer)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": answer})