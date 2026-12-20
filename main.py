from dotenv import load_dotenv
load_dotenv()
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    print("Hello from langchain-course!")
    model = ChatAnthropic(model="claude-sonnet-5-5", anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"))
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that can answer questions and help with tasks."),
        ("user", "What is the capital of France?")
    ])
    chain = prompt | model | StrOutputParser()
    print(chain.invoke({}))


if __name__ == "__main__":
    main()
