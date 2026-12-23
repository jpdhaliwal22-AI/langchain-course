from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

class Source(BaseModel):
    url: str = Field(description="The url of the source")
    title: str = Field(description="The title of the source")
    description: str = Field(description="The description of the source")

class AgentResult(BaseModel):
    answer: str = Field(description="The answer to the question")
    sources: list[Source] = Field(default_factory=list, description="The sources used to answer the question")


def search_tavily(query: str) -> list[Source]:
    """Search the web using Tavily for up-to-date information."""
    print(f"Searching for {query}")
    search = TavilySearch(max_results=3)
    return [Source(url=result.url, title=result.title, description=result.description) for result in search.invoke(query)]

llm = ChatAnthropic(model="claude-sonnet-5-5")
tools = [TavilySearch(max_results=3)]
agent = create_agent(
    model=llm,
    tools=tools,
   response_format=AgentResult,
)


def main():
    result = agent.invoke({"messages": [HumanMessage(content="Latest jobs in Berlin for backend+AIEngineer")]})
    print(result["structured_output"])
    for source in result["structured_output"].sources:
        print(f"URL: {source.url}")
        print(f"Description: {source.description}")
        print("-" * 100)


if __name__ == "__main__":
    main()