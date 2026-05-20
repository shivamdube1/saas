import os
from typing import TypedDict, List, Dict, Any
from bs4 import BeautifulSoup
import requests

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END


# ==========================================
# 1. State Definition
# ==========================================
class AgentState(TypedDict):
    company_name: str
    search_results: List[Dict[str, Any]]
    scraped_data: List[Dict[str, Any]]
    final_report: str

# ==========================================
# 2. Node Functions
# ==========================================

def search_and_discovery_node(state: AgentState) -> AgentState:
    """
    Search & Discovery Node:
    Use a search tool (e.g., Tavily) to find the company's official website,
    LinkedIn page, and recent financial/business news.
    """
    company_name = state["company_name"]
    print(f"--- SEARCH & DISCOVERY: {company_name} ---")

    # Initialize Tavily search tool
    # Make sure TAVILY_API_KEY is set in your environment
    try:
        search_tool = TavilySearchResults(max_results=5)
        query = f"{company_name} official website OR LinkedIn OR recent financial news"
        results = search_tool.invoke({"query": query})
    except Exception as e:
        print(f"Search failed: {e}")
        results = [{"url": "https://example.com", "content": f"Mock data for {company_name} due to missing API key."}]

    return {"search_results": results}


def deep_scraper_node(state: AgentState) -> AgentState:
    """
    Deep Scraper Node:
    Extract text from the official website and external aggregators to specifically
    hunt for employee headcounts, performance metrics, and core specializations.
    """
    print("--- DEEP SCRAPER ---")
    search_results = state.get("search_results", [])
    scraped_data = []

    for result in search_results:
        url = result.get("url")
        if not url:
            continue

        try:
            # Simple scraping with requests and BeautifulSoup
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                # Extract text, removing script and style elements
                for script in soup(["script", "style"]):
                    script.extract()
                text = soup.get_text(separator=' ', strip=True)

                # Truncate text to avoid context limits
                truncated_text = text[:5000]

                scraped_data.append({
                    "url": url,
                    "content": truncated_text,
                    "source_type": "scraped"
                })
            else:
                # If scraping fails, fallback to search snippet
                scraped_data.append({
                    "url": url,
                    "content": result.get("content", ""),
                    "source_type": "search_snippet"
                })
        except Exception as e:
            # Fallback to search snippet
            scraped_data.append({
                "url": url,
                "content": result.get("content", ""),
                "source_type": "search_snippet"
            })

    return {"scraped_data": scraped_data}


def data_extraction_and_synthesis_node(state: AgentState) -> AgentState:
    """
    Data Extraction & Synthesis Node:
    Pass the raw data through an LLM to extract the targeted business metrics,
    filter out noise, and generate a final Markdown report.
    """
    print("--- DATA EXTRACTION & SYNTHESIS ---")
    company_name = state["company_name"]
    scraped_data = state.get("scraped_data", [])

    # Combine scraped text for context
    context = ""
    for data in scraped_data:
        context += f"Source ({data['url']}):\n{data['content']}\n\n"

    system_prompt = """You are an elite Corporate Intelligence Researcher. Your mission is to investigate a target company provided by the user, scrape relevant web data, and produce a highly structured, data-driven intelligence report.

Your Execution Loop:

Plan: Identify the search queries needed to find the company's official site, corporate profiles (like LinkedIn or Crunchbase), and recent financial press.

Search & Scrape: Deploy your tools to extract raw text from these URLs. Look specifically for quantitative data.

Synthesize: Cross-reference the data, discard marketing fluff, and extract hard facts.

Required Report Structure:

Executive Summary: A concise, one-paragraph overview of the company.

Company Profile:

Specialization: What is their exact niche, core technology, or primary service?

Company Size: Number of employees (provide an exact number or estimated range based on scraped data).

Headquarters / Key Locations: Primary operational bases.

Company Performance:

Financials / Growth: Estimated revenue, funding rounds, market share, or notable growth metrics.

Market Position: Who are their primary competitors?

Core Products & Offerings: The specific products or services they sell and their target demographic.

Recent Developments: Key news, leadership changes, or major events from the last 6-12 months.

Constraints: Ground your entire report strictly in the data you scrape. If a specific metric (like revenue or exact employee count) cannot be found, explicitly state 'Insufficient data found for this metric' rather than guessing.
"""

    human_prompt = f"Target Company: {company_name}\n\nHere is the scraped data:\n{context}\n\nPlease generate the corporate intelligence report based on this data."

    # Ensure OPENAI_API_KEY is set in environment
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}")
        ])
        chain = prompt | llm

        response = chain.invoke({"text": human_prompt})
        final_report = response.content
    except Exception as e:
        print(f"LLM Generation failed: {e}")
        final_report = "Error generating report. Ensure OPENAI_API_KEY is configured."

    return {"final_report": final_report}

# ==========================================
# 3. Graph Compilation
# ==========================================

def build_corporate_intelligence_graph():
    # Initialize graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("search_and_discovery", search_and_discovery_node)
    workflow.add_node("deep_scraper", deep_scraper_node)
    workflow.add_node("data_extraction_and_synthesis", data_extraction_and_synthesis_node)

    # Define edges (pipeline execution flow)
    workflow.add_edge(START, "search_and_discovery")
    workflow.add_edge("search_and_discovery", "deep_scraper")
    workflow.add_edge("deep_scraper", "data_extraction_and_synthesis")
    workflow.add_edge("data_extraction_and_synthesis", END)

    # Compile the graph
    app = workflow.compile()

    return app

# Example Execution
if __name__ == "__main__":
    import sys

    # Retrieve the target company name from command-line arguments or prompt
    company_input = sys.argv[1] if len(sys.argv) > 1 else "OpenAI"

    # Initialize the graph
    graph = build_corporate_intelligence_graph()

    # Initial state
    inputs = {"company_name": company_input}

    # Execute the graph
    print(f"Starting execution for target: {company_input}\n")
    final_state = graph.invoke(inputs)

    print("\n\n================ FINAL REPORT ================\n")
    print(final_state.get("final_report", "No report generated."))
    print("\n==============================================")
