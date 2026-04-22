import json
from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_experimental.tools import PythonREPLTool
from agents.formatter import formatter_node  # replaces the stub
from agents.router import run_router
from agents.decomposer import run_decomposer
from agents.code_writer import run_code_writer
from agents.checker import run_checker
# We will need the retrieval function we discussed earlier
from qdrant_client import QdrantClient, models

# Initialize global tools
import os
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "qdrant_db")
qdrant_client = QdrantClient(path=DB_PATH)
qdrant_client.set_model("BAAI/bge-small-en-v1.5")   # <-- ADD THIS LINE
qdrant_client.set_sparse_model("Qdrant/bm25")       # <-- ADD THIS LINE


python_repl = PythonREPLTool()

# --- 1. DEFINE THE STATE ---
# This is the memory object that passes between the agents.
class AgentState(TypedDict):
    query: str
    router_output: dict
    retrieved_chunks: list[dict]
    decomposer_output: dict
    python_code: str
    computed_results: dict
    checker_output: dict
    iterations: int
    final_report: str

# --- 2. DEFINE THE NODES ---

def route_node(state: AgentState):
    print("\n--- [NODE] ROUTER ---")
    router_out = run_router(state["query"])
    return {"router_output": router_out, "iterations": 0}

import warnings

def retrieve_node(state: AgentState):
    print("\n--- [NODE] RETRIEVER ---")
    
    # Use expanded search queries from the router, fallback to the original query if missing
    search_queries = state["router_output"].get("search_queries", [state["query"]])
    print(f"Executing {len(search_queries)} search expansions...")

    all_hits = []
    seen_ids = set()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for q in search_queries:
            # Fetch IS 456 / SP 16 standards for the specific expanded query
            is_chunks = qdrant_client.query(
                collection_name="structrag_hybrid",
                query_text=q,
                query_filter=models.Filter(must=[
                    models.FieldCondition(
                        key="category",
                        match=models.MatchValue(value="is_standard")
                    )
                ]),
                limit=3
            )

            # Fetch textbook examples for the expanded query
            tb_chunks = qdrant_client.query(
                collection_name="structrag_hybrid",
                query_text=q,
                query_filter=models.Filter(must=[
                    models.FieldCondition(
                        key="category",
                        match=models.MatchValue(value="textbook")
                    )
                ]),
                limit=2
            )
            
            for hit in is_chunks + tb_chunks:
                if hit.id not in seen_ids:
                    seen_ids.add(hit.id)
                    all_hits.append(hit)

    chunks = [
        {
            "id":     hit.metadata.get("identifier", str(hit.id)),
            "source": hit.metadata.get("source", "Unknown"),
            "text":   hit.document
        }
        for hit in all_hits
    ]

    # Debug — keep this until retrieval is stable
    print("Retrieved chunks:")
    for c in chunks:
        print(f"  → [{c['source']}] {c['id']}: {c['text'][:100]}")

    return {"retrieved_chunks": chunks}


def decompose_node(state: AgentState):
    print("\n--- [NODE] DECOMPOSER ---")
    # If the checker failed previously, we inject its feedback into the router's 'given' or warnings
    # so the Decomposer knows what to fix on this iteration.
    feedback = ""
    if state.get("checker_output") and state["checker_output"].get("status") == "FAIL":
        feedback = f"\nPREVIOUS FAILURE FEEDBACK: {state['checker_output']['feedback_for_retry']}"
        print(f"Applying Feedback: {feedback}")
        # Injecting feedback directly into the prompt payload conceptually
        state["router_output"]["given"]["RETRY_FEEDBACK"] = feedback

    decomp_out = run_decomposer(state["router_output"], state["retrieved_chunks"])
    return {"decomposer_output": decomp_out, "iterations": state["iterations"] + 1}

def execute_node(state: AgentState):
    print("\n--- [NODE] CODE WRITER & EXECUTOR ---")
    code = run_code_writer(state["router_output"], state["decomposer_output"])
    
    # Execute the code in the sandbox
    repl_stdout = python_repl.run(code)
    
    # Parse the JSON printed from the Python script
    try:
        # Extract just the JSON part from stdout in case there are other prints
        json_str = repl_stdout[repl_stdout.find("{"):repl_stdout.rfind("}")+1]
        results = json.loads(json_str).get("results", {})
    except Exception as e:
        results = {"error": f"Failed to parse REPL output: {repl_stdout}", "exception": str(e)}
        
    return {"python_code": code, "computed_results": results}

def checker_node(state: AgentState):
    print("\n--- [NODE] CHECKER ---")
    # If Python crashed, we force a fail to trigger a rewrite
    if "error" in state["computed_results"]:
        return {"checker_output": {"status": "FAIL", "feedback_for_retry": "Python execution crashed. Fix syntax."}}
        
    check_out = run_checker(state["router_output"]["given"], state["computed_results"], state["retrieved_chunks"])
    return {"checker_output": check_out}



# --- 3. DEFINE THE CONDITIONAL EDGE ---

def check_routing(state: AgentState):
    status = state["checker_output"]["status"]
    iterations = state["iterations"]
    
    if status == "FAIL" and iterations < 3:
        print(f"\n[ROUTING] Design Failed. Routing back to Decomposer (Iteration {iterations}/3)...")
        return "decompose"
    elif status == "FAIL":
        print("\n[ROUTING] Max iterations reached. Outputting failed report.")
        return "format"
    else:
        print("\n[ROUTING] All checks passed. Formatting final report...")
        return "format"

# --- 4. BUILD THE GRAPH ---

workflow = StateGraph(AgentState)

workflow.add_node("router", route_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("decomposer", decompose_node)
workflow.add_node("executor", execute_node)
workflow.add_node("checker", checker_node)
workflow.add_node("formatter", formatter_node)

workflow.set_entry_point("router")
workflow.add_edge("router", "retriever")
workflow.add_edge("retriever", "decomposer")
workflow.add_edge("decomposer", "executor")
workflow.add_edge("executor", "checker")

# The critical cyclic edge
workflow.add_conditional_edges(
    "checker",
    check_routing,
    {
        "decompose": "decomposer",
        "format": "formatter"
    }
)

workflow.add_edge("formatter", END)

app = workflow.compile()

# --- RUN IT ---
if __name__ == "__main__":
    test_query = """Determine the ultimate moment of resistance of the doubly reinforced beam.
    breadth=300mm, effective depth=600mm, effective cover=90mm,
    Ast=4021mm2, Asc=2236mm2,
    M30 concrete, Fe500 steel."""
    
    try:
        final_state = app.invoke({"query": test_query})
        print("\n--- FINAL GRAPH OUTPUT ---")
        print(final_state["final_report"])
    finally:
        qdrant_client.close()

    