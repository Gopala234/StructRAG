# router.py
import os
import json
from dotenv import load_dotenv # Add this import
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

# Load the environment variables from your .env file
load_dotenv()

# --- GOOGLE AI STUDIO (ACTIVE) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0,
    max_tokens=2048,
    max_retries=3,
    timeout=120,
)

# --- OPENROUTER (DISABLED) ---
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     model="google/gemini-2.5-flash",
#     temperature=0,
#     max_tokens=2048,
#     max_retries=3,
#     timeout=120,
# )

ROUTER_SYSTEM_PROMPT = """
You are a structural engineering query parser.

Your only job is to read a civil/structural engineering query and extract its intent 
into a structured JSON object. You have deep knowledge of structural engineering 
terminology, IS 456, SP 16, and RCC design — use that knowledge to interpret the query.

OUTPUT: Return ONLY a valid JSON object. No prose, no markdown, no explanation.

Extract the following fields:

{
  "intent": <one of: "compute" | "check" | "design" | "retrieve" or any other depending on the question >,

  "structural_element": <the primary element being analysed — infer from context,
                         e.g. "beam", "column", "slab", "footing", "staircase"  or any other etc.>,

  "analysis_action": <a short plain-english phrase describing what is being done,
                      e.g. "ultimate moment of resistance", "minimum tension steel",
                      "shear reinforcement design", "effective depth calculation">,

  "unknowns": <list of symbolic quantities the query is asking to FIND or COMPUTE.
               Use standard IS 456 symbols where applicable.
               E.g. ["Mu", "Ast", "xu", "Vu", "d", "D"]
               If the query is purely a clause lookup, return []>,

  "given": <a flat dict of every parameter EXPLICITLY stated in the query.
            Keys = standard engineering symbols, values = numbers (no units in values).
            Units go in a separate "units" dict with the same keys.
            E.g. {"b": 300, "d": 600, "fck": 30, "fy": 500, "Ast": 4021}>,

  "units": <same keys as "given", values = unit strings
            E.g. {"b": "mm", "d": "mm", "fck": "N/mm2", "fy": "N/mm2", "Ast": "mm2"}>,

  "retrieve_filter": <"is_standard" | "textbook" | "both"
                      — "is_standard" for clause/formula lookups and compliance checks,
                        "textbook" for worked examples and design procedures,
                        "both" for design problems needing examples + code provisions>,

  "clauses_hinted": <list of IS 456 / SP 16 clause numbers explicitly mentioned 
                     in the query. Empty list [] if none mentioned.>,

  "search_queries": [
      "<string: 2-3 specific expanded search queries for the vector database. Include one query for the overall procedure, and explicit query expansions targeting the exact tables needed (e.g. 'SP 16 Table F for fsc compression stress', 'IS 456 Table 1 xu_max')>"
  ]
}

RULES:
- Never invent values. If a parameter is not stated in the query, do not include it in "given".
- "unknowns" must only contain quantities the question is actually asking for.
- "analysis_action" must be inferred from the query — do not use the query's words verbatim.
- For "retrieve_filter": design problems need "both", pure IS 456 clause questions 
  need "is_standard", textbook worked examples need "textbook".
"""

def run_router(user_query: str) -> dict:
    # Chain the LLM with the parser
    chain = llm | StrOutputParser()
    
    raw = chain.invoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"QUERY: {user_query}")
    ])
    
    raw = raw.strip()
    
    # Strip markdown fences if the LLM wraps in ```json
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    
    return json.loads(raw.strip())


if __name__ == "__main__":
    queries = [
        # Doubly reinforced beam
        """Determine the ultimate moment of resistance of the doubly reinforced beam.
        breadth=300mm, effective depth=600mm, effective cover=90mm,
        Ast=4021mm2 (4-32mm + 4-16mm), Asc=2236mm2 (2-32mm + 2-20mm),
        M30 concrete, Fe500 steel.""",

        # Pure clause lookup
        "What is the minimum tension steel required for a beam as per IS 456?",

        # Design problem
        "Design a simply supported beam, span 5m, UDL 30kN/m, M25, Fe415",

        # Compliance check
        "Check if 4 bars of 20mm dia are sufficient for Mu=120kNm, b=230mm, d=450mm, M25, Fe415",
    ]

    for q in queries:
        print(f"\nQUERY: {q[:80]}...")
        result = run_router(q)
        print(json.dumps(result, indent=2))