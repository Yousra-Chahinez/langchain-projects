import os, json, time
import pandas as pd
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import (
    AgentExecutor,
    create_tool_calling_agent,
)
from langchain_openrouter import ChatOpenRouter
from openrouter.errors import TooManyRequestsResponseError
from dotenv import load_dotenv
load_dotenv()


# df = sns.load_dataset('titanic')
# os.makedirs('data', exist_ok=True)
# df.to_csv('data/titanic.csv', index=False)
# print("Saved the Titanic dataset to data/titanic.csv")
DF_PATH = "langchain_titanic_eda/data/titanic.csv"
df = pd.read_csv(DF_PATH)

# Define the tools
# Tools return JSON strings
@tool # convert to a langchain tool
def tool_schema(dummy: str) -> str:
    """
    Returns column names and data types in JSON format.
    """
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return json.dumps(schema)

@tool
def tool_nulls(dummy:str) -> str:
    """
    Returns the count of null values in each column in JSON format.
    """
    nulls = df.isna().sum()
    result = {col: int(n) for col, n in nulls.items() if n > 0}
    return json.dumps(result)

@tool
def tool_describe(input_str:str) -> str:
    """
    Returns descriptive statistics of the DataFrame in JSON format.
    input_str can contain a comma-separated list of column names to describe. 
    """
    cols = None
    if input_str and input_str.strip():
        cols = [c.strip() for c in input_str.split(",") if c.strip() in df.columns]
    stats = df[cols].describe() if cols else df.describe()
    # describe() has a MultiIndex. Return as CSV string for better readability
    return stats.to_csv(index=True)  

tools = [tool_schema, tool_nulls, tool_describe]

SYSTEM_PROMPT = (
    "You are a data-focused assistant. "
    "If a question requires information from the CSV, first use an appropriate tool. "
    "Use only one tool call per step if possible. "
    "Answer concisely and in a structured way. "
    "If no tool fits, briefly explain why.\n\n"
    "Available tools:\n{tools}\n"
    "Use only these tools: {tool_names}."
)

# structure the agent prompt with system and human messages, and a placeholder for the agent's reasoning
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT), # defines the policy and available tools
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad") # agent_scratchpad is where the agens stores the intermediate steps, which tools it has called and results it has received
    ]
)

_tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
_tool_names = ", ".join(t.name for t in tools)
prompt = prompt.partial(tools=_tool_desc, tool_names=_tool_names)

_agent_executor = None

def get_agent_executor():
    global _agent_executor
    if _agent_executor is not None:
        return _agent_executor

    primary_llm = ChatOpenRouter(
        model="poolside/laguna-s-2.1:free",
        temperature=0.1,
        max_retries=3,
    )
    # IMPORTANT: fallback must be OFF the free pool, or you just hit the
    # same shared rate limit twice. Use a cheap paid model instead.
    fallback_llm = ChatOpenRouter(
        model="meta-llama/llama-3.1-8b-instruct",  # paid tier, no ':free'
        temperature=0.1,
    )

    llm = primary_llm.with_fallbacks([fallback_llm])
    agent = create_tool_calling_agent(llm, tools, prompt)
    _agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=5)
    return _agent_executor

def ask_agent(query: str, retries: int = 4, base_delay: float = 8.0) -> str:
    agent_executor = get_agent_executor()
    last_err = None
    for attempt in range(retries):
        try:
            return agent_executor.invoke({"input": query})["output"]
        except TooManyRequestsResponseError as e:
            last_err = e
            if attempt < retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"[rate limited] retrying in {delay:.0f}s (attempt {attempt+1}/{retries})...")
                time.sleep(delay)
    raise last_err

if __name__ == "__main__":
    user_query = "Which columns have missing values? List 'Column: Count'."
    result = ask_agent(user_query)
    print("\n=== AGENT ANSWER ===")
    print(result)