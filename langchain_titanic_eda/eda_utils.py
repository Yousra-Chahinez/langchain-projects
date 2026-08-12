import os, json
import pandas as pd
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

DF_PATH = "data/titanic.csv"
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
        MessagesPlaceholder(variable_name="agent_scratchpad") # agent_scratchpad is where the agent's reasoning and tool calls will be stored
    ]
)

_tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
_tool_names = ", ".join(t.name for t in tools)
prompt = prompt.partial(tools=_tool_desc, tool_names=_tool_names)