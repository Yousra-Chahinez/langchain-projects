# LangChain Projects

A collection of small LangChain experiments.

## Titanic — CSV Sanity-Check Agent
Based on a tutorial from **Towards Data Science**: [Build a CSV Sanity-Check Agent in Python](https://towardsdatascience.com/langchain-for-eda-build-a-csv-sanity-check-agent-in-python/)
A LangChain agent that answers questions about the Titanic dataset using tool calling. The agent has access to tools for inspecting column data types, checking null counts, and generating descriptive statistics from `titanic.csv`.

On top of the tutorial, I added handling for rate-limit errors (e.g. `TooManyRequestsResponseError`) with retry/backoff, since the free-tier models used here hit rate limits easily.

**Usage:**
```bash
python eda_utils.py       # run the agent
python mini_eval.py       # run sample evaluation questions
```