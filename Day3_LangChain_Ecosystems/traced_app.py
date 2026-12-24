import os
import time
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client

# Loads OPENAI_API_KEY, LANGSMITH_API_KEY, LANGSMITH_TRACING, and LANGSMITH_PROJECT
# from .env if not already set in the shell environment.
load_dotenv(override=True)


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY. Set it in .env or PowerShell.")

    project_name = os.getenv(
        "LANGSMITH_PROJECT", "Default"
    )  # if not set in .env, it takes the name "Default"
    # environment variable (defaulting to "false" if unset), lowercases it (so "TRUE" or "True" still match)
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("Missing LANGSMITH_API_KEY. Set it in .env or PowerShell.")

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a concise technical assistant. Answer clearly."),
            ("human", "{question}"),
        ]
    )
    chain = prompt | model | StrOutputParser()

    prompts = [
        "Give 2 charactersitics of DOG in 6 words",
        "Give a one-line PowerShell command to check Python version.",
        (
            "Write simple pythom code for add "
            "Print Output for each."
            "Make it very simple"
        ),
    ]

    print(f"Project: {project_name} (tracing={'ON' if tracing_enabled else 'OFF'})")

    # start=1 sets the starting number for idx

    for idx, question in enumerate(prompts, start=1):
        start = time.perf_counter()  # Records a high-resolution start timestamp
        response = chain.invoke({"question": question})
        elapsed = (
            time.perf_counter() - start
        )  # subtracts the start timestamp from the current timestamp

        # as-is if it is 48 characters or shorter; otherwise truncates it to 45 characters and adds
        preview = question if len(question) <= 48 else f"{question[:45]}..."
        print(
            f'run {idx} "{preview}" {elapsed:.1f}s -> \n{response.strip()}'
        )  # removes whitespace at beginning and end

    # Drain background trace queue before the script exits
    if tracing_enabled:
        Client().flush()


if __name__ == "__main__":
    main()
