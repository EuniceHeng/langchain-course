from typing import Any            # Import type annotation for function return values
from dotenv import load_dotenv    # Imports .env file variables into the environment


from langchain import hub                                         # Used to fetch a ReAct agent template from LangChain Hub
from langchain.agents import AgentExecutor, create_react_agent    # Base classes and agent creation utilities
from langchain_core.tools import Tool                             # Used to create tool wrappers

# For experimental agent and toolkits, like CSV and Python REPL
from langchain_experimental.agents.agent_toolkits import create_csv_agent
from langchain_experimental.tools import PythonREPLTool

from langchain_openai import ChatOpenAI    # OpenAI LLM wrapper for LangChain

# Load any .env file variables found in the filesystem (API keys, etc)
load_dotenv()


def main():
    print("Start...")

    # Instructions the agent will follow when forming answers and using the REPL
    instructions = """
    You are an agent designed to write and execute python code to answer questions.
    You have access to a python REPL, which you can use to execute python code.
    You have qrcode package installed
    If you get an error, debug your code and try again.
    Only use the output of your code to answer the question. 
    You might know the answer without running any code, but you should still run the code to get the answer.
    If it does not seem like you can write code to answer the question, just return "I don't know" as the answer.
    """

    # Fetch the base ReAct prompt template from LangChain's hub
    base_prompt = hub.pull("langchain-ai/react-agent-template")

    # Inserts custom instructions as part of the final agent prompt
    prompt = base_prompt.partial(instructions=instructions)

    # Define available tools: in this case, a Python REPL to execute code
    tools = [PythonREPLTool()]

    # Create an agent that uses the ReAct pattern with the given prompt, LLM, and tools
    python_agent = create_react_agent(
        prompt=prompt,
        llm=ChatOpenAI(temperature=0, model="gpt-4-turbo"),
        tools=tools,
    )

    # Wrap the agent in an executor for running it conveniently
    python_agent_executor = AgentExecutor(agent=python_agent, tools=tools, verbose=True)

    # Create a specialized agent for answering questions related to a CSV file (episode_info.csv)
    csv_agent_executor: AgentExecutor = create_csv_agent(
        llm=ChatOpenAI(temperature=0, model="gpt-4"),
        path="episode_info.csv",
        verbose=True,
        allow_dangerous_code=True  # Allows unsafe code execution, use with caution
    )

    ################################ Router Grand Agent ########################################################

    # Wrap the python agent executor with a uniform callable interface for Tool() use
    def python_agent_executor_wrapper(original_prompt: str) -> dict[str, Any]:
        return python_agent_executor.invoke({"input": original_prompt})

    # Create a list of tools: a Python executor and a CSV agent
    tools = [
        Tool(
            name="Python Agent",
            func=python_agent_executor_wrapper,
            description="""useful when you need to transform natural language to python and execute the python code,
                          returning the results of the code execution
                          DOES NOT ACCEPT CODE AS INPUT""",
        ),
        Tool(
            name="CSV Agent",
            func=csv_agent_executor.invoke,
            description="""useful when you need to answer question over episode_info.csv file,
                         takes an input the entire question and returns the answer after running pandas calculations""",
        ),
    ]

    # Create new prompt for the top-level agent that chooses between tools
    prompt = base_prompt.partial(instructions="")

    # Create the final grand agent that routes between tool choices (CSV or Python executor)
    grand_agent = create_react_agent(
        prompt=prompt,
        llm=ChatOpenAI(temperature=0, model="gpt-4-turbo"),
        tools=tools,
    )

    # Wrap the grand agent in its own executor for simpler interfacing
    grand_agent_executor = AgentExecutor(agent=grand_agent, tools=tools, verbose=True)

    # Query 1: Which season has the most episodes? (will use the CSV agent)
    print(
        grand_agent_executor.invoke(
            {
                "input": "which season has the most episodes?",
            }
        )
    )

    # Query 2: Generate and save 15 QR codes to a certain URL (will use the Python agent)
    print(
        grand_agent_executor.invoke(
            {
                "input": "Generate and save in current working directory 15 qrcodes that point to `www.udemy.com/course/langchain`",
            }
        )
    )


if __name__ == "__main__":
    main()
