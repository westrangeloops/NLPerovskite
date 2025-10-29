from datasets import load_from_disk
from langchian.agents import create_react_agent

ds = load_from_disk("arxiv_papers_en_perovskite")

print(len(ds["train"])) # We got 1677 papers, we now will create a langhcain pipeline to search for relationship-structure formulas in the text of the papers.

# I will create a graph rag using lingchain for each of the papers, then I will use the rag to search for relationship-structure formulas in the text of the papers.
# 1. Create the agent:
with open("system_prompt.txt", "r") as file:
    system_prompt = file.read()

# Bindary Response Format Yes or No : True or False to the question if the paper contains a discussion about the relationship-structure.
ResponseFormat = {
    "type": "object",
    "properties": {
        "response": {"type": "boolean"}
    },
    "required": ["response"]
}

agent = create_agent(
    model=Ollama(model="phi4:3b"),
    tools=[], # We will add the tools later.
    system_message=system_prompt,
    temperature=0.0
)

# Lets add the context to the agent:
context = ds["train"][0]["text"]

question = "Does this paper contain a discussion about the relationship-structure?" 
response = agent.invoke(
    {"input": question,
     "context": context}
    )

print(response)