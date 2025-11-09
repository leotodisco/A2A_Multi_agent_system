from fastapi import FastAPI
from pydantic import BaseModel
from host_agent_langgraph import HostAgent
import time

app = FastAPI()
host_agent: HostAgent | None = None
agent = None

@app.on_event("startup")
async def startup_event():
    global host_agent, agent
    host_agent = HostAgent()
    await host_agent.init_components()
    host_agent.create_agent()
    agent = host_agent
    print("HostAgent initialized", agent)


class QueryRequest(BaseModel):
    query: str


@app.post("/invoke_agents")
async def endpoint_prediction(request: QueryRequest):
    print(f"\n\n\nProcessing Request: {request.query}")
    global agent
    print("Agent preso")
    # if not agent:
    #     return {"error": "Agent not initialized yet."}

    print("sto per fare la invoke")
    response = await agent.invoke_agent(request.query)

    content = response["messages"][-1].content
    if "</think>" in content:
        content = content.split("</think>")[1].strip()

    print(f"\n\nresponse = {content}")
    return {"response": content}




@app.post("/test")
async def endpoint_prediction(request: QueryRequest):
    from host_agent_langgraph import main
    await main()

    return {"response": "ok"}