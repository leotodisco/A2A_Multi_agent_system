from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import logging

from host_agent_langgraph import HostAgent
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill

from web_agent_executor import WebSearchAgentExecutor

# === LOGGING ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# === MODELLO DI RICHIESTA ===
class QueryRequest(BaseModel):
    query: str

# === FASTAPI PRINCIPALE ===
app = FastAPI(title="Host Agent API")
host_agent: HostAgent | None = None

# === CREAZIONE SERVER AGENTE WEB ===
def create_web_search_agent_server(host: str = "0.0.0.0", port: int = 8001):
    """Crea un server separato per l'agente di web search"""
    try:
        capabilities = AgentCapabilities(streaming=False, push_notifications=False)
        skill = AgentSkill(
            id="web_search",
            name="Web search Tool",
            description="Can perform a web search and summarize it",
            tags=["summarize web results", "web search"],
            examples=["Latest news in Milan?", "Who is the current Mayor of Rome?"],
        )

        agent_card = AgentCard(
            name="Web search agent",
            description="Performs a web search using duckduckgo tool.",
            url=f"http://{host}:{port}/web_search_agent/",
            version="1.0.0",
            capabilities=capabilities,
            skills=[skill],
            default_input_modes=["text"],
            default_output_modes=["text"],
        )

        request_handler = DefaultRequestHandler(
            agent_executor=WebSearchAgentExecutor(),
            task_store=InMemoryTaskStore(),
        )

        server = A2AStarletteApplication(
            agent_card=agent_card,
            http_handler=request_handler
        )

        logger.info("Building web search agent server...")
        return server.build()

    except Exception as e:
        logger.error(f"Error creating web search agent: {e}")
        raise

# === MONTA IL SERVER DELL'AGENTE SULL'APP PRINCIPALE ===
web_search_app = create_web_search_agent_server()
app.mount("/web_search_agent", web_search_app)

# === ENDPOINT PRINCIPALE ===
@app.post("/invoke_agents")
async def invoke_agents_endpoint(request: QueryRequest):
    """Invoca l'agente principale (lazy initialization di HostAgent)"""
    global host_agent
    if not host_agent:
        logger.info("Lazy-initializing HostAgent...")
        host_agent = HostAgent()
        await host_agent.init_components()
        host_agent.create_agent()
        logger.info("HostAgent initialized successfully.")

    try:
        logger.info(f"Invoking agent with query: {request.query}")
        response = await host_agent.invoke_agent(request.query)
        content = response["messages"][-1].content

        # Rimuove eventuali tag <think>
        if "</think>" in content:
            content = content.split("</think>")[1].strip()

        return {"response": content}
    except Exception as e:
        logger.error(f"Error invoking agent: {e}")
        return {"error": str(e)}

# === ENDPOINT DI TEST ===
@app.post("/test")
async def test_endpoint(request: QueryRequest):
    """Endpoint di test"""
    try:
        from host_agent_langgraph import main
        await main()
        return {"response": "ok"}
    except Exception as e:
        logger.error(f"Error in test endpoint: {e}")
        return {"error": str(e)}

# === OPTIONAL: HEALTHCHECK ===
@app.get("/health")
async def healthcheck():
    return {"status": "ok"}

# === MAIN ENTRYPOINT ===
if __name__ == "__main__":
    logger.info("Starting FastAPI + Web Search Agent server on port 8001")
    uvicorn.run(app, host="127.0.0.1", port=8001)