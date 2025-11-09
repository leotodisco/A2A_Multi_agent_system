import httpx
import asyncio
from a2a.client import A2ACardResolver
import json
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from a2a.types import (
    AgentCard,
    MessageSendParams,
    SendMessageRequest,
    SendMessageSuccessResponse,
    Message, Role, Part, TextPart
)
import uuid
from remote_agent_connection import RemoteAgentConnections

#addresses = ["http://127.0.0.1:10000"] # web search agent

addresses = ["http://web_search_agent:10000"]
class HostAgent:
    def __init__(self):
        self.cards = {}
        self.remote_agent_connections = {}
        self.agents = "No agents available."
        self.root_agent = None

    async def init_components(self):
        """Inizializzazione asincrona (non si può usare async __init__)."""
        async with httpx.AsyncClient(timeout=500) as client:
            for address in addresses:
                card_resolver = A2ACardResolver(client, address)
                try:
                    card = await card_resolver.get_agent_card()
                    remote_connection = RemoteAgentConnections(
                        agent_card=card, agent_url=address
                    )
                    self.remote_agent_connections[card.name] = remote_connection
                    self.cards[card.name] = card
                except Exception as e:
                    print(f"Error initializing {address}: {e}")

            agent_info = [
                json.dumps({"name": card.name, "description": card.description})
                for card in self.cards.values()
            ]

            self.agents = "\n".join(agent_info) if agent_info else "No agents available."

    async def send_message(self, agent_name: str, task: str):
        """Invia un messaggio a un agente remoto."""

        print(f"\nAgent name = {agent_name}")
        print(f"Task = {task}")
        print(f"Remote agent connections = {self.remote_agent_connections}")

        client = self.remote_agent_connections[agent_name]
        if not client:
            print("Client not available")
            raise ValueError(f"Client {agent_name} non disponibile.")
        
        message_id = str(uuid.uuid4())

        payload = {
            "message": {
                "role": "user",
                "part": [{"type": "text", "text": task}],
                "messageId": message_id
            }
        }
        part = Part(root=TextPart(kind="text", text=task))
        mess = Message(message_id=message_id,
                       role=Role("user"),
                       parts=[part]
                       )

        message_request = SendMessageRequest(
            id=message_id,
            params=MessageSendParams(message=mess)
        )

        print(f"\nmessage_request = {message_request}")

        send_response = await client.send_message(message_request)
        print(f"\n send response = {send_response}")
        if not isinstance(send_response.root, SendMessageSuccessResponse):
            print("Non-success response")

        json_content = json.loads(send_response.root.model_dump_json(exclude_none=True))
        print(f"\n json content = {json_content}")
        resp = []
        if json_content.get("result", {}).get("artifacts"):
            for artifact in json_content["result"]["artifacts"]:
                if artifact.get("parts"):
                    resp.extend(artifact["parts"])
        return resp

    def create_agent(self):
        """Crea un agente LangChain per orchestrare altri agenti."""
        model = init_chat_model(model="qwen2.5:0.5b", model_provider="ollama", host="http://ollama:11434", timeout=None)
        react_agent = create_agent(
            model=model,
            system_prompt=(
                f"You are an agent capable of orchestrating other agents "
                f"based on the user request.\n<Available Agents>\n{self.agents}\n</Available Agents>"
            ),
            tools=[self.send_message]
        )
        self.root_agent = react_agent

    async def invoke_agent(self, user_query):
        inputs = {"messages": [{"role": "user", "content": user_query}]}
        print("\n\nAgent invoked....", inputs)
        response = await self.root_agent.ainvoke(inputs)
        return response


async def main():
    host_agent = HostAgent()
    await host_agent.init_components()
    host_agent.create_agent()
    print("\n\nAgent creato...")
    response = await host_agent.invoke_agent("What is the current Serie A standings?")
    print(f"""\n\nresponse = {response["messages"][-1].content.split("</think>")[1].strip()}""")


if __name__ == '__main__':
    asyncio.run(main())