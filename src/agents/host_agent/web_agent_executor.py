from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    InternalError,
    Part,
    TaskState,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils import (
    new_agent_text_message,
    new_task,
)
from a2a.utils.errors import ServerError

from search_agent import agent

class WebSearchAgentExecutor(AgentExecutor):

    def __init__(self):
        self.agent = agent

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        raise ServerError(error=UnsupportedOperationError())
    
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        query = context.get_user_input()
        print("sono agent executor web search")
        task = context.current_task
        if not task:
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        try:
            state = {"query": query, "results": []}
            response = agent.invoke(state)
            print(f"Agent response = {response}\n\n\n")
            await updater.add_artifact(
                [Part(root=TextPart(text=response["summary"]))],
                name='conversion_result',
            )
            await updater.complete()
                    

        except Exception as e:
            print(f'An error occurred in the response: {e}')
            raise ServerError(error=InternalError()) from e
    