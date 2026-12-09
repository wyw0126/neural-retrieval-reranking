"""Multi-turn conversation smoke test using the existing /search service."""
import argparse
import asyncio
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from app.agent.graph import AgentEngine
from app.agent.memory import ConversationEngine, open_checkpointer
from app.config import load_settings
from app.llm.client import LLMClient
from scripts.serving.smoke_rag import HTTPBackend


async def run(args):
    settings=load_settings()
    if args.backend:
        settings=settings.model_copy(update={"agent_memory_backend":args.backend})
    async with LLMClient(settings) as llm, open_checkpointer(settings) as saver:
        agent=AgentEngine(settings,HTTPBackend(args.base_url),llm)
        conversation=ConversationEngine(settings,agent,llm,saver)
        for question in args.query:
            result=await conversation.answer(args.thread_id,question,auto_route=True,
                rewrite=True,grade=True,iterative=True,max_retries=2)
            print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        print(json.dumps({"thread_id":args.thread_id,"history":await conversation.history(args.thread_id)},
                         ensure_ascii=False),file=sys.stderr)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thread-id",required=True)
    p.add_argument("--query",action="append",required=True)
    p.add_argument("--backend",choices=["memory","postgres"])
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    asyncio.run(run(p.parse_args()))


if __name__=="__main__":
    main()
