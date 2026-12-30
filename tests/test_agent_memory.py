import asyncio
import json
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from app.agent.memory import ConversationEngine, ResolvedQuestion, bounded_history
from app.config import Settings
from app.llm.schemas import ChatResult, TokenUsage


class Agent:
    def __init__(self):
        self.calls=[]
    async def answer(self,query,**options):
        self.calls.append(query)
        await asyncio.sleep(0)
        if query=="fail":
            raise RuntimeError("test failure")
        return {"query":query,"answer":{"answer":"Answer to "+query,
                "citations":[],"insufficient_evidence":False},"trace":[]}


class LLM:
    def __init__(self):
        self.inputs=[]
    async def chat_json(self,messages,schema,*,max_message_bytes=None):
        assert schema is ResolvedQuestion
        payload=json.loads(messages[-1].content)
        self.inputs.append(payload)
        parsed=schema(question=payload["question"]+" about "+payload["history"][-1]["question"])
        return parsed,ChatResult(content=parsed.model_dump_json(),model="fake",elapsed_ms=1.,
            attempts=1,usage=TokenUsage(prompt_tokens=10,completion_tokens=5,total_tokens=15))


def engine(saver=None,**settings):
    a,l=Agent(),LLM()
    c=ConversationEngine(Settings(_env_file=None,**settings),a,l,saver if saver is not None else InMemorySaver())
    return c,a,l


def test_followup():
    async def run():
        c,a,l=engine()
        first=await c.answer("a","Transformer")
        second=await c.answer("a","How does it work?")
        assert first["memory"]["resolution_attempts"]==0
        assert second["query"]=="How does it work?"
        assert second["resolved_question"]=="How does it work? about Transformer"
        assert second["memory"]["resolution_usage"]["total_tokens"]==15
        assert a.calls==["Transformer","How does it work? about Transformer"]
        assert len(await c.history("a"))==2
    asyncio.run(run())


def test_isolation():
    async def run():
        c,a,l=engine()
        await c.answer("a","Transformer")
        r=await c.answer("b","RNN")
        assert r["memory"]["history_turns_used"]==0 and not l.inputs
        assert len(await c.history("a"))==len(await c.history("b"))==1
    asyncio.run(run())


def test_reopen_graph():
    async def run():
        saver=InMemorySaver()
        c,_,_=engine(saver)
        await c.answer("a","Transformer")
        other,_,_=engine(saver)
        assert (await other.answer("a","Explain it"))["memory"]["history_turns_used"]==1
    asyncio.run(run())


def test_history_limit():
    async def run():
        c,_,_=engine(agent_memory_turns=1)
        await c.answer("a","one")
        await c.answer("a","two")
        assert [t["question"] for t in await c.history("a")]==["two"]
    asyncio.run(run())


def test_same_thread_serialized():
    async def run():
        c,_,_=engine()
        results=await asyncio.gather(c.answer("a","first"),c.answer("a","second"))
        assert sorted(r["memory"]["history_turns_used"] for r in results)==[0,1]
        assert len(await c.history("a"))==2
    asyncio.run(run())


def test_failure_no_history_commit():
    async def run():
        c,_,_=engine()
        with pytest.raises(RuntimeError):
            await c.answer("a","fail")
        assert await c.history("a")==[]
        r=await c.answer("a","next")
        assert r["memory"]["history_turns_used"]==0
        assert len(await c.history("a"))==1
    asyncio.run(run())


@pytest.mark.parametrize("thread",["","a/b","x"*65,"中文",None])
def test_invalid_thread(thread):
    async def run():
        c,_,_=engine()
        with pytest.raises(ValueError):
            await c.answer(thread,"query")
    asyncio.run(run())


def test_budget():
    turn={"question":"q","resolved_question":"q","answer":"x"*300,"insufficient_evidence":False}
    assert bounded_history([turn],4,256)==[]


def test_social_skips_resolution():
    async def run():
        c,_,l=engine()
        await c.answer("a","Transformer")
        await c.answer("a","你好")
        assert not l.inputs
    asyncio.run(run())


def test_scoped_agent_concurrent_turn_and_public_isolation():
    async def run():
        c, public, _ = engine()
        private_a, private_b = Agent(), Agent()
        await asyncio.gather(
            c.answer("private-a", "a", scoped_agent=private_a),
            c.answer("private-b", "b", scoped_agent=private_b),
            c.answer("public", "p"),
        )
        assert private_a.calls == ["a"]
        assert private_b.calls == ["b"]
        assert public.calls == ["p"]
        with pytest.raises(RuntimeError, match="private retrieval scope"):
            await c._turn({"question":"secret", "private_scope":True, "options":{}})
        assert public.calls == ["p"]
    asyncio.run(run())
