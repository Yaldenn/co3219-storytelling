"""
Distributed multi-agent storytelling agent (one container = one agent).
 
Stack: FastAPI + LangGraph (per-agent workflow), Redis (live shared state and
leader lock), RabbitMQ (proposal broadcast), PostgreSQL (permanent history).
 
How the pieces fit together
---------------------------
0. A reader chooses the story premise in the web page (POST /api/premise).
   That starts a new story: live state is reset in Redis, the premise is saved.
1. Every agent runs a LangGraph workflow: analyse -> propose -> check -> publish.
   Publishing stores the proposal in Redis and broadcasts it on RabbitMQ.
2. Every OTHER agent receives the proposal and votes on it (score 1-10).
3. One agent at a time acts as orchestrator (leader). It is elected with a
   Redis lock, so if its pod dies another agent takes over within ~10 s.
4. The orchestrator picks the best-scoring proposal that is still based on the
   current story version and commits it with an atomic compare-and-set in Redis
   (Lua script). Stale or losing proposals are rejected: that is the conflict
   resolution. Committed text is saved to PostgreSQL and pushed to every
   connected browser over WebSockets.
"""
import asyncio
import json
import logging
import os
import random
import re
import socket
import time
import uuid
from contextlib import asynccontextmanager
from typing import TypedDict
 
import aio_pika
import asyncpg
import httpx
import redis.asyncio as aioredis
from fastapi import BackgroundTasks, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from langgraph.graph import END, START, StateGraph
from prometheus_client import Counter, Gauge, make_asgi_app
from pydantic import BaseModel
 
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('agent')
 
# ---------------------------------------------------------------- config
NAME = os.getenv('AGENT_NAME', socket.gethostname())
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
RABBIT_HOST = os.getenv('RABBIT_HOST', 'localhost')
PG_HOST = os.getenv('PG_HOST', 'localhost')
PG_PASSWORD = os.getenv('PG_PASSWORD', 'co3219')
API_KEY = os.getenv('LLM_API_KEY', '')
LLM_BASE_URL = os.getenv('LLM_BASE_URL', 'https://api.groq.com/openai/v1')
MODEL = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')
LLM_REASONING = os.getenv('LLM_REASONING_EFFORT', '')      # 'low' for reasoning models such as gpt-oss; empty otherwise
LLM_HEADROOM = int(os.getenv('LLM_TOKEN_HEADROOM', '0'))   # extra tokens for models that think before answering
CONTEXT_ENTRIES = int(os.getenv('CONTEXT_ENTRIES', '8'))   # recent passages sent to the LLM (fewer = fewer tokens)
AUTO_INTERVAL = float(os.getenv('AUTO_INTERVAL', '30'))    # seconds between autonomous proposals, 0 = off
VOTE_WINDOW = float(os.getenv('VOTE_WINDOW', '8'))         # seconds the orchestrator waits for votes
MIN_SCORE = float(os.getenv('MIN_SCORE', '5'))             # minimum average vote to be accepted
MAX_PENDING = int(os.getenv('MAX_PENDING', '3'))           # do not flood the system with proposals
 
ROLES = {
    'plot': 'You are the PLOT agent in a team of writers. You move the story forward: events, twists and pacing.',
    'character': 'You are the CHARACTER agent in a team of writers. You develop characters: motives, history, emotions and relationships.',
    'dialogue': 'You are the DIALOGUE agent in a team of writers. You write natural, distinctive conversations that reveal character.',
    'editor': 'You are the EDITOR agent in a team of writers. You keep the story coherent: fix continuity, tie up loose threads and refine tone.',
}
 
# ---------------------------------------------------------------- metrics
PROPOSALS = Counter('story_proposals_total', 'Proposals published', ['role'])
COMMITS = Counter('story_commits_total', 'Proposals committed to the story')
CONFLICTS = Counter('story_conflicts_total', 'Proposals rejected (stale or outvoted)')
VERSION = Gauge('story_version', 'Current story version seen by this agent')
AGENTS = Gauge('story_active_agents', 'Active agents seen by this agent')
 
# Atomic compare-and-set: only append if we are still in the same story AND the
# story is still at the version the proposal was based on. This guarantees one
# consistent story even if two orchestrators briefly coexist during a failover,
# and stops a late proposal from an old story landing in a new one.
COMMIT_LUA = """
if redis.call('GET', KEYS[3]) ~= ARGV[3] then return -1 end
local v = tonumber(redis.call('GET', KEYS[1]) or '0')
if v ~= tonumber(ARGV[1]) then return -1 end
v = v + 1
redis.call('SET', KEYS[1], v)
redis.call('RPUSH', KEYS[2], ARGV[2])
return v
"""
 
 
async def retry(fn, what, tries=40):
    """Services start in any order in Kubernetes, so keep trying to connect."""
    for i in range(tries):
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            log.warning('waiting for %s (%s/%s): %s', what, i + 1, tries, e)
            await asyncio.sleep(2)
    raise RuntimeError(f'could not connect to {what}')
 
 
class StoryState(TypedDict, total=False):
    story_id: str
    version: int
    context: str
    directions: str
    analysis: str
    text: str
    attempts: int
    ok: bool
 
 
class Agent:
    def __init__(self):
        self.name = NAME
        self.role = os.getenv('AGENT_ROLE', '')
        self.is_leader = False
        self.busy = False
        self.clients: set[WebSocket] = set()
        self.tasks: list[asyncio.Task] = []
        self.graph = self.build_graph()
 
    # ------------------------------------------------------------ startup
    async def start(self):
        self.http = httpx.AsyncClient()
        self.r = await retry(self._connect_redis, 'redis')
        self.pg = await retry(self._connect_pg, 'postgres')
        self.rabbit = await retry(self._connect_rabbit, 'rabbitmq')
        self.channel = await self.rabbit.channel()
        self.exchange = await self.channel.declare_exchange('proposals', aio_pika.ExchangeType.FANOUT, durable=True)
 
        if not self.role:   # round-robin roles so scaling up keeps the team balanced
            seq = await self.r.incr('role:seq')
            self.role = list(ROLES)[(seq - 1) % len(ROLES)]
        log.info('agent %s started with role %s', self.name, self.role)
 
        for coro in (self.heartbeat(), self.leader_loop(), self.consume(), self.relay_updates(), self.auto_loop()):
            self.tasks.append(asyncio.create_task(coro))
 
    async def stop(self):
        for t in self.tasks:
            t.cancel()
        await self.r.delete(f'agent:{self.name}')
        await self.http.aclose()
 
    async def _connect_redis(self):
        r = aioredis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)
        await r.ping()
        return r
 
    async def _connect_pg(self):
        pool = await asyncpg.create_pool(host=PG_HOST, user='postgres', password=PG_PASSWORD, database='story')
        try:
            await pool.execute(
                'CREATE TABLE IF NOT EXISTS stories ('
                'story_id INT PRIMARY KEY, premise TEXT, created_at TIMESTAMPTZ DEFAULT now());'
                'CREATE TABLE IF NOT EXISTS passages ('
                'story_id INT, version INT, agent TEXT, role TEXT, text TEXT, '
                'created_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY (story_id, version));'
            )
        except Exception as e:  # noqa: BLE001  (another pod created them at the same moment)
            log.info('table create skipped: %s', e)
        return pool
 
    async def _connect_rabbit(self):
        return await aio_pika.connect_robust(f'amqp://guest:guest@{RABBIT_HOST}/')
 
    # ------------------------------------------------------------ LLM
    async def llm(self, system, prompt, max_tokens=250):
        """Call any OpenAI-compatible chat API (Groq by default). Returns '' on failure."""
        if not API_KEY:
            log.error('LLM_API_KEY is not set, so agents cannot write')
            return ''
        try:
            payload = {'model': MODEL, 'max_tokens': max_tokens + LLM_HEADROOM,
                       'messages': [{'role': 'system', 'content': system},
                                    {'role': 'user', 'content': prompt}]}
            if LLM_REASONING:
                payload['reasoning_effort'] = LLM_REASONING
            resp = await self.http.post(
                LLM_BASE_URL.rstrip('/') + '/chat/completions',
                headers={'Authorization': f'Bearer {API_KEY}'},
                json=payload, timeout=60,
            )
            resp.raise_for_status()
            return (resp.json()['choices'][0]['message']['content'] or '').strip()
        except Exception as e:  # noqa: BLE001
            log.warning('LLM call failed (rate limit or bad key/model?): %s', e)
            return ''
 
    # ------------------------------------------------------------ story helpers
    async def current(self):
        """The current story's premise and id (premise is '' until a reader starts a story)."""
        premise = await self.r.get('story:premise') or ''
        story_id = await self.r.get('story:id') or '0'
        return premise, story_id
 
    async def snapshot(self, n=CONTEXT_ENTRIES):
        version = int(await self.r.get('story:version') or 0)
        raw = await self.r.lrange('story:log', -n, -1)
        return version, [json.loads(x) for x in raw]
 
    @staticmethod
    def context_of(premise, entries):
        return premise + '\n\n' + '\n\n'.join(e['text'] for e in entries)
 
    async def new_story(self, premise):
        """Start a fresh story with a reader-chosen premise (the old one stays in PostgreSQL)."""
        last = await self.pg.fetchval('SELECT COALESCE(MAX(story_id), 0) FROM stories')
        story_id = max(int(last), int(await self.r.get('story:id') or 0)) + 1
        await self.r.set('story:id', story_id)      # first: this invalidates any in-flight commit
        keys = ['story:log', 'story:version', 'story:directions', 'pending']
        async for k in self.r.scan_iter('proposal:*'):
            keys.append(k)
        async for k in self.r.scan_iter('votes:*'):
            keys.append(k)
        await self.r.delete(*keys)
        await self.r.set('story:premise', premise)
        try:
            await self.pg.execute('INSERT INTO stories(story_id, premise) VALUES($1, $2) ON CONFLICT DO NOTHING',
                                  story_id, premise)
        except Exception as e:  # noqa: BLE001
            log.warning('postgres write failed: %s', e)
        await self.r.publish('story:updates', json.dumps({'type': 'reset', 'premise': premise, 'story_id': story_id}))
        log.info('%s started story %s: %s', self.name, story_id, premise)
        return story_id
 
    # ------------------------------------------------------------ LangGraph workflow (per agent)
    def build_graph(self):
        async def analyse(s: StoryState) -> StoryState:
            premise, story_id = await self.current()
            version, entries = await self.snapshot()
            context = self.context_of(premise, entries)
            dirs = await self.r.lrange('story:directions', -3, -1)
            directions = '\n'.join(dirs) or 'none'
            analysis = await self.llm(
                ROLES[self.role],
                f'Story so far:\n{context}\n\nReader directions:\n{directions}\n\n'
                'In two sentences, what does the story need next from your role?',
                max_tokens=120,
            ) or 'Continue the story in a way that fits your role.'
            return {'story_id': story_id, 'version': version, 'context': context,
                    'directions': directions, 'analysis': analysis, 'attempts': 0}
 
        async def propose(s: StoryState) -> StoryState:
            text = await self.llm(
                ROLES[self.role],
                f'Story so far:\n{s["context"]}\n\nReader directions:\n{s["directions"]}\n\n'
                f'Your analysis: {s["analysis"]}\n\n'
                'Write the next passage (2 to 4 sentences) that follows on from the story. '
                'Output only the passage, no commentary.',
                max_tokens=250,
            )
            return {'text': text, 'attempts': s.get('attempts', 0) + 1}
 
        async def check(s: StoryState) -> StoryState:
            text = s.get('text', '')
            ok = 30 < len(text) < 1500 and text not in s['context']
            return {'ok': ok}
 
        def route(s: StoryState) -> str:
            if s['ok']:
                return 'publish'
            return 'propose' if s['attempts'] < 2 else 'stop'
 
        async def publish(s: StoryState) -> StoryState:
            pid = uuid.uuid4().hex[:10]
            p = {'id': pid, 'story_id': s['story_id'], 'agent': self.name, 'role': self.role,
                 'text': s['text'], 'base_version': s['version'], 'created': time.time()}
            await self.r.set(f'proposal:{pid}', json.dumps(p), ex=120)
            await self.r.zadd('pending', {pid: p['created']})
            await self.exchange.publish(
                aio_pika.Message(body=json.dumps(p).encode(), delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
                routing_key='',
            )
            PROPOSALS.labels(self.role).inc()
            log.info('%s (%s) proposed %s on v%s', self.name, self.role, pid, s['version'])
            return {}
 
        g = StateGraph(StoryState)
        g.add_node('analyse', analyse)
        g.add_node('propose', propose)
        g.add_node('check', check)
        g.add_node('publish', publish)
        g.add_edge(START, 'analyse')
        g.add_edge('analyse', 'propose')
        g.add_edge('propose', 'check')
        g.add_conditional_edges('check', route, {'publish': 'publish', 'propose': 'propose', 'stop': END})
        g.add_edge('publish', END)
        return g.compile()
 
    async def run_cycle(self):
        if self.busy:
            return
        self.busy = True
        try:
            premise, _ = await self.current()
            if not premise:
                return   # nothing to write until a reader chooses a premise
            await self.graph.ainvoke({})
        except Exception as e:  # noqa: BLE001
            log.exception('cycle failed: %s', e)
        finally:
            self.busy = False
 
    # ------------------------------------------------------------ background loops
    async def heartbeat(self):
        while True:
            try:
                await self.r.set(f'agent:{self.name}',
                                 json.dumps({'role': self.role, 'leader': self.is_leader}), ex=10)
                VERSION.set(int(await self.r.get('story:version') or 0))
                AGENTS.set(len(await self.agents()))
            except Exception as e:  # noqa: BLE001
                log.warning('heartbeat: %s', e)
            await asyncio.sleep(3)
 
    async def agents(self):
        out = []
        async for key in self.r.scan_iter('agent:*'):
            raw = await self.r.get(key)
            if raw:
                out.append({'name': key.split(':', 1)[1], **json.loads(raw)})
        return sorted(out, key=lambda a: a['name'])
 
    async def auto_loop(self):
        if AUTO_INTERVAL <= 0:
            return
        await asyncio.sleep(random.uniform(3, AUTO_INTERVAL))
        while True:
            try:
                paused = await self.r.get('story:paused')
                if not paused and await self.r.zcard('pending') < MAX_PENDING:
                    await self.run_cycle()
            except Exception as e:  # noqa: BLE001
                log.warning('auto loop: %s', e)
            await asyncio.sleep(AUTO_INTERVAL * random.uniform(0.7, 1.3))
 
    async def consume(self):
        """Receive every proposal from RabbitMQ and vote on the ones from other agents."""
        await self.channel.set_qos(prefetch_count=4)
        queue = await self.channel.declare_queue('', exclusive=True, auto_delete=True)
        await queue.bind(self.exchange)
        async with queue.iterator() as it:
            async for message in it:
                async with message.process(requeue=False):   # ack after handling
                    p = json.loads(message.body)
                    if p['agent'] != self.name:
                        await self.evaluate(p)
 
    async def evaluate(self, p):
        pid = p['id']
        premise, story_id = await self.current()
        if p.get('story_id') != story_id:
            return   # proposal belongs to an earlier story
        if not await self.r.exists(f'proposal:{pid}') or await self.r.hexists(f'votes:{pid}', self.name):
            return
        _, entries = await self.snapshot()
        reply = await self.llm(
            ROLES[self.role],
            f'Story so far:\n{self.context_of(premise, entries)}\n\n'
            f'Proposed next passage (by the {p["role"]} agent):\n{p["text"]}\n\n'
            'Rate how well it fits the story (coherence, consistency, quality) from 1 to 10. '
            'Reply with only the integer.',
            max_tokens=5,
        )
        if not reply:
            return   # LLM unavailable: abstain rather than cast a made-up vote
        match = re.search(r'\d+', reply)
        score = max(1, min(10, int(match.group()))) if match else 5
        await self.r.hset(f'votes:{pid}', self.name, score)
        await self.r.expire(f'votes:{pid}', 120)
        log.info('%s voted %s on %s', self.name, score, pid)
 
    # ------------------------------------------------------------ orchestrator (leader election)
    async def leader_loop(self):
        while True:
            try:
                got = await self.r.set('orchestrator:lock', self.name, nx=True, ex=10)
                if not got and await self.r.get('orchestrator:lock') == self.name:
                    await self.r.expire('orchestrator:lock', 10)
                    got = True
                if got and not self.is_leader:
                    log.info('%s is now the orchestrator', self.name)
                self.is_leader = bool(got)
                if self.is_leader:
                    await self.orchestrate()
            except Exception as e:  # noqa: BLE001
                log.warning('leader loop: %s', e)
            await asyncio.sleep(2)
 
    async def orchestrate(self):
        ids = await self.r.zrangebyscore('pending', 0, time.time() - VOTE_WINDOW)
        if not ids:
            return
        props = []
        for pid in ids:
            raw = await self.r.get(f'proposal:{pid}')
            if raw is None:
                await self.r.zrem('pending', pid)
                continue
            p = json.loads(raw)
            scores = [float(v) for v in await self.r.hvals(f'votes:{pid}')]
            p['score'] = sum(scores) / len(scores) if scores else 5.0   # no votes = neutral
            props.append(p)
 
        _, story_id = await self.current()
        version = int(await self.r.get('story:version') or 0)
        fresh = [p for p in props if p.get('story_id') == story_id
                 and p['base_version'] == version and p['score'] >= MIN_SCORE]
        winner = max(fresh, key=lambda p: (p['score'], -p['created'])) if fresh else None
 
        if winner:
            entry = {'v': version + 1, 'agent': winner['agent'], 'role': winner['role'],
                     'text': winner['text'], 'ts': time.time(), 'score': round(winner['score'], 1)}
            result = await self.r.eval(COMMIT_LUA, 3, 'story:version', 'story:log', 'story:id',
                                       version, json.dumps(entry), story_id)
            if result == -1:
                winner = None   # someone else committed first, or a new story began
            else:
                COMMITS.inc()
                try:
                    await self.pg.execute(
                        'INSERT INTO passages(story_id, version, agent, role, text) VALUES($1,$2,$3,$4,$5) '
                        'ON CONFLICT DO NOTHING',
                        int(story_id), entry['v'], entry['agent'], entry['role'], entry['text'])
                except Exception as e:  # noqa: BLE001
                    log.warning('postgres write failed: %s', e)
                await self.r.publish('story:updates', json.dumps({'type': 'entry', 'entry': entry}))
                log.info('committed v%s from %s (score %.1f)', entry['v'], entry['agent'], winner['score'])
 
        for p in props:     # everything else is stale or outvoted: conflict resolved by rejection
            if not winner or p['id'] != winner['id']:
                CONFLICTS.inc()
            await self.r.delete(f'proposal:{p["id"]}', f'votes:{p["id"]}')
            await self.r.zrem('pending', p['id'])
 
    # ------------------------------------------------------------ push updates to browsers
    async def relay_updates(self):
        pubsub = self.r.pubsub()
        await pubsub.subscribe('story:updates')
        async for m in pubsub.listen():
            if m['type'] != 'message':
                continue
            for ws in list(self.clients):
                try:
                    await ws.send_text(m['data'])
                except Exception:  # noqa: BLE001
                    self.clients.discard(ws)
 
 
agent = Agent()
 
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    await agent.start()
    yield
    await agent.stop()
 
 
app = FastAPI(title='Distributed storytelling agent', lifespan=lifespan)
app.mount('/metrics', make_asgi_app())
 
 
class Direction(BaseModel):
    text: str
 
 
class Premise(BaseModel):
    text: str
 
 
@app.get('/')
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), 'static', 'index.html'))
 
 
@app.get('/health')
async def health():
    return {'status': 'ok', 'agent': NAME}
 
 
@app.get('/api/story')
async def story():
    premise, story_id = await agent.current()
    version, entries = await agent.snapshot(1000)
    return {'story_id': story_id, 'premise': premise, 'version': version,
            'entries': entries, 'served_by': NAME}
 
 
@app.get('/api/status')
async def status():
    premise, _ = await agent.current()
    return {'agent': NAME, 'role': agent.role, 'leader': agent.is_leader,
            'agents': await agent.agents(), 'pending': await agent.r.zcard('pending'),
            'has_story': bool(premise), 'paused': bool(await agent.r.get('story:paused')),
            'clients_on_this_pod': len(agent.clients)}
 
 
@app.post('/api/premise')
async def set_premise(p: Premise, tasks: BackgroundTasks):
    """A reader chooses what the story is about. This starts a brand new story."""
    text = p.text.strip()[:500]
    if len(text) < 5:
        raise HTTPException(status_code=400, detail='Please describe the story in a few words.')
    story_id = await agent.new_story(text)
    tasks.add_task(agent.run_cycle)
    return {'story_id': story_id, 'handled_by': NAME}
 
 
@app.post('/api/direction')
async def direction(d: Direction, tasks: BackgroundTasks):
    """A reader changes the narrative requirements; agents include it in their next proposal."""
    await agent.r.rpush('story:directions', d.text[:300])
    await agent.r.ltrim('story:directions', -10, -1)
    tasks.add_task(agent.run_cycle)
    return {'accepted': True, 'handled_by': NAME}
 
 
@app.post('/api/propose')
async def propose(tasks: BackgroundTasks):
    tasks.add_task(agent.run_cycle)
    return {'started': NAME}
 
 
@app.post('/api/auto')
async def auto(on: bool = True):
    """Pause or resume autonomous writing for the whole cluster (saves LLM cost)."""
    if on:
        await agent.r.delete('story:paused')
    else:
        await agent.r.set('story:paused', '1')
    return {'auto': on}
 
 
def _burn(seconds):
    end = time.time() + seconds
    while time.time() < end:
        sum(i * i for i in range(10000))
 
 
@app.get('/api/stress')
async def stress(seconds: float = 3):
    """CPU load generator for the autoscaling demo. Remove for anything real."""
    await asyncio.get_running_loop().run_in_executor(None, _burn, min(seconds, 30))
    return {'burned': seconds, 'handled_by': NAME}
 
 
@app.websocket('/ws')
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    premise, story_id = await agent.current()
    version, entries = await agent.snapshot(1000)    # new users get the latest story at once
    await ws.send_text(json.dumps({'type': 'snapshot', 'story_id': story_id, 'premise': premise,
                                   'version': version, 'entries': entries, 'served_by': NAME}))
    agent.clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        agent.clients.discard(ws)
 