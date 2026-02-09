"""
Disaggregated Prefill Proxy Server

FastAPI-based proxy that orchestrates the prefill-decode pipeline:
1. Receives OpenAI-compatible requests from clients
2. Tokenizes input via any available vLLM instance
3. Forwards to a prefiller for KV cache computation
4. Waits for ZMQ notification that KV transfer is complete
5. Streams the decode response back to the client

Based on the LMCache disagg_proxy_server.py reference implementation.
"""

import asyncio
import itertools
import json
import logging
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Optional

import httpx
import msgspec
import numpy as np
import zmq
import zmq.asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ClientInfo:
    """Connection info for a prefiller or decoder vLLM instance."""
    client: httpx.AsyncClient
    host: Optional[str] = None
    init_port: Optional[list[int]] = None
    alloc_port: Optional[list[int]] = None

    async def aclose(self) -> None:
        await self.client.aclose()


class StatsCalculator:
    """Tracks and periodically logs prefill-only TTFT latency statistics."""

    def __init__(self, log_interval: float = 5.0) -> None:
        self._stats: list[float] = []
        self._last_log_time = time.time()
        self._log_interval = log_interval

    def add(self, value: float) -> None:
        self._stats.append(value)
        if time.time() - self._last_log_time > self._log_interval:
            self._log_stats()
            self._last_log_time = time.time()

    def _log_stats(self) -> None:
        np_arr = np.array(self._stats) * 1000  # convert to ms
        logger.info(
            "\nNum requests: %d\n"
            "Prefill node TTFT stats:\n"
            "  Average (ms):          %.2f\n"
            "  Median (ms):           %.2f\n"
            "  99th Percentile (ms):  %.2f",
            len(self._stats),
            np.mean(np_arr),
            np.median(np_arr),
            np.percentile(np_arr, 99),
        )


# ---------------------------------------------------------------------------
# Host/port pairing logic
# ---------------------------------------------------------------------------

def pair_hosts_and_ports(
    hosts: list[str],
    ports: list[int],
    count: Optional[int] = None,
) -> list[tuple[str, int]]:
    """Build (host, port) pairs with flexible expansion strategies.

    Strategies:
    - Single host + single port + count: incremental ports on the same host
    - Single host + multiple ports: pair the host with each port
    - Multiple hosts + single port: pair each host with the same port
    - Multiple hosts + multiple ports: strict 1-to-1 (lengths must match)

    Args:
        hosts: List of hostnames.
        ports: List of port numbers.
        count: Optional instance count for incremental port mode.

    Returns:
        List of (host, port) tuples.
    """
    if not isinstance(hosts, list):
        hosts = [hosts]
    if not isinstance(ports, list):
        ports = [ports]

    if len(hosts) == 1 and len(ports) == 1:
        if count is None or count <= 1:
            return [(hosts[0], ports[0])]
        return [(hosts[0], ports[0] + i) for i in range(count)]

    if len(hosts) == 1:
        return [(hosts[0], p) for p in ports]
    if len(ports) == 1:
        return [(h, ports[0]) for h in hosts]

    if len(hosts) != len(ports):
        raise ValueError("Length mismatch between hosts and ports for pairing")
    return list(zip(hosts, ports, strict=False))


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app(args) -> FastAPI:
    """Create and configure the FastAPI proxy application.

    Args:
        args: Parsed CLI arguments (see ``scripts/launch_proxy.py``).

    Returns:
        Configured FastAPI application.
    """
    zmq_ctx = zmq.asyncio.Context()
    run_proxy = True
    stats_calculator = StatsCalculator()
    counter = 0
    round_robin_counter = itertools.count()

    # Session binding settings
    bound_client = os.getenv("CLIENT_BOUND", "false").lower() == "true"
    bound_key = os.getenv("CLIENT_BOUND_KEY", "session-id")
    bound_clients_max = 1024 * 1024

    # ------------------------------------------------------------------
    # ZMQ pull server (receives notifications from prefillers)
    # ------------------------------------------------------------------
    async def zmq_pull_server() -> None:
        nonlocal run_proxy
        socket = zmq_ctx.socket(zmq.PULL)
        proxy_url = f"{args.proxy_host}:{args.proxy_port}"
        try:
            socket.bind(f"tcp://{proxy_url}")
        except zmq.ZMQError:
            logger.exception("ZMQ proxy server failed to bind on %s", proxy_url)
            return
        logger.info("ZMQ proxy server started on %s", proxy_url)

        while run_proxy:
            try:
                msg_bytes = await socket.recv()
            except zmq.Again:
                await asyncio.sleep(0.01)
                continue
            except zmq.ZMQError as exc:
                if exc.errno in (zmq.ETERM, zmq.ENOTSOCK):
                    break
                logger.warning("ZMQ recv error: %s", exc)
                await asyncio.sleep(0.05)
                continue

            try:
                # Decode using msgspec (lmcache PDMsg protocol)
                from lmcache.v1.storage_backend.pd_backend import PDMsg, ProxyNotif
                msg = msgspec.msgpack.decode(msg_bytes, type=PDMsg)
            except Exception:
                logger.debug("ZMQ received non-PD message, skipping.")
                continue

            from lmcache.v1.storage_backend.pd_backend import ProxyNotif
            if isinstance(msg, ProxyNotif):
                req_id = msg.req_id
                app.state.finished_reqs[req_id] += 1
                logger.debug("Prefill of req %s done.", req_id)

        socket.close()
        logger.info("ZMQ PULL server stopped.")

    # ------------------------------------------------------------------
    # Lifespan
    # ------------------------------------------------------------------
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal run_proxy

        # Build prefill clients
        prefill_pairs = pair_hosts_and_ports(
            args.prefiller_host, args.prefiller_port, args.num_prefillers
        )
        for host, port in prefill_pairs:
            base_url = f"http://{host}:{int(port)}"
            client = httpx.AsyncClient(timeout=None, base_url=base_url)
            _app.state.prefill_clients.append(ClientInfo(client))

        # Build decoder clients
        decoder_pairs = pair_hosts_and_ports(
            args.decoder_host, args.decoder_port, args.num_decoders
        )
        incremental_mode = (
            len(args.decoder_host) == 1
            and len(args.decoder_port) == 1
            and args.num_decoders > 1
        )
        for i, (host, port) in enumerate(decoder_pairs):
            base_url = f"http://{host}:{int(port)}"
            client = httpx.AsyncClient(timeout=None, base_url=base_url)
            if incremental_mode:
                init_ports = [p + i for p in args.decoder_init_port]
                alloc_ports = [p + i for p in args.decoder_alloc_port]
            else:
                init_ports = list(args.decoder_init_port)
                alloc_ports = list(args.decoder_alloc_port)
            _app.state.decode_clients.append(
                ClientInfo(client, host, init_ports, alloc_ports)
            )

        _app.state.total_clients = (
            _app.state.prefill_clients + _app.state.decode_clients
        )
        _app.state.zmq_task = asyncio.create_task(zmq_pull_server())

        yield

        for c in _app.state.prefill_clients:
            await c.aclose()
        for c in _app.state.decode_clients:
            await c.aclose()
        run_proxy = False
        await _app.state.zmq_task

    # ------------------------------------------------------------------
    # Create the app
    # ------------------------------------------------------------------
    app = FastAPI(lifespan=lifespan)
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.total_clients = []
    app.state.bound_clients = {}
    app.state.finished_reqs = defaultdict(int)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def round_robin_pick(clients, idx):
        return clients[idx % len(clients)]

    def round_robin_pick_clients():
        idx = next(round_robin_counter)
        tok = round_robin_pick(app.state.total_clients, idx)
        pre = round_robin_pick(app.state.prefill_clients, idx)
        dec = round_robin_pick(app.state.decode_clients, idx)
        return tok, pre, dec

    def pick_up_bound_clients(client_id: str):
        if client_id not in app.state.bound_clients:
            if len(app.state.bound_clients) >= bound_clients_max:
                app.state.bound_clients.clear()
            app.state.bound_clients[client_id] = round_robin_pick_clients()
        return app.state.bound_clients[client_id]

    def pick_clients(request: Request):
        cid = request.headers.get(bound_key) if bound_client else None
        if cid:
            return pick_up_bound_clients(cid)
        return round_robin_pick_clients()

    async def send_request(client: httpx.AsyncClient, endpoint: str, data: dict):
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
        response = await client.post(endpoint, json=data, headers=headers)
        response.raise_for_status()
        return response

    async def stream_response(client: httpx.AsyncClient, endpoint: str, data: dict):
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
        async with client.stream("POST", endpoint, json=data, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk

    async def wait_kv_ready(req_id: str, num_tp_rank: int):
        while app.state.finished_reqs[req_id] < num_tp_rank:
            await asyncio.sleep(0.0001)
        logger.debug("Prefill node signaled kv ready for req %s", req_id)
        app.state.finished_reqs.pop(req_id)

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------
    @app.post("/v1/completions")
    async def handle_completions(request: Request):
        nonlocal counter
        counter += 1
        req_id = str(counter)

        st = time.time()
        req_data = await request.json()
        tok_client, pre_client, dec_client = pick_clients(request)

        # Tokenize
        tok_out = await send_request(
            tok_client.client, "/tokenize", {"prompt": req_data["prompt"]}
        )
        tok_out = tok_out.json()

        org_max_tokens = req_data["max_tokens"]
        req_data["prompt"] = tok_out["tokens"]
        req_data["max_tokens"] = 1

        disagg_spec = {
            "req_id": req_id,
            "receiver_host": dec_client.host,
            "receiver_init_port": dec_client.init_port,
            "receiver_alloc_port": dec_client.alloc_port,
        }
        num_tp_rank = len(dec_client.init_port or [])

        req_data["kv_transfer_params"] = {
            "ret_first_tok": True,
            "disagg_spec": disagg_spec,
        }
        req_data["stream"] = False
        stream_options = req_data.pop("stream_options", None)

        prefill_out = await send_request(
            pre_client.client, "/v1/completions", req_data
        )
        prefill_out = prefill_out.json()

        stats_calculator.add(time.time() - st)

        req_data["max_tokens"] = org_max_tokens - 1
        req_data["prompt"].append(prefill_out["kv_transfer_params"]["first_tok"])
        req_data.pop("kv_transfer_params")
        req_data["stream"] = True
        if stream_options is not None:
            req_data["stream_options"] = stream_options

        async def generate():
            head = {
                "id": prefill_out["id"],
                "object": "text_completion",
                "created": prefill_out["created"],
                "model": prefill_out["model"],
                "choices": [{
                    "index": 0,
                    "text": prefill_out["choices"][0]["text"],
                    "logprobs": None,
                    "finish_reason": None,
                    "stop_reason": None,
                }],
                "usage": None,
            }
            yield ("data: " + json.dumps(head, separators=(",", ":")) + "\n\n").encode()
            await wait_kv_ready(req_id, num_tp_rank)
            async for chunk in stream_response(
                dec_client.client, "/v1/completions", req_data
            ):
                yield chunk

        return StreamingResponse(generate(), media_type="application/json")

    @app.post("/v1/chat/completions")
    async def handle_chat_completions(request: Request):
        nonlocal counter
        counter += 1
        req_id = str(counter)

        st = time.time()
        req_data = await request.json()
        tok_client, pre_client, dec_client = pick_clients(request)

        tok_out = await send_request(
            tok_client.client, "/tokenize", {"messages": req_data["messages"]}
        )
        tok_out = tok_out.json()

        org_max_tokens = req_data["max_tokens"]
        req_data["prompt"] = tok_out["tokens"]
        req_data["max_tokens"] = 1

        org_max_completion_tokens = req_data.pop("max_completion_tokens", None)
        if org_max_completion_tokens is not None:
            req_data["max_completion_tokens"] = 1

        disagg_spec = {
            "req_id": req_id,
            "receiver_host": dec_client.host,
            "receiver_init_port": dec_client.init_port,
            "receiver_alloc_port": dec_client.alloc_port,
        }
        num_tp_rank = len(dec_client.init_port or [])

        req_data["kv_transfer_params"] = {
            "ret_first_tok": True,
            "disagg_spec": disagg_spec,
        }
        req_data["stream"] = False
        stream_options = req_data.pop("stream_options", None)

        prefill_out = await send_request(
            pre_client.client, "/v1/completions", req_data
        )
        prefill_out = prefill_out.json()

        stats_calculator.add(time.time() - st)

        req_data["max_tokens"] = org_max_tokens - 1
        if org_max_completion_tokens is not None:
            req_data["max_completion_tokens"] = org_max_completion_tokens - 1
        req_data["prompt"].append(prefill_out["kv_transfer_params"]["first_tok"])
        req_data.pop("kv_transfer_params")
        req_data["stream"] = True
        if stream_options is not None:
            req_data["stream_options"] = stream_options

        async def generate():
            initial = {
                "id": prefill_out["id"],
                "object": "chat.completion.chunk",
                "created": prefill_out["created"],
                "model": prefill_out["model"],
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": None,
                    "finish_reason": None,
                }],
            }
            yield ("data: " + json.dumps(initial, separators=(",", ":")) + "\n\n").encode()

            head = {
                "id": prefill_out["id"],
                "object": "chat.completion.chunk",
                "created": prefill_out["created"],
                "model": prefill_out["model"],
                "choices": [{
                    "index": 0,
                    "delta": {"content": prefill_out["choices"][0]["text"]},
                    "logprobs": None,
                    "finish_reason": None,
                }],
            }
            yield ("data: " + json.dumps(head, separators=(",", ":")) + "\n\n").encode()

            await wait_kv_ready(req_id, num_tp_rank)

            async for chunk in stream_response(
                dec_client.client, "/v1/completions", req_data
            ):
                chunk_str = chunk.decode("utf-8")
                if chunk_str.startswith("data: ") and not chunk_str.startswith("data: [DONE]"):
                    try:
                        json_str = chunk_str[6:].strip()
                        if json_str:
                            comp = json.loads(json_str)
                            chat_data = {
                                "id": comp["id"],
                                "object": "chat.completion.chunk",
                                "created": comp["created"],
                                "model": comp["model"],
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": comp["choices"][0]["text"]},
                                    "logprobs": comp["choices"][0].get("logprobs"),
                                    "finish_reason": comp["choices"][0].get("finish_reason"),
                                }],
                            }
                            yield (
                                "data: "
                                + json.dumps(chat_data, separators=(",", ":"))
                                + "\n\n"
                            ).encode()
                    except (json.JSONDecodeError, KeyError):
                        yield chunk
                else:
                    yield chunk

        return StreamingResponse(generate(), media_type="application/json")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app
