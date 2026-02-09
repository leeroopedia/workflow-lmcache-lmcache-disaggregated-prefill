"""
vLLM Instance Launcher for Disaggregated Prefill

Launches vLLM serving instances configured as either prefillers (KV producers)
or decoders (KV consumers) with the LMCache connector for NIXL-based KV
cache transfer.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Consistent hashing across processes is required for KV cache correctness
DEFAULT_ENV = {"PYTHONHASHSEED": "0"}


@dataclass
class VLLMInstanceConfig:
    """Configuration for a single vLLM serving instance."""
    role: str  # "prefiller" or "decoder"
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    port: int = 7100
    gpu_device: int = 0
    lmcache_config_file: str = ""
    enforce_eager: bool = True
    disable_prefix_caching: bool = True
    extra_vllm_args: list[str] = field(default_factory=list)

    @property
    def kv_role(self) -> str:
        return "kv_producer" if self.role == "prefiller" else "kv_consumer"

    @property
    def rpc_port_label(self) -> str:
        return "producer1" if self.role == "prefiller" else "consumer1"

    def kv_transfer_config(self) -> dict:
        """Build the --kv-transfer-config JSON for this instance."""
        config = {
            "kv_connector": "LMCacheConnectorV1",
            "kv_role": self.kv_role,
            "kv_connector_extra_config": {
                "discard_partial_chunks": False,
                "lmcache_rpc_port": self.rpc_port_label,
            },
        }
        if self.role == "decoder":
            config["kv_connector_extra_config"]["skip_last_n_tokens"] = 1
        return config


def build_vllm_command(config: VLLMInstanceConfig) -> list[str]:
    """Build the vllm serve command for the given instance config.

    Args:
        config: Instance configuration.

    Returns:
        Command as a list of strings suitable for subprocess.Popen.
    """
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.model,
        "--port", str(config.port),
        "--disable-log-requests",
    ]
    if config.enforce_eager:
        cmd.append("--enforce-eager")
    if config.disable_prefix_caching:
        cmd.append("--no-enable-prefix-caching")

    kv_config_json = json.dumps(config.kv_transfer_config())
    cmd.extend(["--kv-transfer-config", kv_config_json])
    cmd.extend(config.extra_vllm_args)
    return cmd


def build_env(config: VLLMInstanceConfig) -> dict[str, str]:
    """Build environment variables for the vLLM subprocess.

    Args:
        config: Instance configuration.

    Returns:
        Environment dict.
    """
    env = os.environ.copy()
    env.update(DEFAULT_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_device)
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["UCX_TLS"] = "cuda_ipc,cuda_copy,tcp"
    if config.lmcache_config_file:
        env["LMCACHE_CONFIG_FILE"] = config.lmcache_config_file
    return env


def launch_instance(
    config: VLLMInstanceConfig,
    log_file: Optional[str] = None,
) -> subprocess.Popen:
    """Launch a vLLM instance as a subprocess.

    Args:
        config: Instance configuration.
        log_file: Optional path to redirect stdout/stderr.

    Returns:
        The Popen process handle.
    """
    cmd = build_vllm_command(config)
    env = build_env(config)

    logger.info(
        "Launching %s on GPU %d, port %d (model: %s)",
        config.role, config.gpu_device, config.port, config.model,
    )
    logger.debug("Command: %s", " ".join(cmd))

    if log_file:
        fh = open(log_file, "w")
        proc = subprocess.Popen(
            cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
    else:
        proc = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)

    logger.info("%s launched with PID %d.", config.role.capitalize(), proc.pid)
    return proc


def wait_for_server(port: int, host: str = "localhost", timeout: int = 1200) -> bool:
    """Poll a vLLM server until it responds on its health endpoint.

    Args:
        port: Server port.
        host: Server hostname.
        timeout: Maximum seconds to wait.

    Returns:
        True if the server became ready, False on timeout.
    """
    import urllib.request
    import urllib.error

    url = f"http://{host}:{port}/v1/completions"
    start = time.time()
    logger.info("Waiting for server on %s:%d ...", host, port)

    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            logger.info("Server on port %d is ready.", port)
            return True
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(1)

    logger.error("Timeout waiting for server on port %d after %ds.", port, timeout)
    return False


def terminate_processes(processes: list[subprocess.Popen]) -> None:
    """Gracefully terminate a list of subprocesses.

    Sends SIGTERM, waits briefly, then SIGKILL any survivors.

    Args:
        processes: List of Popen handles.
    """
    for proc in processes:
        if proc.poll() is None:
            logger.info("Terminating PID %d...", proc.pid)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    time.sleep(2)

    for proc in processes:
        if proc.poll() is None:
            logger.warning("Force killing PID %d.", proc.pid)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass

    logger.info("All processes terminated.")
