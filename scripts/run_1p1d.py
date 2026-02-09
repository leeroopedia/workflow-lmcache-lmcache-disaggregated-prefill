#!/usr/bin/env python3
"""
Run the full 1-prefiller / 1-decoder disaggregated prefill workflow.

This is the primary entry point. It:
  1. Validates prerequisites (GPUs, packages, HF token)
  2. Launches the proxy server
  3. Launches the decoder instance
  4. Launches the prefiller instance
  5. Waits for all components to be ready
  6. Keeps running until interrupted (Ctrl-C)

Usage:
    python scripts/run_1p1d.py
    python scripts/run_1p1d.py --model meta-llama/Llama-3.1-8B-Instruct
    python scripts/run_1p1d.py --skip-validation   # skip GPU/package checks
    python scripts/run_1p1d.py --help
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model name",
    )
    parser.add_argument(
        "--proxy-port", type=int, default=9100,
        help="Proxy server port (default: 9100)",
    )
    parser.add_argument(
        "--prefiller-port", type=int, default=7100,
        help="Prefiller vLLM port (default: 7100)",
    )
    parser.add_argument(
        "--decoder-port", type=int, default=7200,
        help="Decoder vLLM port (default: 7200)",
    )
    parser.add_argument(
        "--prefiller-gpu", type=int, default=0,
        help="GPU device ID for prefiller (default: 0)",
    )
    parser.add_argument(
        "--decoder-gpu", type=int, default=1,
        help="GPU device ID for decoder (default: 1)",
    )
    parser.add_argument(
        "--skip-validation", action="store_true",
        help="Skip prerequisite validation checks",
    )
    parser.add_argument(
        "--hf-token", type=str, default=None,
        help="HuggingFace token (default: from HF_TOKEN env var)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    processes: list[subprocess.Popen] = []

    # ------------------------------------------------------------------
    # Step 1: Validate prerequisites
    # ------------------------------------------------------------------
    if not args.skip_validation:
        logger.info("Step 1/5: Validating prerequisites...")
        from src.validation.checks import validate_environment
        try:
            validate_environment(min_gpus=2, hf_token=args.hf_token)
        except (EnvironmentError, ImportError) as e:
            logger.error("Prerequisite check failed: %s", e)
            sys.exit(1)
    else:
        logger.info("Step 1/5: Skipping prerequisite validation.")

    # ------------------------------------------------------------------
    # Shutdown handler
    # ------------------------------------------------------------------
    def cleanup(signum=None, frame=None):
        logger.info("Shutting down all components...")
        from src.launcher.vllm_launcher import terminate_processes
        terminate_processes(processes)
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    # ------------------------------------------------------------------
    # Step 2: Launch proxy
    # ------------------------------------------------------------------
    logger.info("Step 2/5: Launching proxy server on port %d...", args.proxy_port)
    proxy_cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "launch_proxy.py"),
        "--host", "localhost",
        "--port", str(args.proxy_port),
        "--prefiller-host", "localhost",
        "--prefiller-port", str(args.prefiller_port),
        "--num-prefillers", "1",
        "--decoder-host", "localhost",
        "--decoder-port", str(args.decoder_port),
        "--decoder-init-port", "7300",
        "--decoder-alloc-port", "7400",
        "--proxy-host", "localhost",
        "--proxy-port", "7500",
        "--num-decoders", "1",
    ]
    proxy_log = open(PROJECT_ROOT / "proxy.log", "w")
    proxy_proc = subprocess.Popen(
        proxy_cmd,
        stdout=proxy_log, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    processes.append(proxy_proc)
    logger.info("Proxy launched (PID %d). Logs: proxy.log", proxy_proc.pid)

    # ------------------------------------------------------------------
    # Step 3: Launch decoder (before prefiller so it's ready to receive KV)
    # ------------------------------------------------------------------
    logger.info("Step 3/5: Launching decoder on GPU %d, port %d...",
                args.decoder_gpu, args.decoder_port)

    from src.launcher.vllm_launcher import (
        VLLMInstanceConfig, launch_instance, wait_for_server,
    )

    decoder_config = VLLMInstanceConfig(
        role="decoder",
        model=args.model,
        port=args.decoder_port,
        gpu_device=args.decoder_gpu,
        lmcache_config_file=str(PROJECT_ROOT / "config" / "1p1d" / "decoder.yaml"),
    )
    decoder_proc = launch_instance(decoder_config, log_file=str(PROJECT_ROOT / "decoder.log"))
    processes.append(decoder_proc)

    # ------------------------------------------------------------------
    # Step 4: Launch prefiller
    # ------------------------------------------------------------------
    logger.info("Step 4/5: Launching prefiller on GPU %d, port %d...",
                args.prefiller_gpu, args.prefiller_port)

    prefiller_config = VLLMInstanceConfig(
        role="prefiller",
        model=args.model,
        port=args.prefiller_port,
        gpu_device=args.prefiller_gpu,
        lmcache_config_file=str(PROJECT_ROOT / "config" / "1p1d" / "prefiller.yaml"),
    )
    prefiller_proc = launch_instance(prefiller_config, log_file=str(PROJECT_ROOT / "prefiller.log"))
    processes.append(prefiller_proc)

    # ------------------------------------------------------------------
    # Step 5: Wait for all servers
    # ------------------------------------------------------------------
    logger.info("Step 5/5: Waiting for all servers to be ready...")

    if not wait_for_server(args.decoder_port):
        logger.error("Decoder failed to start. See decoder.log for details.")
        cleanup()

    if not wait_for_server(args.prefiller_port):
        logger.error("Prefiller failed to start. See prefiller.log for details.")
        cleanup()

    # Give proxy a moment to initialize
    time.sleep(2)

    logger.info("=" * 60)
    logger.info("All servers are up and ready!")
    logger.info("Proxy endpoint:  http://localhost:%d", args.proxy_port)
    logger.info("")
    logger.info("Send requests to the proxy using the OpenAI-compatible API:")
    logger.info("  curl http://localhost:%d/v1/chat/completions \\", args.proxy_port)
    logger.info('    -H "Content-Type: application/json" \\')
    logger.info('    -d \'{"model": "%s", "messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 50}\'', args.model)
    logger.info("")
    logger.info("Press Ctrl-C to shut down all instances.")
    logger.info("=" * 60)

    # Block until interrupted
    try:
        while True:
            # Check if any process has died unexpectedly
            for proc in processes:
                if proc.poll() is not None:
                    logger.error("Process PID %d exited with code %d.", proc.pid, proc.returncode)
            time.sleep(5)
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
