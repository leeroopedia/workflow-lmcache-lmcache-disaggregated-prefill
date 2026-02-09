#!/usr/bin/env python3
"""
Run the xP-yD (multi-prefiller / multi-decoder) disaggregated prefill workflow.

Extends the 1p1d setup to launch multiple prefiller and decoder instances for
higher throughput. Each instance gets its own GPU and port.

Usage:
    python scripts/run_xpyd.py --num-prefillers 2 --num-decoders 2
    python scripts/run_xpyd.py --help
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
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--num-prefillers", type=int, default=2,
                        help="Number of prefiller instances (default: 2)")
    parser.add_argument("--num-decoders", type=int, default=2,
                        help="Number of decoder instances (default: 2)")
    parser.add_argument("--proxy-port", type=int, default=9100)
    parser.add_argument("--prefiller-base-port", type=int, default=7100,
                        help="Base port for prefillers (incremented per instance)")
    parser.add_argument("--decoder-base-port", type=int, default=7200,
                        help="Base port for decoders (incremented per instance)")
    parser.add_argument("--decoder-init-base-port", type=int, default=7300)
    parser.add_argument("--decoder-alloc-base-port", type=int, default=7400)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--hf-token", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    total_gpus_needed = args.num_prefillers + args.num_decoders
    processes: list[subprocess.Popen] = []

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------
    if not args.skip_validation:
        logger.info("Validating prerequisites (need %d GPUs)...", total_gpus_needed)
        from src.validation.checks import validate_environment
        try:
            validate_environment(min_gpus=total_gpus_needed, hf_token=args.hf_token)
        except (EnvironmentError, ImportError) as e:
            logger.error("Prerequisite check failed: %s", e)
            sys.exit(1)
    else:
        logger.info("Skipping prerequisite validation.")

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
    # Launch proxy
    # ------------------------------------------------------------------
    logger.info("Launching proxy server on port %d...", args.proxy_port)
    proxy_cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "launch_proxy.py"),
        "--host", "localhost",
        "--port", str(args.proxy_port),
        "--prefiller-host", "localhost",
        "--prefiller-port", str(args.prefiller_base_port),
        "--num-prefillers", str(args.num_prefillers),
        "--decoder-host", "localhost",
        "--decoder-port", str(args.decoder_base_port),
        "--decoder-init-port", str(args.decoder_init_base_port),
        "--decoder-alloc-port", str(args.decoder_alloc_base_port),
        "--proxy-host", "localhost",
        "--proxy-port", "7500",
        "--num-decoders", str(args.num_decoders),
    ]
    proxy_log = open(PROJECT_ROOT / "proxy.log", "w")
    proxy_proc = subprocess.Popen(
        proxy_cmd,
        stdout=proxy_log, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    processes.append(proxy_proc)
    logger.info("Proxy launched (PID %d).", proxy_proc.pid)

    from src.launcher.vllm_launcher import (
        VLLMInstanceConfig, launch_instance, wait_for_server,
    )

    # ------------------------------------------------------------------
    # Launch decoders (start before prefillers)
    # ------------------------------------------------------------------
    # GPU assignment: decoders get GPUs 0..(num_decoders-1),
    # prefillers get GPUs num_decoders..(total-1)
    decoder_ports = []
    for i in range(args.num_decoders):
        port = args.decoder_base_port + i
        gpu = i
        decoder_ports.append(port)
        logger.info("Launching decoder %d on GPU %d, port %d...", i + 1, gpu, port)
        cfg = VLLMInstanceConfig(
            role="decoder",
            model=args.model,
            port=port,
            gpu_device=gpu,
            lmcache_config_file=str(PROJECT_ROOT / "config" / "xpyd" / "decoder.yaml"),
        )
        proc = launch_instance(cfg, log_file=str(PROJECT_ROOT / f"decoder{i+1}.log"))
        processes.append(proc)
        if i < args.num_decoders - 1:
            time.sleep(5)  # stagger launches

    # Wait for all decoders
    for port in decoder_ports:
        if not wait_for_server(port):
            logger.error("Decoder on port %d failed to start.", port)
            cleanup()

    # ------------------------------------------------------------------
    # Launch prefillers
    # ------------------------------------------------------------------
    prefiller_ports = []
    for i in range(args.num_prefillers):
        port = args.prefiller_base_port + i
        gpu = args.num_decoders + i
        prefiller_ports.append(port)
        logger.info("Launching prefiller %d on GPU %d, port %d...", i + 1, gpu, port)
        cfg = VLLMInstanceConfig(
            role="prefiller",
            model=args.model,
            port=port,
            gpu_device=gpu,
            lmcache_config_file=str(PROJECT_ROOT / "config" / "xpyd" / "prefiller.yaml"),
        )
        proc = launch_instance(cfg, log_file=str(PROJECT_ROOT / f"prefiller{i+1}.log"))
        processes.append(proc)
        if i < args.num_prefillers - 1:
            time.sleep(5)

    # Wait for all prefillers
    for port in prefiller_ports:
        if not wait_for_server(port):
            logger.error("Prefiller on port %d failed to start.", port)
            cleanup()

    # Give proxy time to connect
    time.sleep(2)

    logger.info("=" * 60)
    logger.info("All %d prefillers and %d decoders are ready!",
                args.num_prefillers, args.num_decoders)
    logger.info("Proxy endpoint: http://localhost:%d", args.proxy_port)
    logger.info("Press Ctrl-C to shut down.")
    logger.info("=" * 60)

    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
