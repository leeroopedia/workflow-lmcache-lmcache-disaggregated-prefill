#!/usr/bin/env python3
"""
Send a test request to the disaggregated prefill proxy.

Verifies that the full pipeline (proxy -> prefiller -> NIXL transfer -> decoder)
is working correctly by sending an OpenAI-compatible chat completion request.

Usage:
    python scripts/send_request.py
    python scripts/send_request.py --prompt "Explain quantum computing"
    python scripts/send_request.py --proxy-url http://localhost:9100 --max-tokens 100
    python scripts/send_request.py --help
"""

import argparse
import json
import logging
import sys
import urllib.request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--proxy-url", type=str, default="http://localhost:9100",
                        help="Proxy server URL")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
                        help="Model name to include in request")
    parser.add_argument("--prompt", type=str, default="What is disaggregated prefill in LLM serving?",
                        help="Prompt text to send")
    parser.add_argument("--max-tokens", type=int, default=50,
                        help="Maximum tokens to generate")
    parser.add_argument("--endpoint", choices=["chat", "completions"], default="chat",
                        help="API endpoint to use (default: chat)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.endpoint == "chat":
        url = f"{args.proxy_url}/v1/chat/completions"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "stream": False,
        }
    else:
        url = f"{args.proxy_url}/v1/completions"
        payload = {
            "model": args.model,
            "prompt": args.prompt,
            "max_tokens": args.max_tokens,
            "stream": False,
        }

    logger.info("Sending request to %s", url)
    logger.info("Prompt: %s", args.prompt)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            logger.info("Response received successfully!")
            print(json.dumps(body, indent=2))
    except urllib.error.HTTPError as e:
        logger.error("HTTP %d: %s", e.code, e.read().decode("utf-8", errors="replace"))
        sys.exit(1)
    except urllib.error.URLError as e:
        logger.error("Connection failed: %s", e.reason)
        logger.info("Make sure the proxy is running (python scripts/run_1p1d.py)")
        sys.exit(1)


if __name__ == "__main__":
    main()
