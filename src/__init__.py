"""
LMCache Disaggregated Prefill Workflow

Separates the prefill and decode phases of LLM inference across dedicated
GPU pools using NIXL for high-performance KV cache transfer.
"""
