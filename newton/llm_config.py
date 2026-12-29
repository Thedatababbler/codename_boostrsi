"""Model and sampling for NewtonBench (user 2026-12-29: Qwen3.5-27B with SGLang; no gpt-oss, no vLLM).

Sampling = the model card's recommendation for thinking mode, general tasks: temperature 1.0, top_p 0.95, top_k 20,
min_p 0.0, presence_penalty 1.5, repetition_penalty 1.0. max_tokens 32768 per call. Thinking mode on (default).
"""
MODEL = "qwen3.5-27b"
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            "repetition_penalty": 1.0, "max_tokens": 32768}


def make_llm(bases, log_path=None):
    from feng.sa.llm import ToolLLM
    return ToolLLM(bases, log_path=log_path, model=MODEL, sampling=SAMPLING, reasoning_effort_ok=False)
