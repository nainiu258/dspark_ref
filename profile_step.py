"""Capture one full-batch decode step with torch.profiler -> Chrome trace.

The trace contains CPU + CUDA activities of a single GPUModelRunner.execute_model
call: target verify forward, DSpark draft forward + Markov/confidence heads,
sampling, and adaptive-verification admission.
"""

import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

TARGET = "/data/hf_models/Qwen3-8B"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/short_prompts.jsonl"
OUT = "/data/workspace/chenpengfei/dspark_longbench/trace_decode_step_256.json"
META = "/data/workspace/chenpengfei/dspark_longbench/trace_decode_step_256.meta.json"

DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"

STATE = {"steps": 0, "done": False, "meta": None}
LITE = False


def _install_step_profiler() -> None:
    orig = GPUModelRunner.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        STATE["steps"] += 1
        n_req = len(scheduler_output.num_scheduled_tokens)
        max_tok = max(scheduler_output.num_scheduled_tokens.values(), default=0)
        total = scheduler_output.total_num_scheduled_tokens
        n_spec = len(scheduler_output.scheduled_spec_decode_tokens)
        is_full_decode = (
            n_req >= 200 and max_tok <= 8 and total >= 1500 and n_spec >= 200
        )
        if STATE["done"] or not is_full_decode:
            return orig(self, scheduler_output, *args, **kwargs)

        STATE["done"] = True
        STATE["meta"] = {
            "engine_step": STATE["steps"],
            "num_reqs": n_req,
            "total_scheduled_tokens": total,
            "max_tokens_per_req": max_tok,
            "num_reqs_with_spec_tokens": n_spec,
        }
        print(f"profiling step: {STATE['meta']} lite={LITE}", flush=True)
        activities = [torch.profiler.ProfilerActivity.CUDA]
        if not LITE:
            activities.insert(0, torch.profiler.ProfilerActivity.CPU)
        with torch.profiler.profile(
            activities=activities,
            record_shapes=False,
            with_stack=not LITE,
            profile_memory=False,
        ) as prof:
            with torch.profiler.record_function(
                f"decode_step reqs={n_req} tokens={total}"
            ):
                out = orig(self, scheduler_output, *args, **kwargs)
            torch.cuda.synchronize()
        prof.export_chrome_trace(OUT)
        print(f"wrote {OUT}", flush=True)
        return out

    GPUModelRunner.execute_model = execute_model


def main():
    global LITE, OUT, META
    ap = argparse.ArgumentParser()
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--meta", default=META)
    args = ap.parse_args()
    LITE = args.lite
    OUT = args.out
    META = args.meta
    rows = [json.loads(line) for line in open(PROMPTS)]
    reqs = [
        {"prompt_token_ids": rows[i % len(rows)]["prompt_token_ids"]}
        for i in range(256)
    ]
    llm = LLM(
        model=TARGET,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
        gpu_memory_utilization=0.9,
        kv_cache_dtype="fp8",
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "model": DRAFT,
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enable_adaptive_verification": True,
        },
    )
    _install_step_profiler()
    sp = SamplingParams(temperature=0.0, max_tokens=200, ignore_eos=True)
    llm.generate(reqs, sp, use_tqdm=False)
    if STATE["meta"] is not None:
        with open(META, "w") as f:
            json.dump(STATE["meta"], f, indent=2)
        print("meta:", STATE["meta"])
        print("trace size MB:", round(os.path.getsize(OUT) / 1e6, 1))
    else:
        print("ERROR: no matching decode step was profiled")


if __name__ == "__main__":
    main()
