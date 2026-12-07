"""End-to-end: SGLang Engine on a Pascal GPU vs HF transformers fp32 on CPU.

Usage: python pascal_engine_tiny_test.py MODEL_DIR [--tp N] [--cuda-graph]
"""
import argparse, sys, time, torch

def hf_reference(model_dir, prompts, max_new):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    arch = AutoConfig.from_pretrained(model_dir).architectures[0]
    m = getattr(transformers, arch).from_pretrained(model_dir, dtype=torch.float32).eval()
    tf_top1, greedy = [], []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids
        with torch.no_grad():
            logits = m(ids).logits[0]
            tf_top1.append(logits.argmax(-1)[:-1].tolist())  # prediction for positions 1..n-1
            out = m.generate(ids, max_new_tokens=max_new, do_sample=False)
        greedy.append(out[0, ids.shape[1]:].tolist())
    return tok, tf_top1, greedy

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--cuda-graph", action="store_true"); ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--mem", type=float, default=0.5)
    ap.add_argument("--engine-kw", default="{}", help="extra sgl.Engine kwargs as JSON")
    a = ap.parse_args()
    prompts = ["The capital of France is", "def fibonacci(n):\n    ", "Pascal GPUs have no tensor cores, so",
               "1, 2, 3, 4, 5, 6,", "In a distant galaxy"]
    tok, tf_top1, greedy_ref = hf_reference(a.model, prompts, a.max_new)
    import sglang as sgl
    kw = dict(model_path=a.model, dtype="float16", attention_backend="triton", tp_size=a.tp,
              disable_custom_all_reduce=True, mem_fraction_static=a.mem, sampling_backend="pytorch",
              log_level="warning", max_running_requests=16)
    if not a.cuda_graph: kw["disable_cuda_graph"] = True
    import json; kw.update(json.loads(a.engine_kw))
    t0 = time.time(); eng = sgl.Engine(**kw); print(f"engine up in {time.time()-t0:.1f}s", flush=True)
    sp = {"temperature": 0.0, "max_new_tokens": a.max_new, "ignore_eos": True}
    outs = eng.generate(prompts, sp, return_logprob=True, logprob_start_len=0, top_logprobs_num=1)
    tf_match = tf_tot = gen_match = gen_tot = 0
    for i, o in enumerate(outs):
        itl = o["meta_info"]["input_top_logprobs"]  # per input position (first is None)
        got = [x[0][1] for x in itl[1:]]
        ref = tf_top1[i][: len(got)]
        tf_match += sum(g == r for g, r in zip(got, ref)); tf_tot += len(ref)
        g_ids = o["output_ids"] if "output_ids" in o else tok(o["text"], add_special_tokens=False).input_ids
        # count matching prefix of greedy continuation
        n = 0
        for g, r in zip(g_ids, greedy_ref[i]):
            if g != r: break
            n += 1
        gen_match += n; gen_tot += len(greedy_ref[i])
        print(f"[{i}] tf {sum(g == r for g, r in zip(got, ref))}/{len(ref)}  greedy prefix {n}/{len(greedy_ref[i])}  {o['text'][:60]!r}")
    # concurrency: many requests at once share the batch
    t0 = time.time(); many = eng.generate([prompts[j % len(prompts)] + f" #{j}" for j in range(32)], {"temperature": 0.7, "max_new_tokens": 64})
    dt = time.time() - t0; toks = sum(o["meta_info"]["completion_tokens"] for o in many)
    print(f"32 concurrent: {toks} tokens in {dt:.2f}s = {toks/dt:.0f} tok/s aggregate")
    eng.shutdown()
    print(f"teacher-forced top-1 agreement {tf_match}/{tf_tot}; greedy prefix agreement {gen_match}/{gen_tot}")
    ok = tf_match / tf_tot >= 0.95
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
