"""My own OPT decode step: one token at a time, a static KV cache using my v2_orig linears"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench_model import load_quantized, swap_layers, MyQ3LinearV2Orig, MODEL_DIR, TOKENS
from bench_model import MyQ4LinearV2Orig, MODEL_DIR4, QuantConfig, load_quantized_opt_model, OPTModelAdapter
import argparse, os


class Engine:
    def __init__(self, model, max_len=2048):
        dec = model.model.decoder
        self.H = model.config.num_attention_heads  
        self.HD = model.config.hidden_size // self.H 
        self.scaling = self.HD ** -0.5
        self.emb = dec.embed_tokens.weight     
        self.pemb = dec.embed_positions.weight 
        self.head = model.lm_head.weight       
        self.layers = dec.layers               
        self.ln_f = dec.final_layer_norm
        self.kc = torch.zeros(len(self.layers), self.H, max_len, self.HD, dtype=torch.half, device="cuda")
        self.vc = torch.zeros_like(self.kc)    

    def step(self, tok, pos):
        """tok: token id, pos: its position. Returns the logits (V,) for the next token."""
        h = self.emb[tok] + self.pemb[pos + 2] # (D,)
        for i, L in enumerate(self.layers):
            a = L.self_attn
            # attention block
            y = L.self_attn_layer_norm(h)
            q = a.q_proj(y) * self.scaling
            self.kc[i, :, pos] = a.k_proj(y).view(self.H, self.HD) # write this token's k and v into the cache
            self.vc[i, :, pos] = a.v_proj(y).view(self.H, self.HD)
            K, V = self.kc[i, :, :pos + 1], self.vc[i, :, :pos + 1] # (H, pos+1, HD): every token so far
            s = (K @ q.view(self.H, self.HD, 1)).squeeze(-1) # (H, pos+1) scores
            p = torch.softmax(s.float(), dim=-1).half()
            a.out_proj((p.unsqueeze(1) @ V).reshape(-1), out=h, residual=True)
            # MLP block
            y = L.final_layer_norm(h)
            L.fc2(L.fc1(y, relu=True), out=h, residual=True) 
        return self.head @ self.ln_f(h) # (V,) logits
    

@torch.no_grad()
def compare(model, ids, make_engine):
    """Run HF then my engine (without holding both KV caches at once): same top-1 token, same perplexity?"""
    past, top1_hf, nll_hf = None, [], []
    for i in range(len(ids)):
        out = model(ids[None, i:i + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        l_hf = out.logits[0, -1]
        top1_hf.append(l_hf.argmax().item())
        if i + 1 < len(ids):
            nll_hf.append(F.cross_entropy(l_hf.float(), ids[i + 1]).item())
    del past, out, l_hf
    torch.cuda.empty_cache()

    engine = make_engine()
    agree, nll_me = 0, []
    for i in range(len(ids)):
        l_me = engine.step(ids[i], i)
        agree += int(l_me.argmax().item() == top1_hf[i])
        if i + 1 < len(ids):
            nll_me.append(F.cross_entropy(l_me.float(), ids[i + 1]).item())
    print(f"top-1 agree {agree}/{len(ids)}, ppl HF {np.exp(np.mean(nll_hf)):.3f}, mine {np.exp(np.mean(nll_me)):.3f}")
    return engine


@torch.no_grad()
def time_engine(engine, ids):
    times = []
    for i in range(len(ids)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.step(ids[i], i)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return 1e3 * np.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=3, choices=[3, 4])
    parser.add_argument("--model", default="facebook/opt-6.7b", help="HF name of the model in --ckpt")
    parser.add_argument("--ckpt", default=None, help="a run folder of this repo (model.pt), any size, 3 or 4 bits; "
                                                     "default: the 6.7B checkpoints in bench_model.py")
    args = parser.parse_args()

    ids = torch.load(TOKENS, weights_only=True)[0, :128].cuda()    # (128,) token ids
    if args.ckpt is not None:   # this repo's checkpoint of any model, on my v2_orig linears of the same bit width
        model = load_quantized_opt_model(args.model, OPTModelAdapter(), os.path.join(args.ckpt, "model.pt"),
                                         QuantConfig(bits=args.bits)).eval()
        swap_layers(model, MyQ4LinearV2Orig if args.bits == 4 else MyQ3LinearV2Orig)
        model.to("cuda")
    elif args.bits == 4:   # this repo's own 4-bit checkpoint, on my 4-bit v2_orig linears
        model = load_quantized_opt_model("facebook/opt-6.7b", OPTModelAdapter(), os.path.join(MODEL_DIR4, "model.pt"),
                                         QuantConfig(bits=4)).eval()
        swap_layers(model, MyQ4LinearV2Orig)
        model.to("cuda")
    else:
        model = load_quantized(MODEL_DIR, "cuda")
        swap_layers(model, MyQ3LinearV2Orig)
    torch.cuda.empty_cache()
    engine = compare(model, ids, lambda: Engine(model, max_len=len(ids)))
    time_engine(engine, ids[:8])                                    # warm-up
    for r in range(5):
        print(f"round {r + 1}: {time_engine(engine, ids):.2f} ms/token")


if __name__ == "__main__":
    main()