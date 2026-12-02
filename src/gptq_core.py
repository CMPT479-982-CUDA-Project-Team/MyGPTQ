# Ported from Ahmed's code: gptq repo, branch experiment_0, commit 8bbfd46,
# "simplified benchmarking/run_gptq_c4.py" (quantizer + GPTQ sections; the sequential driver and
# CLI are replaced by quant_common.quantize_model and the MyGPTQ entry points).
"""GPTQ (Frantar et al., 2022) following the reference implementation:
  - per-output-channel asymmetric min-max quantizer
  - Hessian H = 2/n * sum X X^T from the calibration activations of each Linear
  - dampening 1% of mean(diag(H)), Cholesky of H^-1, lazy batch updates (block 128)
"""
import torch
import torch.nn as nn

from profiler import get_profiler  # MyGPTQ


# --------------------------------------------------------------------------- quantizer
def quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


class Quantizer:
    """Min-max uniform quantizer with one (scale, zero) per output row."""

    def __init__(self, bits, sym=False):
        self.maxq = 2 ** bits - 1
        self.sym = sym

    def find_params(self, w):
        # w: (rows, cols) -> scale/zero: (rows, 1)
        zeros = torch.zeros(w.shape[0], device=w.device)
        xmin = torch.minimum(w.min(1)[0], zeros)
        xmax = torch.maximum(w.max(1)[0], zeros)
        if self.sym:
            xmax = torch.maximum(xmin.abs(), xmax)
            xmin = torch.where(xmin < 0, -xmax, xmin)
        both_zero = (xmin == 0) & (xmax == 0)
        xmin[both_zero], xmax[both_zero] = -1, 1
        self.scale = ((xmax - xmin) / self.maxq).unsqueeze(1)
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale.squeeze(1)).unsqueeze(1)


# --------------------------------------------------------------------------- GPTQ
# MyGPTQ: replaces `H = cholesky(H); H = cholesky_inverse(H); Hinv = cholesky(H, upper=True)`.
def cholesky_inverse_upper(H):
    """Upper Cholesky factor of H^-1 (U with U^T U = H^-1), without forming H^-1. Overwrites H.

    torch.cholesky_inverse needs 3 extra H-sized buffers (9 GiB for the 28672 x 28672 fc2 Hessian of OPT-30B);
    this needs at most 1. With J = the row/column reversal and J H J = L L^T (Cholesky):
    H = R R^T where R = J L J is upper triangular, so H^-1 = R^-T R^-1 and U = R^-1 (upper, positive diagonal).
    """
    H.copy_(H.flip(0, 1))                 # J H J
    torch.linalg.cholesky(H, out=H)       # L (lower)
    H.copy_(H.flip(0, 1))                 # R = J L J (upper), H = R R^T
    Hinv = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
    torch.linalg.solve_triangular(H, Hinv, upper=True, out=Hinv)  # R^-1, computed in place
    return Hinv


class GPTQ:
    def __init__(self, layer: nn.Linear):
        assert isinstance(layer, nn.Linear),  "GPTQ only supports nn.Linear layers" 
        self.layer = layer
        self.rows, self.cols = layer.weight.shape
        self.H = torch.zeros((self.cols, self.cols), device=layer.weight.device)
        self.nsamples = 0

    def add_batch(self, inp):
        # inp: (batch, seq, cols) -> running mean of 2 X X^T over samples
        n = inp.shape[0] if inp.dim() == 3 else 1
        # original code (slower):
        # inp = inp.reshape(-1, inp.shape[-1]).t().float()
        # self.H *= self.nsamples / (self.nsamples + n)
        # self.nsamples += n
        # self.H += inp @ inp.t() * (2 / self.nsamples)
        # MyGPTQ: was `.t().float()`, then `H *= ...` and `H += inp @ inp.t() * (2 / nsamples)`. For fp16/bf16 input,
        # one addmm on the tensor cores with fp32 output does the rescale, matmul and accumulation (~3.7x faster for
        # 8192 columns). fp16 -> fp32 conversion is exact and the products fit in fp32, so only the summation differs.
        inp = inp.reshape(-1, inp.shape[-1])
        beta = self.nsamples / (self.nsamples + n)
        self.nsamples += n
        alpha = 2 / self.nsamples
        if inp.dtype in (torch.float16, torch.bfloat16):
            torch.addmm(self.H, inp.t(), inp, beta=beta, alpha=alpha, out_dtype=torch.float32, out=self.H)
        else:
            inp = inp.float()
            self.H.addmm_(inp.t(), inp, beta=beta, alpha=alpha)

    def quantize(self, quantizer, blocksize=128, percdamp=0.01, groupsize=-1, act_order=False):
        prof = get_profiler()  # MyGPTQ
        prof.begin_event("hessian_prep")  # MyGPTQ
        W = self.layer.weight.data.clone().float()
        H = self.H
        del self.H #ate2 why this delete is done?

        # MyGPTQ: keep each (scale, zero) found, in column order (permuted order under act_order),
        # so the caller can build a QuantizedWeight. One entry without groups, one per group with.
        self.group_params = []

        if groupsize == -1:
            quantizer.find_params(W)
            self.group_params.append((quantizer.scale, quantizer.zero))  # MyGPTQ

        # ate2 what is the notion of this dead? and this modification?
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if act_order:
            perm = torch.argsort(torch.diag(H), descending=True)
            W, H = W[:, perm], H[perm][:, perm]
        self.perm = perm if act_order else None  # MyGPTQ: needed to map groups back to columns

        idx = torch.arange(self.cols, device=W.device)
        H[idx, idx] += percdamp * torch.mean(torch.diag(H))
        prof.end_event("hessian_prep")  # MyGPTQ
        prof.begin_event("cholesky_inv")  # MyGPTQ
        Hinv = cholesky_inverse_upper(H)  # MyGPTQ: was cholesky -> cholesky_inverse -> cholesky(upper=True)
        del H  # MyGPTQ: H now holds garbage; free it before the loop (3 GiB for the OPT-30B fc2)
        prof.end_event("cholesky_inv")  # MyGPTQ

        prof.begin_event("gptq_loop")  # MyGPTQ
        Q = torch.zeros_like(W)
        # MyGPTQ: accumulate on the GPU and call .item() once at the end; the original per-column
        # `loss += (...).sum().item() / 2` forced a GPU sync per column, inflating quantization time.
        loss = torch.zeros((), device=W.device)
        for i1 in range(0, self.cols, blocksize):
            i2 = min(i1 + blocksize, self.cols)
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(i2 - i1):
                w = W1[:, i]
                d = Hinv1[i, i]
                if groupsize != -1 and (i1 + i) % groupsize == 0:
                    quantizer.find_params(W[:, i1 + i : i1 + i + groupsize])
                    self.group_params.append((quantizer.scale, quantizer.zero))  # MyGPTQ
                q = quantize(w.unsqueeze(1), quantizer.scale, quantizer.zero,
                             quantizer.maxq).flatten()
                Q1[:, i] = q
                err = (w - q) / d
                loss += (err ** 2).sum() / 2  # MyGPTQ: was (err ** 2).sum().item() / 2
                # compensation of the error 
                W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
            # Lazy batch update
            Q[:, i1:i2] = Q1
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]   # lazy batch update of remaining columns
        prof.end_event("gptq_loop")  # MyGPTQ

        if act_order:
            Q = Q[:, torch.argsort(perm)]
        self.Q = Q  # MyGPTQ: fp32 result (original column order), used to recover the integer codes
        self.layer.weight.data = Q.to(self.layer.weight.dtype)
        return loss.item()  # MyGPTQ: was `return loss` (already a Python float)


