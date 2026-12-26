"""Optional host staging during setup only, before the first inference."""
import torch

from . import qwen
from .plan11 import _Plan


@torch.inference_mode()
def load_staged(args):
    """Convert a private checkpoint with the unused input embedding on the CPU.

    Frees ~1 GiB on the GPU during head conversion. This still requires room
    for the initial full model. The inference path is the normal single plan.
    """
    model, tokenizer, device, meta, hf = qwen.load_model(args)
    embedding = model.model.embed_tokens
    if (embedding.weight.shape != (152064, 3584) or not embedding.weight.is_cuda
            or embedding.weight.dtype != torch.bfloat16
            or embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()
            or model.config.tie_word_embeddings):
        raise ValueError("expected the untied BF16 Qwen2.5-7B embedding")
    target = embedding.weight.device
    host = embedding.weight.detach().cpu()
    embedding.weight = torch.nn.Parameter(host, requires_grad=False)
    plan = _Plan(model, "single", long_gate=True, long_down=True, check_weights=True)
    restored = host.to(target)
    # Compare small slices so verification does not need a second full buffer.
    for block in range(0, host.size(0), 1024):
        rows = slice(block, block + 1024)
        if not torch.equal(restored[rows].cpu().view(torch.int16), host[rows].view(torch.int16)):
            raise RuntimeError("embedding changed during host staging")
    embedding.weight = torch.nn.Parameter(restored, requires_grad=False)
    plan.params = tuple(model.parameters())
    return plan, tokenizer, device, meta, hf
