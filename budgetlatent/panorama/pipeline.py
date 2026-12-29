"""From a prompt to a panorama: loads the weights once and keeps them on the GPU."""
import gc
import os

import torch

from ..encoders.text import MAX_LENGTH, Qwen3Text, wrap
from ..encoders.vae import Flux2VAE
from .iris360 import decode_panorama, prompt_template
from .model import BudgetLatentIris360
from .sampling import sample

WEIGHTS = "BudgetAny/BudgetLatent-Iris-360-dev"         # the transformer
BASE = "speridlabs/iris-360"                            # the text encoder and the image decoder, unchanged
BASE_FILES = ["text_encoder/*", "tokenizer/*", "vae/*", "LICENSE.md", "LICENSE-FLUX.md"]


def fetch(weights=WEIGHTS, base=BASE):
    """Local paths of both repositories, downloaded if needed (18 GB and 17 GB). A local file or folder is used as it is."""
    from huggingface_hub import hf_hub_download, snapshot_download
    if not os.path.exists(weights):
        hf_hub_download(weights, "config.json")
        weights = hf_hub_download(weights, "budgetlatent.safetensors")
    elif os.path.isdir(weights):
        weights = os.path.join(weights, "budgetlatent.safetensors")
    return weights, base if os.path.isdir(base) else snapshot_download(base, allow_patterns=BASE_FILES)


class PanoramaPipeline:
    def __init__(self, model, vae, text_encoder):
        self.model, self.vae, self.text_encoder = model, vae, text_encoder

    @classmethod
    def from_pretrained(cls, weights=WEIGHTS, base=BASE, device="cuda", compile=False):
        """compile: the first panorama takes a few minutes longer, all others are faster."""
        weights, base = fetch(weights, base)
        text_encoder = Qwen3Text(base, device)
        model = BudgetLatentIris360.load(weights, device)
        vae = Flux2VAE(base, device).optimize(channels_last=False, compile_decoder=False).bf16_preview(compile=compile)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        if compile:
            from ..inference.fast import compile_blocks
            compile_blocks(model)
            model.pyramid.compile()
            vae.optimize(channels_last=False, compile_decoder=True)
        return cls(model, vae, text_encoder)

    @torch.inference_mode()
    def encode(self, prompt, people=False):
        """The text states of a prompt, as the transformer reads them."""
        prompt = prompt_template(prompt, people)
        length = len(self.text_encoder.tokenizer(wrap(prompt), add_special_tokens=False)["input_ids"])
        if length > MAX_LENGTH:
            raise ValueError(f"the prompt is too long: {length} tokens with the template, at most {MAX_LENGTH}")
        device = self.text_encoder.device
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            return self.model.project_text(self.text_encoder([prompt]))

    def free_text_encoder(self):
        """Its 11 GiB back, once all prompts are encoded."""
        self.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    def __call__(self, prompt, budget=1.0, seed=0, people=False, progress=None):
        """prompt: a text, or what `encode` made of it. budget: the share of tokens, 0.1 to 1. Returns a PIL image."""
        if not 0.1 <= budget <= 1:
            raise ValueError(f"budget must be between 0.1 and 1, not {budget}")
        text = self.encode(prompt, people) if isinstance(prompt, str) else prompt
        latents, self.layout = sample(self.model, self.vae, text, budget, seed, progress)
        return to_image(decode_panorama(self.vae, latents))


def to_image(x):
    from PIL import Image
    return Image.fromarray(((x[0].float() + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())
