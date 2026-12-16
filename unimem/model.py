import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from unimem.modules import AdaptedLinear, CheckpointedLayer, HyperModulator


def positions(mask):
    return (mask.long().cumsum(-1) - 1).clamp(min=0)


class UniMem(nn.Module):
    def __init__(self, cfg, lm):
        super().__init__()
        self.cfg = cfg
        self.lm = lm.requires_grad_(False)
        targets = set(cfg.encoder_targets) | set(cfg.modulator_targets)
        self.sites = []
        shapes = {}
        for index, layer in enumerate(lm.model.layers):
            for name, module in list(layer.named_modules()):
                parent, _, leaf = name.rpartition(".")
                if leaf not in targets or not isinstance(module, nn.Linear):
                    continue
                rank = cfg.encoder_rank if leaf in cfg.encoder_targets else 0
                adapted = AdaptedLinear(module, rank, cfg.encoder_alpha, cfg.encoder_dropout, cfg.modulator_scale)
                layer.get_submodule(parent).register_module(leaf, adapted)
                self.sites.append((index, leaf, adapted))
                if leaf in cfg.modulator_targets:
                    shapes[leaf] = (module.in_features, module.out_features)
            if cfg.gradient_checkpointing:
                adapters = [m for i, _, m in self.sites if i == index]
                lm.model.layers[index] = CheckpointedLayer(layer, adapters)
        hidden = lm.config.hidden_size
        embed_std = lm.get_input_embeddings().weight.float().std().item()
        state_rms = lm.model.norm.weight.float().pow(2).mean().sqrt().item()
        self.latents = nn.Parameter(torch.randn(cfg.latent_len, hidden) * embed_std)
        self.proj = nn.Linear(hidden, hidden)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden) * embed_std / state_rms)
            self.proj.bias.zero_()
        self.modulator = HyperModulator(
            hidden, lm.config.num_hidden_layers, [(t, shapes[t]) for t in cfg.modulator_targets],
            cfg.modulator_rank, cfg.cond_dim, cfg.depth_dim, cfg.type_dim, cfg.head_dim, cfg.modulator_dropout,
        )

    @property
    def dtype(self):
        return self.lm.dtype

    def embed(self, ids):
        return self.lm.get_input_embeddings()(ids)

    def set_encoder(self, active):
        for _, _, module in self.sites:
            module.encoder_active = active and module.rank > 0

    def clear(self):
        for _, _, module in self.sites:
            module.delta = None

    def compress(self, ids, mask):
        k, s = self.cfg.latent_len, self.cfg.softprompt_len
        x = torch.cat([self.embed(ids), self.latents.to(self.dtype).expand(ids.size(0), -1, -1)], dim=1)
        mask = F.pad(mask, (0, k), value=1)
        self.clear()
        self.set_encoder(True)
        h = self.lm.model(inputs_embeds=x, attention_mask=mask, position_ids=positions(mask), use_cache=False)
        self.set_encoder(False)
        latents = h.last_hidden_state[:, -k:].float()
        return self.proj(latents[:, :s]).to(self.dtype), latents[:, s:].mean(dim=1)

    def modulate(self, condition):
        deltas = self.modulator(condition)
        for index, name, module in self.sites:
            if name in deltas:
                a, b = deltas[name]
                module.delta = (a[:, index].to(self.dtype), b[:, index].to(self.dtype))

    def condition(self, ids, mask):
        soft, condition = self.compress(ids, mask)
        self.modulate(condition)
        return soft

    def answer_logprobs(self, prompt_ids, prompt_mask, soft, target_ids):
        batch = prompt_ids.size(0)
        soft = soft.expand(batch, -1, -1)
        x = torch.cat([self.embed(prompt_ids), soft, self.embed(target_ids)], dim=1)
        mask = F.pad(prompt_mask, (0, soft.size(1) + target_ids.size(1)), value=1)
        h = self.lm.model(inputs_embeds=x, attention_mask=mask, position_ids=positions(mask), use_cache=False)
        start = prompt_ids.size(1) + soft.size(1) - 1
        logits = self.lm.lm_head(h.last_hidden_state[:, start: start + target_ids.size(1)]).float()
        return torch.log_softmax(logits, dim=-1).gather(-1, target_ids[..., None]).squeeze(-1)

    def forward(self, memory_ids, memory_mask, prompt_ids, prompt_mask, target_ids):
        soft = self.condition(memory_ids, memory_mask)
        logprobs = self.answer_logprobs(prompt_ids, prompt_mask, soft, target_ids)
        self.clear()
        return logprobs

    @torch.no_grad()
    def generate(self, prompt_ids, prompt_mask, soft, **kwargs):
        batch = prompt_ids.size(0)
        soft = soft.expand(batch, -1, -1)
        x = torch.cat([self.embed(prompt_ids), soft], dim=1)
        mask = F.pad(prompt_mask, (0, soft.size(1)), value=1)
        return self.lm.generate(inputs_embeds=x, attention_mask=mask, **kwargs)

    def trainable_state_dict(self):
        return {k: v.detach().clone() for k, v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def load_trainable(self, state):
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.copy_(state[name])

    def parameter_groups(self, lr, lr_proj):
        proj = [p for n, p in self.named_parameters() if p.requires_grad and n.startswith("proj.")]
        core = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("proj.")]
        return [{"params": core, "lr": lr}, {"params": proj, "lr": lr_proj}]


def build_model(cfg, device, checkpoint=None):
    tokenizer = AutoTokenizer.from_pretrained(cfg.base)
    lm = AutoModelForCausalLM.from_pretrained(cfg.base, dtype=torch.bfloat16).to(device)
    stop = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    lm.generation_config = GenerationConfig(eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
    model = UniMem(cfg, lm).to(device)
    if checkpoint:
        model.load_trainable(torch.load(checkpoint, map_location=device))
    return model, tokenizer
