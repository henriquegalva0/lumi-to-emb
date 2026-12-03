"""Embedder sobre o backbone NemotronH do Lumi-4B (seção 1.1 do plano).

e(x) = H_T^(L) / ||H_T^(L)||  com T = posição do token EOS (trilho C), ou média dos
estados válidos (trilho B). O EOS é anexado pelo pós-processador do tokenizer, então
o mesmo formato vale no treino, na avaliação, no Transformers e no Sentence-Transformers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .bidir import apply_direction, build_masks
from .kernels import ensure_hub_kernels

log = logging.getLogger("lumi_embed.model")

SPEC_FILE = "lumi_embed.json"
DEFAULT_TEMPLATE = "Instruct: {instruction}\nQuery: {query}"
# Pooling por blocos, para textos longos (estudo de pooling, DECISIONS.md). Textos de até chunk_tokens tokens
# (com o EOS) dão exatamente o embedding do EOS.
# - chunk: cada bloco de chunk_tokens é embutido sozinho (com EOS); média dos blocos, pesada pelo tamanho.
# - multi_eos: uma passada só, com um EOS depois de cada bloco; média dos estados nesses EOS. Num modelo
#   causal, o estado no EOS do bloco i é o embedding do texto até ali (prefixo).
SEGMENTED_POOLING = ("chunk", "multi_eos")


@dataclass
class EmbedSpec:
    direction: str = "C"          # C | Ba | Bf
    pooling: str = "eos"          # eos | mean | chunk | multi_eos (os dois últimos só na inferência, encode)
    chunk_tokens: int = 512       # chunk / multi_eos: tamanho de cada bloco, com o EOS
    eos_token: str = "</s>"
    pad_token: str = "<unk>"
    normalize: bool = True
    max_length: int = 512
    instruction_template: str = DEFAULT_TEMPLATE
    echo: bool = False            # repete o texto (echo embeddings, R0e / A7)
    use_instructions: bool = True  # False = ablação A8 (sem instrução na query)
    mrl_dims: list[int] = field(default_factory=list)  # dimensões Matryoshka treinadas (A12)

    @classmethod
    def from_dict(cls, d: dict | None) -> "EmbedSpec":
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


def prepare_tokenizer(tok, spec: EmbedSpec):
    """Anexa o EOS em todo texto (pós-processador), padding à direita e token de padding."""
    from tokenizers.processors import TemplateProcessing

    eos_id = tok.convert_tokens_to_ids(spec.eos_token)
    if eos_id is None or eos_id == tok.unk_token_id and spec.eos_token != tok.unk_token:
        raise ValueError(f"token EOS {spec.eos_token!r} não existe no vocabulário")
    tok.backend_tokenizer.post_processor = TemplateProcessing(
        single=f"$A {spec.eos_token}",
        pair=f"$A {spec.eos_token} $B {spec.eos_token}",
        special_tokens=[(spec.eos_token, eos_id)],
    )
    if tok.pad_token is None:
        tok.pad_token = spec.pad_token
    tok.padding_side = "right"
    tok.truncation_side = "right"
    return tok


def format_query(query: str, instruction: str | None, spec: EmbedSpec) -> str:
    if not instruction or not spec.use_instructions:
        return query
    return spec.instruction_template.format(instruction=instruction, query=query)


def apply_echo(text: str) -> str:
    return f"{text}\n{text}"


class LumiEmbedder(nn.Module):
    def __init__(self, backbone: nn.Module, tokenizer, spec: EmbedSpec):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.spec = spec
        self.kernel_info: dict | None = None  # resultado de ensure_hub_kernels (metadados)
        apply_direction(self.backbone, spec.direction)

    # ------------------------------------------------------------------ carga
    @classmethod
    def from_pretrained(
        cls,
        path_or_id: str,
        *,
        revision: str | None = None,
        spec: EmbedSpec | dict | None = None,
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        use_hub_kernels: bool = True,
        device: str | torch.device | None = None,
    ) -> "LumiEmbedder":
        from transformers import AutoModel, AutoTokenizer

        saved_spec = None
        local = Path(path_or_id)
        if (local / SPEC_FILE).exists():
            saved_spec = json.loads((local / SPEC_FILE).read_text())
        if isinstance(spec, dict) or spec is None:
            spec = EmbedSpec.from_dict({**(saved_spec or {}), **(spec or {})})
        backbone = AutoModel.from_pretrained(path_or_id, revision=revision, dtype=dtype,
                                             attn_implementation=attn_implementation)
        if device is not None:
            backbone.to(device)
        # Kernels do Hub só depois de o modelo estar no dispositivo final, com verificação explícita
        # (ver modeling/kernels.py): sem eles, falha em vez de cair em silêncio no PyTorch puro.
        kernel_info = None
        if use_hub_kernels and next(backbone.parameters()).device.type == "cuda":
            kernel_info = ensure_hub_kernels(backbone)
        tok = AutoTokenizer.from_pretrained(path_or_id, revision=revision)
        prepare_tokenizer(tok, spec)
        model = cls(backbone, tok, spec)
        model.kernel_info = kernel_info
        return model

    # ------------------------------------------------------------------ propriedades
    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def hidden_size(self) -> int:
        return self.backbone.config.hidden_size

    # ------------------------------------------------------------------ forward
    def tokenize(self, texts: list[str], max_length: int | None = None) -> dict:
        if self.spec.echo:
            texts = [apply_echo(t) for t in texts]
        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length or self.spec.max_length,
            return_tensors="pt",
            add_special_tokens=True,
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    def hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kw):
        # use_cache=False: o config do Lumi liga o cache (geração); num embedder ele só gasta memória
        # e, no trilho Bf, um cache presente desligaria a varredura reversa.
        kw.setdefault("use_cache", False)
        if self.spec.direction == "C":
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kw)
        embeds = self.backbone.get_input_embeddings()(input_ids)
        masks = build_masks(self.backbone, embeds, attention_mask)
        return self.backbone(inputs_embeds=embeds, attention_mask=masks, **kw)

    def pool(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        segmented = self.spec.pooling in SEGMENTED_POOLING
        if segmented and h.shape[1] > self.spec.chunk_tokens:
            raise ValueError(f"pooling {self.spec.pooling} só existe na inferência (encode): sequência de "
                             f"{h.shape[1]} tokens no forward")
        if self.spec.pooling == "eos" or segmented:  # um bloco só: igual ao EOS
            last = attention_mask.to(torch.long).sum(dim=1) - 1  # padding à direita
            return h[torch.arange(h.shape[0], device=h.device), last]
        if self.spec.pooling == "mean":
            m = attention_mask.to(h.dtype).unsqueeze(-1)
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        raise ValueError(f"pooling desconhecido: {self.spec.pooling}")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.hidden_states(input_ids, attention_mask)
        e = self.pool(out.last_hidden_state, attention_mask).float()
        return F.normalize(e, dim=-1) if self.spec.normalize else e

    # ------------------------------------------------------------------ inferência
    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        *,
        instruction: str | None = None,
        batch_size: int = 32,
        max_length: int | None = None,
        dim: int | None = None,
        show_progress: bool = False,
    ) -> torch.Tensor:
        """Embeddings (float32, CPU) na ordem de entrada. Ordena por tamanho para reduzir padding."""
        was_training = self.training
        self.eval()
        inputs = [format_query(t, instruction, self.spec) for t in texts]
        if self.spec.pooling in SEGMENTED_POOLING:
            out = self._encode_segmented(inputs, batch_size, max_length or self.spec.max_length)
            if dim is not None:
                out = F.normalize(out[:, :dim], dim=-1)
            if was_training:
                self.train()
            return out
        order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
        out = torch.empty((len(inputs), self.hidden_size), dtype=torch.float32)
        rng = range(0, len(order), batch_size)
        if show_progress:
            from tqdm import tqdm

            rng = tqdm(rng, desc="encode", unit="lote")
        dev = self.device
        for b0 in rng:
            idx = order[b0 : b0 + batch_size]
            enc = self.tokenize([inputs[i] for i in idx], max_length)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                e = self(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
            out[idx] = e.float().cpu()
        if dim is not None:
            out = F.normalize(out[:, :dim], dim=-1)
        if was_training:
            self.train()
        return out

    def _segments(self, ids: list[int]) -> list[list[int]]:
        """Blocos de até chunk_tokens tokens do texto já tokenizado (que termina no EOS), cada um com o EOS."""
        eos, n = ids[-1], self.spec.chunk_tokens - 1
        body = ids[:-1]
        return [body[i:i + n] + [eos] for i in range(0, max(len(body), 1), n)]

    @torch.no_grad()
    def _encode_segmented(self, inputs: list[str], batch_size: int, max_length: int) -> torch.Tensor:
        """chunk / multi_eos. O texto é cortado em max_length tokens, como no EOS; no multi_eos, os EOS do meio
        vêm a mais (até max_length / chunk_tokens tokens). Lotes com no máximo batch_size × (texto mais longo)
        tokens, o pico do EOS com os mesmos textos. Contar com max_length estourava: com o max_length de 8192
        do C3-long, o dev curto (batch_size 64) juntava até ~524 mil tokens num forward, e o kernel do Mamba
        falhava com acesso ilegal à memória."""
        texts = [apply_echo(t) for t in inputs] if self.spec.echo else inputs
        ids = self.tokenizer(list(texts), truncation=True, max_length=max_length,
                             add_special_tokens=True)["input_ids"]
        seqs, marks, owner, weight = [], [], [], []   # sequência, posições de pooling, texto, peso
        for i, x in enumerate(ids):
            segs = self._segments(x)
            if self.spec.pooling == "chunk":
                for s in segs:
                    seqs.append(s)
                    marks.append([len(s) - 1])
                    owner.append(i)
                    weight.append(float(len(s)))
            else:
                seq, pos = [], []
                for s in segs:
                    seq += s
                    pos.append(len(seq) - 1)
                seqs.append(seq)
                marks.append(pos)
                owner.append(i)
                weight.append(1.0)
        out = torch.zeros((len(inputs), self.hidden_size), dtype=torch.float32)
        budget = batch_size * max((len(x) for x in ids), default=1)
        pad, dev = self.tokenizer.pad_token_id, self.device
        order = sorted(range(len(seqs)), key=lambda j: -len(seqs[j]))
        b0 = 0
        while b0 < len(order):
            idx = order[b0:b0 + max(1, budget // len(seqs[order[b0]]))]
            b0 += len(idx)
            width = len(seqs[idx[0]])
            input_ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, j in enumerate(idx):
                input_ids[r, :len(seqs[j])] = torch.tensor(seqs[j])
                mask[r, :len(seqs[j])] = 1
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h = self.hidden_states(input_ids.to(dev), mask.to(dev)).last_hidden_state
            for r, j in enumerate(idx):
                e = F.normalize(h[r, marks[j]].float(), dim=-1).mean(0)   # média dos EOS da sequência
                out[owner[j]] += weight[j] * F.normalize(e, dim=-1).cpu()
        return F.normalize(out, dim=-1) if self.spec.normalize else out
