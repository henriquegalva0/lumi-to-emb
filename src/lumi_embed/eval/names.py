"""Nomes dos modelos no cache do mteb (sem dependências pesadas)."""

import re

MODEL_PREFIX = "lumi-embed"
# Variante de pooling só na inferência: os pesos de um checkpoint com outro pooling (estudo de pooling,
# DECISIONS.md). "C3-long@chunk" = C3-long com pooling chunk; "C3-long@chunk1024" fixa o tamanho do bloco.
VARIANT = re.compile(r"^(?P<base>.+)@(?P<pooling>eos|mean|chunk|multi_eos)(?P<tokens>\d+)?$")


def model_name(ckpt_id: str) -> str:
    return f"{MODEL_PREFIX}/{ckpt_id}"


def split_variant(ckpt_id: str) -> tuple[str, dict]:
    """(checkpoint dos pesos, mudanças no EmbedSpec). Sem variante: (ckpt_id, {})."""
    m = VARIANT.match(ckpt_id)
    if not m:
        return ckpt_id, {}
    spec = {"pooling": m["pooling"]}
    if m["tokens"]:
        spec["chunk_tokens"] = int(m["tokens"])
    return m["base"], spec
