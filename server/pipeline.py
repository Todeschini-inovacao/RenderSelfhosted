"""Interface comum dos pipelines de geração e seleção por configuração."""

import math
from typing import Protocol

from PIL import Image

from server.config import Settings


class Pipeline(Protocol):
    name: str
    precision: str
    vram_gb: float | None

    def load(self) -> None:
        """Carrega pesos. Pode demorar minutos; roda fora do event loop."""

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        scene_type: str,
        seed: int | None = None,
        negative_prompt: str = ' ',
        reference_images: list[Image.Image] | None = None,
    ) -> Image.Image:
        """Gera o render. Bloqueante; roda fora do event loop."""


# Teto de tokens do prompt no Qwen-Image-Edit. O transformer tem 4096 posições de RoPE e o
# texto começa depois da metade do lado maior do latente (até 48 com MAX_SIDE=1536); dentro
# da sequência de texto também entram os ~200 tokens de cada imagem de condição (384x384) e o
# template. Acima de ~3800 o render quebra ("size of tensor a (N) must match ... (4055)").
MAX_PROMPT_TOKENS = 3500
TOKENS_PER_REF_IMAGE = 250


def prompt_token_budget(num_references: int) -> int:
    """Teto de tokens de texto descontando o espaço das imagens extras de referência."""
    return max(500, MAX_PROMPT_TOKENS - num_references * TOKENS_PER_REF_IMAGE)


def target_dimensions(size: tuple[int, int], target_area: int = 1024 * 1024) -> tuple[int, int]:
    """Calcula ~1 MP na proporção da imagem principal, arredondado para múltiplo de 32.

    Necessário quando há imagens de referência: versões do QwenImageEditPlusPipeline no
    diffusers usam `image[-1].size` como padrão, o que distorceria a cena se a última
    referência tiver proporção diferente (ex.: amostra quadrada de cor/acabamento).
    """
    ratio = size[0] / size[1]
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)


def truncate_prompt(tokenizer, prompt: str, max_tokens: int = MAX_PROMPT_TOKENS) -> tuple[str, int]:
    """Corta o prompt em max_tokens tokens. Devolve (prompt, nº de tokens original)."""
    ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    if len(ids) <= max_tokens:
        return prompt, len(ids)
    return tokenizer.decode(ids[:max_tokens]), len(ids)


def build_pipeline(settings: Settings) -> Pipeline:
    if settings.MOCK:
        from server.mock_pipeline import MockPipeline

        return MockPipeline(delay_s=settings.MOCK_DELAY_S)

    from server.qwen_pipeline import QwenImageEditPipeline

    return QwenImageEditPipeline(settings)
