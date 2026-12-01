from server.pipeline import (
    MAX_PROMPT_TOKENS,
    TOKENS_PER_REF_IMAGE,
    prompt_token_budget,
    target_dimensions,
    truncate_prompt,
)


class _WordTokenizer:
    """Tokenizer de mentira: um token por palavra."""

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': text.split()}

    def decode(self, ids):
        return ' '.join(ids)


def test_truncate_prompt_keeps_short_prompt():
    assert truncate_prompt(_WordTokenizer(), 'a b c', max_tokens=5) == ('a b c', 3)


def test_truncate_prompt_cuts_the_end():
    prompt, n = truncate_prompt(_WordTokenizer(), 'a b c d e f', max_tokens=4)
    assert prompt == 'a b c d'
    assert n == 6


def test_prompt_token_budget_discounts_references():
    assert prompt_token_budget(0) == MAX_PROMPT_TOKENS
    assert prompt_token_budget(2) == MAX_PROMPT_TOKENS - 2 * TOKENS_PER_REF_IMAGE
    assert prompt_token_budget(50) == 500


def test_target_dimensions_preserves_aspect_ratio_multiples_of_32():
    assert target_dimensions((1376, 768)) == (1376, 768)
    assert target_dimensions((1024, 1024)) == (1024, 1024)
    w, h = target_dimensions((1920, 1080))
    assert w % 32 == 0 and h % 32 == 0
    assert w > h
