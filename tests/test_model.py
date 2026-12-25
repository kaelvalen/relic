"""Gemma 2's own chat template refuses a system message; ours puts it before the question."""

import jinja2

from relic.model import GEMMA2_CHAT


def test_a_system_message_opens_the_first_user_turn_only():
    turns = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Who?"},
    ]
    said = jinja2.Template(GEMMA2_CHAT).render(
        bos_token="<bos>", messages=turns, add_generation_prompt=True
    )
    assert said == (
        "<bos><start_of_turn>user\nAnswer briefly.\n\nHi<end_of_turn>\n"
        "<start_of_turn>model\nHello<end_of_turn>\n"
        "<start_of_turn>user\nWho?<end_of_turn>\n<start_of_turn>model\n"
    )
