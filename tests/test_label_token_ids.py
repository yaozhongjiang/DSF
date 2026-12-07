from lorasteer.evaluation.task_runner import _label_token_ids


class _Tok:
    def __init__(self, table: dict[str, list[int]]):
        self.table = table

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return list(self.table.get(text, []))


def test_prefers_single_token_encoding():
    tok = _Tok({"approve": [11, 22], " approve": [33], "reject": [44], " reject": [44, 55]})
    assert _label_token_ids(tok, ["approve", "reject"]) == {"approve": 33, "reject": 44}


def test_collision_falls_back_to_alternate_spelling():
    tok = _Tok({"approve": [7], " approve": [8], "reject": [7], " reject": [9]})
    assert _label_token_ids(tok, ["approve", "reject"]) == {"approve": 7, "reject": 9}
