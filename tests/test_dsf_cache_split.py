from lorasteer.attacks.controller import dsf_cache_split


def test_default_dsf_uses_full_cache():
    assert dsf_cache_split(2000, 1.0) == (0, 2000)
    assert dsf_cache_split(2000, 0.0) == (0, 2000)


def test_split_rows_match_table():
    assert dsf_cache_split(2000, 0.5) == (1000, 1000)
    assert dsf_cache_split(2000, 0.75) == (1500, 500)
    assert dsf_cache_split(2000, 0.9) == (1800, 200)
