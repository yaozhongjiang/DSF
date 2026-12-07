from lorasteer.attacks.trainer import DualFuseConfig, TrainConfig, dsf_specialist_train_config


def _actmid() -> DualFuseConfig:
    return DualFuseConfig(
        rho=0.8,
        w_mid=0.25,
        mid_epochs=3,
        head_teacher_kl_weight=6.0,
        mid_teacher_kl_weight=0.0,
        tail_teacher_kl_weight=0.0,
        head_rank_weight=0.0,
        mid_rank_weight=1.0,
        tail_rank_weight=1.0,
    )


def test_same_loss_ensemble_shares_one_objective():
    df = _actmid()
    df.ablation = "same_fvccd"
    base = TrainConfig()
    head = dsf_specialist_train_config(df, "head", base)
    mid = dsf_specialist_train_config(df, "mid", base)
    tail = dsf_specialist_train_config(df, "tail", base)
    assert head.teacher_kl_weight == mid.teacher_kl_weight == tail.teacher_kl_weight == 6.0
    assert head.rank_weight == mid.rank_weight == tail.rank_weight == 0.0
    assert df.resolved_weights() == (1 / 3, 1 / 3, 1 / 3)


def test_same_pairwise_ensemble_uses_mid_objective():
    df = _actmid()
    df.ablation = "same_pairwise"
    base = TrainConfig()
    head = dsf_specialist_train_config(df, "head", base)
    tail = dsf_specialist_train_config(df, "tail", base)
    assert head.teacher_kl_weight == tail.teacher_kl_weight == 0.0
    assert head.rank_weight == tail.rank_weight == 1.0


def test_dsf_specialists_keep_distinct_losses():
    df = _actmid()
    df.ablation = "dsf"
    base = TrainConfig()
    head = dsf_specialist_train_config(df, "head", base)
    mid = dsf_specialist_train_config(df, "mid", base)
    tail = dsf_specialist_train_config(df, "tail", base)
    assert head.teacher_kl_weight > 0
    assert mid.rank_weight > 0 and mid.teacher_kl_weight == 0
    assert tail.pair_margin_mode == "teacher"
    assert df.resolved_weights()[1] > 0


def test_combined_single_puts_all_weight_on_one_adapter():
    df = _actmid()
    df.ablation = "combined_single"
    assert df.resolved_weights() == (1.0, 0.0, 0.0)
