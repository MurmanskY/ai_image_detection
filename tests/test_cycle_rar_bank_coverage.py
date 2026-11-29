from analysis import cycle_rar_bank_coverage as coverage


def test_bank_roles_distinguish_leave_one_leave_two_and_coverage():
    full = coverage.MODELS
    assert coverage.bank_role(full, "RAR_fake") == "target_family_available"
    excluded = tuple(model for model in full if model != "rar_l")
    assert coverage.bank_role(excluded, "RAR_fake") == "target_family_excluded"
    assert coverage.bank_role(("var_d20",), "RAR_fake") == "leave_two_single_other_family"
    assert coverage.bank_role(("var_d20", "var_d30"), "RAR_fake") == "leave_two_single_other_family"
    assert coverage.bank_role(("var_d20", "llamagen_b256"), "RAR_fake") == "target_family_excluded"


def test_bank_enumeration_and_names_are_deterministic():
    banks = coverage.all_banks()
    assert len(banks) == 31
    assert banks[0] == ("var_d20",)
    assert banks[-1] == coverage.MODELS
    assert len({coverage.bank_name(bank) for bank in banks}) == 31


def test_target_family_mapping_is_strict():
    for target, family in coverage.TARGET_FAMILY.items():
        excluded = coverage.conditions.base.BANKS[target]
        assert excluded and all(coverage.FAMILY[model] != family for model in excluded)
