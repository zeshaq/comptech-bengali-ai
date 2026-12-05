from gcer import seg, conj_class, evaluate
def test_segments():
    assert seg("ক্ষমা") == ["ক্ষ", "মা"]
    assert seg("বঙ্গবন্ধু") == ["ব", "ঙ্গ", "ব", "ন্ধু"]
    assert seg("মন্ত্রী") == ["ম", "ন্ত্রী"]
    assert seg("ধর্ম") == ["ধ", "র্ম"]
    assert seg("আল্লাহ") == ["আ", "ল্লা", "হ"]
def test_classes():
    assert conj_class("র্ম") == "reph"
    assert conj_class("দ্যা") == "ya-phala"
    assert conj_class("শ্র") == "ra-phala"
    assert conj_class("জ্জ্ব") == "3+consonant"
    assert conj_class("ক্ষ") == "other-2c"
    assert conj_class("ক") is None
def test_eval_perfect_and_error():
    r = evaluate([("ক্ষমা বঙ্গ", "ক্ষমা বঙ্গ")]); assert r["GER_%"] == 0 and r["conjunct_recall_all_%"] == 100
    r = evaluate([("বঙ্গবন্ধু", "বংগবন্ধু")]); assert r["conjunct_recall_%"]["other-2c"] == 50.0
if __name__ == "__main__":
    test_segments(); test_classes(); test_eval_perfect_and_error(); print("ok")
