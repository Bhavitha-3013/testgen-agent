import pytest

from harness import quality
from harness.quality import check_source, remove_tests, split_nodeid

GOOD_AND_BAD = '''
import pytest
from unittest.mock import patch
from calculator import add


def test_real():
    assert add(1, 2) == 3


def test_assert_true():
    assert True


def test_tautology():
    x = add(1, 1)
    assert x == x


def test_no_assert():
    add(1, 2)


def test_raises():
    with pytest.raises(ZeroDivisionError):
        1 / 0


@patch("calculator.add")
def test_only_mocks(fake_add):
    fake_add(1, 2)
    fake_add.assert_called_once_with(1, 2)


def check(value):
    assert value == 2


def test_uses_helper():
    check(add(1, 1))


class TestUnittestStyle:
    def test_self_assert(self):
        self.assertEqual(add(1, 1), 2)
'''


def test_flags_tests_that_cannot_catch_bugs():
    tests, issues = check_source(GOOD_AND_BAD)
    assert len(tests) == 8
    flagged = {i.test: i.problem for i in issues}
    assert set(flagged) == {"test_assert_true", "test_tautology", "test_no_assert", "test_only_mocks"}
    assert "mocked" in flagged["test_only_mocks"]
    assert flagged["test_no_assert"] == "no assertions"


def test_syntax_error_raises():
    with pytest.raises(SyntaxError):
        check_source("def test_x(:\n    pass")


def test_remove_tests_keeps_the_rest(tmp_path):
    path = tmp_path / "test_x.py"
    path.write_text(
        "import pytest\n\n"
        "def test_a():\n    assert 1 + 1 == 2\n\n"
        "@pytest.mark.parametrize('n', [1, 2])\n"
        "def test_b(n):\n    assert n > 0\n\n"
        "class TestC:\n    def test_c(self):\n        assert 2 * 2 == 4\n")
    assert remove_tests(path, {"test_b", "TestC::test_c"}) == 1
    text = path.read_text()
    assert "def test_a" in text and "test_b" not in text and "parametrize" not in text
    compile(text, "test_x.py", "exec")  # still valid Python (empty class got `pass`)


def test_remove_last_test_deletes_file(tmp_path):
    path = tmp_path / "test_y.py"
    path.write_text("def test_only():\n    assert 1\n")
    assert remove_tests(path, {"test_only"}) == 0
    assert not path.exists()


def test_split_nodeid():
    assert split_nodeid("tests/test_x.py::TestA::test_b[1-2]|run") == ("tests/test_x.py", "TestA::test_b")
    assert split_nodeid("tests/test_x.py") == ("tests/test_x.py", "")


@pytest.mark.parametrize("body", [
    "from numpy.testing import assert_equal\ndef test_a():\n    assert_equal(f(1), 2)\n",
    "from helpers import check_result\ndef test_a():\n    check_result(f(1))\n",
    "import pytest\ndef test_a():\n    pytest.raises(ValueError, f, 1)\n",
    "def test_a():\n    assert 1 in f()\n",
    "def test_a():\n    assert not f()\n",
    # a mocked collaborator, with real code under test, checking the interaction: fine
    "from unittest.mock import MagicMock\ndef test_a():\n    s = MagicMock()\n"
    "    db = DB(s)\n    db.close()\n    s.close.assert_called_once()\n",
    "def test_a(mocker):\n    s = mocker.Mock()\n    DB(s).close()\n    s.close.assert_called_once()\n",
])
def test_no_false_positives(body):
    assert check_source(body)[1] == []


def test_only_mocks_with_patch_decorator_flagged():
    body = ("from unittest.mock import patch, MagicMock\n"
            "@patch('db.DB')\ndef test_a(fake_db):\n    m = MagicMock()\n    fake_db(m)\n"
            "    fake_db.assert_called_once_with(m)\n")
    assert "mocked" in check_source(body)[1][0].problem


def test_removing_a_test_leaves_no_gap():
    test = "def test_{0}():\n    assert {0} == {0}\n"
    source = "\n\n".join(test.format(n) for n in "abc")
    left, count = quality.remove_tests_from_source(source, {"test_b"})
    assert count == 2 and left == test.format("a") + "\n\n" + test.format("c")
