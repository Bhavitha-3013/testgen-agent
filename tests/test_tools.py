from harness.tools import Toolbox


def test_list_files_shows_source(repo):
    out = Toolbox(repo).list_files(".")
    assert "calculator.py" in out.splitlines()
    assert "string_utils.py" in out.splitlines()


def test_read_file_numbers_lines(repo):
    out = Toolbox(repo).read_file("calculator.py")
    assert out.splitlines()[0].startswith("   1 | ")
    assert "def divide" in out


def test_read_missing_file_is_error(repo):
    result = Toolbox(repo).execute("1", "read_file", {"path": "nope.py"})
    assert result.is_error and "does not exist" in result.content


def test_paths_cannot_escape_repo(repo):
    box = Toolbox(repo)
    assert box.execute("1", "read_file", {"path": "../../etc/passwd"}).is_error
    assert box.execute("2", "list_files", {"directory": "/"}).is_error


def test_cannot_overwrite_source(repo):
    original = (repo / "calculator.py").read_text()
    result = Toolbox(repo).execute("1", "write_test_file",
                                   {"path": "calculator.py", "content": "x = 1"})
    assert result.is_error
    assert (repo / "calculator.py").read_text() == original


def test_test_file_name_is_checked(repo):
    result = Toolbox(repo).execute("1", "write_test_file",
                                   {"path": "tests/helpers.py", "content": "x = 1"})
    assert result.is_error and "test_" in result.content


def test_write_then_run_passing_tests(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_add.py",
                        "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    out = box.run_tests("tests/test_add.py")
    assert out.startswith("Result: 1 passed, coverage")
    assert box.files_written == ["tests/test_add.py"]
    assert box.last_test_run.ok


def test_run_failing_tests_reports_failure(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_bad.py",
                        "from calculator import add\n\ndef test_add():\n    assert add(2, 2) == 5\n")
    out = box.run_tests("tests/")
    assert "0 passed, 1 failed" in out
    assert "assert 4 == 5" in out          # the agent sees the actual error
    assert box.last_test_run.ok is False


def test_unknown_tool_and_bad_arguments(repo):
    box = Toolbox(repo)
    assert box.execute("1", "delete_everything", {}).is_error
    assert "Bad arguments" in box.execute("2", "read_file", {"wrong": "x"}).content


def test_cheating_tests_are_rejected(repo):
    box = Toolbox(repo)
    result = box.execute("1", "write_test_file", {
        "path": "tests/test_cheat.py",
        "content": "from calculator import add\n\ndef test_add():\n    add(1, 2)\n    assert True\n"})
    assert result.is_error and "test_add" in result.content
    assert not (repo / "tests" / "test_cheat.py").exists()
    assert box.rejected_writes == 1


def test_syntax_errors_are_rejected(repo):
    result = Toolbox(repo).execute("1", "write_test_file",
                                   {"path": "tests/test_bad.py", "content": "def test_x(:\n"})
    assert result.is_error and "syntax error on line 1" in result.content


def test_existing_test_files_are_read_only(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mine.py").write_text("def test_mine():\n    assert 1 + 1 == 2\n")
    result = Toolbox(repo).execute("1", "write_test_file", {
        "path": "tests/test_mine.py", "content": "def test_x():\n    assert 2 == 1 + 1\n"})
    assert result.is_error and "existing test file" in result.content


def test_test_that_keeps_failing_is_deleted_after_three_repairs(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_calc.py",
                        "from calculator import add\n\n"
                        "def test_good():\n    assert add(1, 1) == 2\n\n"
                        "def test_bad():\n    assert add(1, 1) == 3\n")
    for _ in range(3):  # first failure + 2 repairs: still kept
        out = box.run_tests("tests/")
        assert "DELETED" not in out
    out = box.run_tests("tests/")  # 4th failure = 3 repairs used up
    assert "DELETED tests/test_calc.py::test_bad" in out
    text = (repo / "tests" / "test_calc.py").read_text()
    assert "test_bad" not in text and "test_good" in text
    assert box.run_tests("tests/").startswith("Result: 1 passed")
    assert box.removed == [("tests/test_calc.py::test_bad", "still failing after 3 repair attempts")]


def test_bad_tests_are_dropped_and_good_ones_kept(repo):
    box = Toolbox(repo)
    out = box.write_test_file("tests/test_mix.py",
                              "from calculator import add\n\n"
                              "def test_good():\n    assert add(1, 1) == 2\n\n"
                              "def test_lazy():\n    add(1, 1)\n")
    assert "Wrote tests/test_mix.py (1 tests)" in out and "test_lazy" in out
    text = (repo / "tests" / "test_mix.py").read_text()
    assert "test_good" in text and "test_lazy" not in text
    assert box.rejected_tests == [("tests/test_mix.py::test_lazy", "no assertions")]


def test_read_file_parts_and_limit(tmp_path):
    from harness.tools import Toolbox
    (tmp_path / "big.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 401)))
    tb = Toolbox(tmp_path, max_read_chars=200)
    out = tb.read_file("big.py")
    assert out.startswith("   1 | x1 = 1") and "read_file with start_line=" in out
    assert len(out) < 400
    part = tb.read_file("big.py", start_line=300, end_line=302)
    assert part.splitlines() == [" 300 | x300 = 300", " 301 | x301 = 301", " 302 | x302 = 302"]


def test_list_files_with_empty_directory_lists_the_root(tmp_path):
    from harness.tools import Toolbox
    (tmp_path / "a.py").write_text("")
    assert "a.py" in Toolbox(tmp_path).list_files("")


def test_tool_arguments_are_forgiving(tmp_path):
    from harness.tools import Toolbox
    (tmp_path / "a.py").write_text("x = 1\n")
    tb = Toolbox(tmp_path)
    r = tb.execute("1", "list_files", {"path": ".", "depth": 2})       # gpt-oss's guess
    assert not r.is_error and "a.py" in r.content
    r = tb.execute("2", "read_file", {"file_path": "a.py"})
    assert not r.is_error and "x = 1" in r.content
    tb.default_test_file = "tests/test_a.py"
    r = tb.execute("3", "write_test_file",
                   {"content": "from a import x\n\ndef test_x():\n    assert x == 1\n"})
    assert not r.is_error and (tmp_path / "tests" / "test_a.py").exists()
    r = tb.execute("4", "write_test_file", {"__invalid_json__": '{"path": "tests/'})
    assert r.is_error and "not valid JSON" in r.content
    r = tb.execute("5", "write_test_file", {"path": "tests/test_b.py"})
    assert r.is_error and "content" in r.content


def test_read_limit_until_the_next_write(tmp_path):
    from harness.tools import Toolbox
    (tmp_path / "a.py").write_text("x = 1\n")
    tb = Toolbox(tmp_path)
    tb.read_limit = 2
    assert not tb.execute("1", "read_file", {"path": "a.py"}).is_error
    assert not tb.execute("2", "list_files", {}).is_error
    blocked = tb.execute("3", "read_file", {"path": "a.py"})
    assert blocked.is_error and "write_test_file" in blocked.content
    tb.execute("4", "write_test_file", {"path": "tests/test_a.py",
                                        "content": "from a import x\n\ndef test_x():\n    assert x == 1\n"})
    assert not tb.execute("5", "read_file", {"path": "a.py"}).is_error      # allowed again
