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
