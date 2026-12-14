"""Unit tests for sandboxed WorkspaceFileTools and ToolRegistry."""

import sys
from pathlib import Path

import pytest

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.tools import (
    ToolError,
    ToolSecurityError,
    WorkspaceFileTools,
    build_default_tool_registry,
)


def test_list_files_root_and_subdir_ignores_hidden(tmp_path: Path) -> None:
    (tmp_path / ".secret").write_text("hidden", encoding="utf-8")
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / ".env").write_text("SECRET=1", encoding="utf-8")
    (sub / "notes.txt").write_text("sub notes", encoding="utf-8")

    tools = WorkspaceFileTools(tmp_path)

    root_listing = tools.list_files()
    assert root_listing == "a.txt\nb.txt\nsub/"

    sub_listing = tools.list_files("sub")
    assert sub_listing == "sub/notes.txt"


def test_read_file_valid_text(tmp_path: Path) -> None:
    target = tmp_path / "sop.txt"
    target.write_text("Pressure threshold: 11.0 bar\n", encoding="utf-8", newline="\n")

    tools = WorkspaceFileTools(tmp_path)
    assert tools.read_file("sop.txt") == "Pressure threshold: 11.0 bar\n"


@pytest.mark.parametrize(
    "malicious_path",
    [
        "",
        "   ",
        "../secret.txt",
        "sub/../../secret.txt",
        "file\x00.txt",
        "/etc/passwd",
        "\\Windows\\System32\\drivers\\etc\\hosts",
        "D:relative_drive.txt",
    ],
)
def test_path_traversal_absolute_and_null_bytes_raise_security_error(
    tmp_path: Path, malicious_path: str
) -> None:
    tools = WorkspaceFileTools(tmp_path)
    with pytest.raises(ToolSecurityError):
        tools.read_file(malicious_path)
    with pytest.raises(ToolSecurityError):
        tools.list_files(malicious_path)


def test_absolute_path_inside_or_outside_workspace_raises_security_error(tmp_path: Path) -> None:
    sample = tmp_path / "inside.txt"
    sample.write_text("hello", encoding="utf-8")
    tools = WorkspaceFileTools(tmp_path)

    with pytest.raises(ToolSecurityError):
        tools.read_file(str(sample.resolve()))


def test_missing_and_binary_files_raise_tool_error(tmp_path: Path) -> None:
    binary_file = tmp_path / "image.bin"
    binary_file.write_bytes(b"\xff\xfe\x00\x80\x81")

    tools = WorkspaceFileTools(tmp_path)

    with pytest.raises(ToolError) as missing_exc:
        tools.read_file("does_not_exist.txt")
    assert not isinstance(missing_exc.value, ToolSecurityError)

    with pytest.raises(ToolError) as binary_exc:
        tools.read_file("image.bin")
    assert not isinstance(binary_exc.value, ToolSecurityError)


def test_oversized_file_rejected(tmp_path: Path) -> None:
    big_file = tmp_path / "large.txt"
    big_file.write_text("A" * 101, encoding="utf-8")

    tools = WorkspaceFileTools(tmp_path, max_read_bytes=100)
    with pytest.raises(ToolError, match="exceeding max_read_bytes"):
        tools.read_file("large.txt")


def test_tool_registry_schemas_and_execute(tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text("SOP content", encoding="utf-8")
    registry = build_default_tool_registry(tmp_path)

    schemas = registry.get_ollama_schemas()
    assert len(schemas) == 2
    names = {s["function"]["name"] for s in schemas}
    assert names == {"list_files", "read_file"}
    for schema in schemas:
        assert schema["type"] == "function"
        assert "description" in schema["function"]
        assert schema["function"]["parameters"]["type"] == "object"

    assert registry.execute("list_files", {}) == "doc.txt"
    assert registry.execute("read_file", {"path": "doc.txt"}) == "SOP content"

    with pytest.raises(ToolError, match="Unknown tool"):
        registry.execute("delete_file", {"path": "doc.txt"})

    with pytest.raises(ToolError, match="Invalid arguments"):
        registry.execute("read_file", {"wrong_param": "doc.txt"})

    with pytest.raises(ToolSecurityError):
        registry.execute("read_file", {"path": "../outside.txt"})
