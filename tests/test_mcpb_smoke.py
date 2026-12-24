from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import zipfile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    script = SCRIPTS / "smoke_mcpb.py"
    spec = spec_from_file_location("smoke_mcpb", script)
    assert spec is not None and spec.loader is not None
    SMOKE = module_from_spec(spec)
    spec.loader.exec_module(SMOKE)
finally:
    sys.path.pop(0)

find_single_mcpb = SMOKE.find_single_mcpb
extract_mcpb = SMOKE.extract_mcpb


def test_find_single_mcpb_requires_exactly_one_candidate(tmp_path):
    with pytest.raises(RuntimeError, match="exactly one MCPB"):
        find_single_mcpb(tmp_path)

    artifact = tmp_path / "arxiv-mcp-server-0.6.2.mcpb"
    artifact.touch()
    assert find_single_mcpb(tmp_path) == artifact

    (tmp_path / "arxiv-mcp-server-0.6.3.mcpb").touch()
    with pytest.raises(RuntimeError, match="exactly one MCPB"):
        find_single_mcpb(tmp_path)


def test_extract_mcpb_extracts_archive_contents(tmp_path):
    artifact = tmp_path / "arxiv-mcp-server-0.6.2.mcpb"
    with zipfile.ZipFile(artifact, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr(
            "server/arxiv_mcp_server/_bundle_version.py", 'VERSION = "0.6.2"'
        )

    destination = tmp_path / "unpacked"
    extract_mcpb(artifact, destination)

    assert (destination / "manifest.json").read_text() == "{}"
    assert (
        "0.6.2"
        in (
            destination / "server" / "arxiv_mcp_server" / "_bundle_version.py"
        ).read_text()
    )


def test_extract_mcpb_rejects_path_traversal(tmp_path):
    artifact = tmp_path / "arxiv-mcp-server-0.6.2.mcpb"
    with zipfile.ZipFile(artifact, "w") as archive:
        archive.writestr("../outside.txt", "unexpected")

    with pytest.raises(RuntimeError, match="unsafe archive member"):
        extract_mcpb(artifact, tmp_path / "unpacked")

    assert not (tmp_path / "outside.txt").exists()


def test_manifest_parameters_use_packed_command_and_default(tmp_path, monkeypatch):
    import json

    manifest = json.loads((SCRIPTS.parent / "manifest.json").read_text())
    bundle = tmp_path / "bundle with spaces"
    home = tmp_path / "home"
    monkeypatch.setenv("PYTHONPATH", "ambient-do-not-use")
    params = SMOKE.manifest_parameters(manifest, bundle, home, tmp_path)
    assert params.command == "python3.11"
    assert params.args == [
        "-m",
        "arxiv_mcp_server",
        "--storage-path",
        str(home / ".arxiv-mcp-server" / "papers"),
    ]
    assert (
        params.env["PYTHONPATH"]
        == f"{bundle.resolve()}/server:{bundle.resolve()}/server/vendor"
    )
    assert params.env["HOME"] == str(home)
    assert params.cwd == tmp_path


@pytest.mark.parametrize("storage_path", ["~/papers", "/tmp/absolute path"])
def test_manifest_parameters_preserve_user_storage_argument(tmp_path, storage_path):
    import json

    manifest = json.loads((SCRIPTS.parent / "manifest.json").read_text())
    params = SMOKE.manifest_parameters(
        manifest, tmp_path / "bundle", tmp_path / "home", tmp_path, storage_path
    )
    assert params.args[-1] == storage_path


def test_manifest_parameters_reject_unknown_placeholders(tmp_path):
    import json

    manifest = json.loads((SCRIPTS.parent / "manifest.json").read_text())
    manifest["server"]["mcp_config"]["env"]["PYTHONPATH"] = "${unexpected}/vendor"
    with pytest.raises(RuntimeError, match="Unresolved MCPB manifest variable"):
        SMOKE.manifest_parameters(manifest, tmp_path, tmp_path, tmp_path)
