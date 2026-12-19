"""Host setup contracts for the original Windows and WSL bundle."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_native_launcher_keeps_interactive_workspace_auto_review_contract():
    text = (ROOT / "scripts/Start-InteractiveCodex.ps1").read_text()
    # Inspect the actual argv assignment, not comments or documentation.
    argv = text.split("$argv=@(", 1)[1].split(")\n", 1)[0]
    assert "'--sandbox','workspace-write'" in argv and "'--ask-for-approval','on-request'" in argv
    assert 'approvals_reviewer="auto_review"' in argv and "'--strict-config'" in argv
    assert "'exec'" not in argv and "--yolo" not in argv and "'never'" not in argv
    assert "$c.codex_js" in argv and "$RepoRoot" in argv
    assert "if (-not $IsWindows)" in text and "& $c.node @argv" in text


def test_rootless_setup_has_no_global_settings_or_driver_commands():
    import shlex

    text = (ROOT / "scripts/bootstrap_wsl.sh").read_text()
    commands = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    for line in commands:
        words = shlex.split(line, comments=True) if not line.rstrip().endswith("\\") else line.split()
        assert not any(w in {"sudo", "apt", "apt-get", "modprobe", "nvidia-settings"} for w in words)
        assert "/etc/" not in line and ".wslconfig" not in line and "nvidia-smi -" not in line
    assert "[[ $(id -u) != 0 ]]" in text and "runtime must be under Linux HOME" in text
