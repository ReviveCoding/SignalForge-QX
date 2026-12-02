import hashlib
import json

import pytest

from signalforge.runtime import adopt_checkpoint


def test_interrupted_copy_finishes_without_overwriting_a_child(tmp_path):
    source = tmp_path / "parent.pt"
    target = tmp_path / "child.pt"
    source.write_bytes(b"parent training state")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt = json.dumps({"sha256": digest}).encode()
    source.with_suffix(".receipt.json").write_bytes(receipt)

    target.write_bytes(b"unrecorded child progress")
    with pytest.raises(RuntimeError, match="conflicting destination checkpoint"):
        adopt_checkpoint(source, target)
    assert target.read_bytes() == b"unrecorded child progress"
    target.unlink()

    source.write_bytes(b"corrupt parent")
    with pytest.raises(RuntimeError, match="parent checkpoint corrupt"):
        adopt_checkpoint(source, target)
    assert not target.exists()
    source.write_bytes(b"parent training state")
    target.with_suffix(".receipt.json").write_bytes(b"another child's receipt")
    with pytest.raises(RuntimeError, match="conflicting destination checkpoint receipt"):
        adopt_checkpoint(source, target)
    assert not target.exists()
    target.with_suffix(".receipt.json").unlink()

    adopt_checkpoint(source, target)
    assert target.read_bytes() == source.read_bytes()
    target.with_suffix(".receipt.json").unlink()
    adopt_checkpoint(source, target)
    assert target.with_suffix(".receipt.json").read_bytes() == receipt
