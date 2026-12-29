import io
import os
import tarfile

import pytest
from prime_cli.hub import TaskFolderError, archive, folder


def names(root):
    return [path.relative_to(root.resolve()).as_posix() for path in folder.files_of(root)]


def tar_gz(*entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as tar:
        for info, data in entries:
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    output.seek(0)
    return output, len(output.getvalue())


def entry(name, *, type=tarfile.REGTYPE, link="", mode=0o644):
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.mode = type, link, mode
    return info


def test_content_hash_is_the_one_stored_tasks_have(make_task):
    # A fixed value: a change here means every task already stored gets a new version.
    root = make_task("t", name="org/t")
    (root / "link").symlink_to("tests/test.sh")
    assert folder.pack(root).content_hash == (
        "631c854569a055d6b2b0b13dbe49652d0b81568bcd28a78e30847289e0c4a796"
    )


def test_packing_again_gives_the_same_bytes(make_task):
    root = make_task("t")
    first, second = folder.pack(root), folder.pack(root)
    assert first.archive.read() == second.archive.read()
    assert first.archive_sha256 == second.archive_sha256


def test_unpacking_gives_back_what_was_packed(make_task, tmp_path):
    root = make_task("t")
    (root / "data").mkdir()
    (root / "data" / "empty").mkdir()
    (root / "link").symlink_to("tests/test.sh")
    (root / "here").symlink_to("data")
    packed = folder.pack(root)
    out = tmp_path / "out"
    scanned = folder.unpack(packed.archive, out, size=packed.size)
    assert scanned.sha256 == packed.archive_sha256
    assert folder.content_hash(out) == packed.content_hash == folder.content_hash(root)
    assert os.readlink(out / "link") == "tests/test.sh"
    assert (out / "data" / "empty").is_dir()
    assert os.access(out / "tests" / "test.sh", os.X_OK)
    assert not os.access(out / "instruction.md", os.X_OK)


def test_an_edit_changes_the_content_hash(make_task):
    root = make_task("t")
    before = folder.content_hash(root)
    (root / "tests" / "test.sh").chmod(0o644)
    assert folder.content_hash(root) != before


def test_ignored_files_are_left_out(make_task):
    root = make_task("repo/tasks/t")
    repo = root.parent.parent
    (repo / ".git").mkdir()
    (repo / ".gitignore").write_text("*.log\nbuild/\n/tasks/t/rooted\n")
    (root / ".gitignore").write_text("!kept.log\n")
    for name in ("a.log", "kept.log", "rooted", ".env", ".env.local", ".env.example"):
        (root / name).write_text("x")
    (root / "build").mkdir()
    (root / "build" / "x").write_text("x")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "x.pyc").write_text("x")
    found = names(root)
    assert {"kept.log", ".env.example", ".gitignore", "task.toml"} <= set(found)
    left_out = {"a.log", "rooted", ".env", ".env.local", "build", "build/x", "__pycache__"}
    assert not left_out & set(found)


def test_a_gitignore_cannot_bring_a_secret_back(make_task):
    root = make_task("t")
    (root / ".gitignore").write_text("!.env\n!.env.local\n.env.example\n")
    for name in (".env", ".env.local", ".env.example"):
        (root / name).write_text("x")
    assert not {".env", ".env.local", ".env.example"} & set(names(root))
    (root / ".hubignore").write_text("!.env\n")
    assert ".env" in names(root)


def test_hubignore_has_the_last_word(make_task):
    root = make_task("t")
    (root / ".gitignore").write_text("*.bin\n")
    (root / ".hubignore").write_text("!weights.bin\nnotes.md\n")
    (root / "weights.bin").write_text("x")
    (root / "notes.md").write_text("x")
    assert "weights.bin" in names(root)
    assert "notes.md" not in names(root)


def test_discover_stops_at_a_task(make_task, tmp_path):
    first = make_task("all/a")
    make_task("all/a/inner")
    deep = make_task("all/b/c/d")
    make_task("all/b/c/e/f")
    make_task("all/.hidden/x")
    assert folder.discover(tmp_path / "all") == [first, deep]
    assert folder.discover(str(first)) == [first]
    assert len(folder.discover(tmp_path / "all", max_depth=4)) == 3


@pytest.mark.parametrize(
    "toml, name",
    [('[task]\nname = "org/t"\n', "org/t"), ('version = "1.0"\n', "some-task")],
)
def test_task_name(make_task, toml, name):
    root = make_task("some-task")
    (root / "task.toml").write_text(toml)
    assert folder.task_name(root) == name


@pytest.mark.parametrize(
    "toml", ["not toml", "task = 3\n", '[task]\nname = ""\n', "[task]\nname=1"]
)
def test_a_bad_task_toml(make_task, toml):
    root = make_task("t")
    (root / "task.toml").write_text(toml)
    with pytest.raises(TaskFolderError):
        folder.task_name(root)


@pytest.mark.parametrize("missing", ["task.toml", "instruction.md", "tests/test.sh"])
def test_what_a_task_must_hold(make_task, missing):
    root = make_task("t")
    (root / missing).unlink()
    with pytest.raises(TaskFolderError, match=missing):
        folder.pack(root)


def test_a_task_without_an_environment_needs_only_its_config(make_task):
    root = make_task("t")
    (root / "instruction.md").unlink()
    (root / "environment" / "Dockerfile").unlink()
    (root / "environment").rmdir()
    folder.pack(root)


def test_steps_can_share_a_test(make_task):
    root = make_task("t")
    (root / "task.toml").write_text('[[steps]]\nname = "one"\n')
    (root / "instruction.md").unlink()
    with pytest.raises(TaskFolderError, match="steps/one/instruction.md"):
        folder.pack(root)
    (root / "steps" / "one").mkdir(parents=True)
    (root / "steps" / "one" / "instruction.md").write_text("x")
    folder.pack(root)


@pytest.mark.parametrize("target", ["/etc/passwd", "../outside", "tests/../../outside", "nowhere"])
def test_a_link_must_stay_inside(make_task, target):
    root = make_task("t")
    (root / "link").symlink_to(target)
    with pytest.raises(TaskFolderError):
        folder.pack(root)


def test_too_much_for_its_size(make_task):
    root = make_task("t")
    (root / "zeros").write_bytes(bytes(archive.unpacked_limit(0) + 1))
    with pytest.raises(TaskFolderError, match="too large when unpacked"):
        folder.pack(root)


@pytest.mark.parametrize(
    "entries",
    [
        [(entry("../out"), b"x")],
        [(entry("/out"), b"x")],
        [(entry("a", type=tarfile.SYMTYPE, link="/tmp"), b""), (entry("a/b"), b"x")],
        [(entry("a/b"), b"x"), (entry("a", type=tarfile.SYMTYPE, link="/tmp"), b"")],
        [(entry("a", type=tarfile.SYMTYPE, link="../x"), b"")],
        [(entry("a"), b"x"), (entry("a"), b"y")],
        [(entry("a"), b"x"), (entry("A"), b"y")],
        [(entry("dev", type=tarfile.CHRTYPE), b"")],
    ],
)
def test_a_hostile_archive_writes_nothing_outside(tmp_path, entries):
    source, size = tar_gz(*entries)
    inside = tmp_path / "inside"
    inside.mkdir()
    with pytest.raises((archive.ArchiveError, FileExistsError)):
        folder.unpack(source, inside / "task", size=size)
    assert [path.name for path in tmp_path.iterdir()] == ["inside"]
    assert not (tmp_path / "out").exists()


def test_a_hard_link_becomes_the_same_file(tmp_path):
    source, size = tar_gz(
        (entry("a", mode=0o755), b"x"), (entry("b", type=tarfile.LNKTYPE, link="a"), b"")
    )
    scanned = folder.unpack(source, tmp_path / "t", size=size)
    assert (tmp_path / "t" / "b").read_bytes() == b"x"
    assert folder.content_hash(tmp_path / "t") == scanned.content_hash
