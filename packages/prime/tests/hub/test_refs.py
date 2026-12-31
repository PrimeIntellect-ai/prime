import json

import pytest
from prime_cli.hub import Ref, TaskFolderError, parse, parse_many
from prime_cli.hub.refs import check_taskset_name


@pytest.mark.parametrize(
    "text, ref",
    [
        ("o/t", Ref("o", "t")),
        ("o/group/t", Ref("o", "group/t")),
        ("t", Ref("me", "t")),
        ("o/t@3", Ref("o", "t", 3)),
        ("t@latest", Ref("me", "t")),
    ],
)
def test_parse(text, ref):
    assert parse(text, "me") == ref


@pytest.mark.parametrize(
    "text", ["", "/t", "o/", "o/t@", "o/t@0", "o/t@x", "o/../t", "o//t", "o/t@1@2"]
)
def test_parse_refuses(text):
    with pytest.raises(TaskFolderError):
        parse(text, "me")


def test_a_name_alone_needs_an_owner():
    with pytest.raises(TaskFolderError, match="OWNER/NAME"):
        parse("t")


def test_a_selection_of_names_drops_repeats():
    assert parse_many("o/a\no/b  o/a\n") == [Ref("o", "a"), Ref("o", "b")]
    assert parse_many("  \n") == []


def test_a_task_list_pins_versions():
    listed = {
        "items": [{"owner": "o", "name": "g/a", "latest_version": 2}, {"owner": "o", "name": "b"}]
    }
    assert parse_many(json.dumps(listed)) == [Ref("o", "g/a", 2), Ref("o", "b")]
    assert parse_many(json.dumps(listed["items"])) == [Ref("o", "g/a", 2), Ref("o", "b")]


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "{}",
        '{"items": 1}',
        '[{"name": "a"}]',
        '[{"owner": "o", "name": "a", "latest_version": 0}]',
        "[1]",
    ],
)
def test_a_selection_that_is_not_one(text):
    with pytest.raises(TaskFolderError):
        parse_many(text)


@pytest.mark.parametrize("name", ["Upper", "a--b", "-a", "a_b", "a/b", "x" * 65])
def test_taskset_names(name):
    with pytest.raises(TaskFolderError):
        check_taskset_name(name)
    assert check_taskset_name("a-b-1") == "a-b-1"
