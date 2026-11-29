"""What the page shows for a clip: times, the table, the one-line summary, the notes."""
import pytest

from demo import summary
from demo.summary import SILENT

MODELS = ["A", "B"]


def row(start, end, a=None, b=None, labels=("Speech", "Dog"), looped=False, silent=False):
    captions = {} if silent else {"A": a, "B": b}
    details = {} if silent else {"A": {"labels_shown": list(labels)}, "B": {"labels_shown": list(labels)}}
    return {"start": start, "end": end, "looped": looped, "near_silent": silent, "labels": [],
            "captions": captions, "details": details}


@pytest.mark.parametrize("seconds, text", [(0, "0:00"), (9.99, "0:09"), (10.0, "0:10"), (24.3, "0:24"),
                                           (60, "1:00"), (75.5, "1:15")])
def test_clock(seconds, text):
    assert summary.clock(seconds) == text


def test_time_range():
    assert summary.time_range(10.0, 20.0) == "0:10 to 0:20"


@pytest.mark.parametrize("captions, line", [
    ([], ""),
    (["a dog barks"], "a dog barks"),
    (["a dog barks", "rain falls"], "a dog barks, followed by rain falls"),
    (["a dog barks", "rain falls", "a man speaks"], "a dog barks, followed by rain falls, then a man speaks"),
    (["a", "b", "c", "d"], "a, followed by b, then c, then d"),
    (["a dog barks", "a dog barks", "rain falls"], "a dog barks, followed by rain falls"),     # a repeat is said once
    (["a dog barks", "rain falls", "a dog barks"], "a dog barks, followed by rain falls, then a dog barks"),
    (["a dog barks", "a dog barks"], "a dog barks"),
    (["a dog barks.", " rain falls. "], "a dog barks, followed by rain falls"),                # full stops dropped
    (["a dog barks", "a dog barks."], "a dog barks"),
    (["a dog barks", None, "", "rain falls"], "a dog barks, followed by rain falls"),          # empty ones skipped
])
def test_stitch(captions, line):
    assert summary.stitch(captions) == line


def test_labels_are_listed_once_in_the_order_shown():
    r = row(0, 10, "x", "y")
    r["details"]["B"]["labels_shown"] = ["Dog", "Rain"]
    assert summary.labels_text(r, MODELS) == "Speech, Dog, Rain"
    assert summary.labels_text(r, ["B"]) == "Dog, Rain"
    assert summary.labels_text(row(0, 10, silent=True), MODELS) == ""
    assert summary.labels_text(row(0, 10, "x", "y", labels=()), MODELS) == ""


def test_table_has_a_line_per_window_and_a_caption_per_model_in_order():
    rows = [row(0, 10, "a1", "b1"), row(10, 20, silent=True), row(20, 24.3, "a3", "b3", looped=True)]
    assert summary.table(rows, MODELS) == [["0:00 to 0:10", "a1", "b1"],
                                           ["0:10 to 0:20", SILENT, SILENT],
                                           ["0:20 to 0:24", "a3", "b3"]]
    assert summary.table(rows, ["B", "A"])[0][1:] == ["b1", "a1"]


def test_sounds_detected():
    assert summary.sounds([row(0, 10, "a", "b")], MODELS) == "Sounds detected: Speech, Dog"
    rows = [row(0, 10, "a", "b"), row(10, 20, silent=True), row(20, 24.3, "a", "b", labels=("Rain",))]
    assert summary.sounds(rows, MODELS) == "Sounds detected\n\n* 0:00 to 0:10: Speech, Dog\n* 0:20 to 0:24: Rain"
    # models trained without labels, or nothing heard: nothing to show
    assert summary.sounds([row(0, 10, "a", "b", labels=())], MODELS) == ""
    assert summary.sounds([row(0, 10, silent=True)], MODELS) == ""
    # two windows of which one is silent still says which part the sounds are from
    assert summary.sounds(rows[:2], MODELS) == "Sounds detected\n\n* 0:00 to 0:10: Speech, Dog"


def test_summaries_only_for_more_than_one_captioned_window():
    assert summary.summaries([row(0, 10, "a1", "b1")], MODELS) == {}
    assert summary.summaries([row(0, 10, "a1", "b1"), row(10, 20, silent=True)], MODELS) == {}
    rows = [row(0, 10, "a1", "b1"), row(10, 20, silent=True), row(20, 30, "a3", "b1")]
    assert summary.summaries(rows, MODELS) == {"A": "a1, followed by a3", "B": "b1"}


def test_notes():
    full = [row(0, 10, "a", "b")]
    assert summary.notes(full, 10.0, False, 30) == []
    assert summary.notes(full, 10.02, False, 30) == []                      # a few samples over is not worth a note
    three = [row(0, 10, "a", "b"), row(10, 20, "a", "b"), row(20, 30, "a", "b")]
    assert summary.notes(three, 30.0, True, 30) == ["Only the first 30 seconds were used."]
    assert summary.notes(three, 30.0, False, 30) == []

    short = summary.notes([row(0, 3, "a", "b", looped=True)], 3.0, False, 30)
    assert len(short) == 1 and "shorter than 10 seconds" in short[0] and "repeated" in short[0]

    tail = summary.notes([row(0, 10, "a", "b"), row(10, 14.5, "a", "b", looped=True)], 14.5, False, 30)
    assert len(tail) == 1 and "The last part (0:10 to 0:14)" in tail[0]

    dropped = summary.notes(full, 11.3, False, 30)
    assert dropped == ["The last 1.3 seconds were too short to caption on their own and were left out."]

    some = summary.notes([row(0, 10, "a", "b"), row(10, 20, silent=True)], 20.0, False, 30)
    assert some == [f"Parts marked {SILENT} were not captioned."]

    silent = summary.notes([row(0, 10, silent=True), row(10, 13, silent=True, looped=True)], 13.0, True, 30)
    assert silent[0] == "Only the first 30 seconds were used."
    assert len(silent) == 2 and "near silent" in silent[1] and "microphone" in silent[1]


def test_a_silent_short_clip_is_not_said_to_be_repeated():
    notes = summary.notes([row(0, 10, "a", "b"), row(10, 13, silent=True, looped=True)], 13.0, False, 30)
    assert notes == [f"Parts marked {SILENT} were not captioned."]


def test_markdown_table_keeps_cells_in_their_cells():
    text = summary.markdown_table(["Time", "A|B"], [["0:00 to 0:10", "a | b\nc <script>"], ["", ""]])
    lines = text.split("\n")
    assert lines[0] == "| Time | A\\|B |" and lines[1] == "| --- | --- |"
    assert lines[2] == "| 0:00 to 0:10 | a \\| b c &lt;script> |"
    assert lines[3] == "|   |   |" and len(lines) == 4


def test_result_markdown_for_one_window():
    text = summary.result_markdown([row(0, 10, "a dog barks", "a dog is barking")], MODELS, 10.0)
    assert text == ("| Time | A | B |\n| --- | --- | --- |\n"
                    "| 0:00 to 0:10 | a dog barks | a dog is barking |\n\n"
                    "Sounds detected: Speech, Dog")


def test_result_markdown_for_a_long_clip_has_table_summary_sounds_and_notes_in_that_order():
    rows = [row(0, 10, "a dog barks", "a dog is barking"), row(10, 20, "rain falls", "a dog is barking"),
            row(20, 30, "a man speaks", "wind blows")]
    blocks = summary.result_markdown(rows, MODELS, 30.0, cut=True, max_seconds=30).split("\n\n")
    assert blocks[0].count("\n") == 4
    assert blocks[1] == "**The whole clip in one line**"
    assert blocks[2] == ("* A: a dog barks, followed by rain falls, then a man speaks\n"
                         "* B: a dog is barking, followed by wind blows")
    assert blocks[3] == "Sounds detected" and blocks[4].count("\n") == 2
    assert blocks[5:] == ["Only the first 30 seconds were used."]


def test_a_stored_example_gets_no_notes():
    text = summary.result_markdown([row(0, 3, "a", "b", looped=True)], MODELS)
    assert "repeated" not in text and text.split("\n\n")[1:] == ["Sounds detected: Speech, Dog"]
