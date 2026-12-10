# Lookalike-frame cases

These files are the cases for `pydantic_ai._framing.resembles_frame`, which decides whether text from a user, a tool or a
file looks like one of the frames the framework writes (`<system>`, `<pyai:context>`, `<assistant_thinking>` and so
on). When it does, `prepare_messages` adds the lookalike note.

- `resembles_frame.json`: text the detector must catch, including the evasions: invisible characters, look-alike
  letters, small capitals, HTML entities, full-width brackets, and closers that could end a frame early.
- `does_not_resemble_frame.json`: text it must leave alone, such as ordinary HTML, JSX `ref` attributes, other tags that
  share a prefix, and the plain spellings of the data tags.

They are the contract for any other implementation of the detector, including a port to another language: it must give
the same answer on every case. `tests/test_framing.py` runs them against the Python one.

Each case is an object:

- `id`: the pytest id; unique within the file.
- `text`: the input. Non-ASCII characters are written as `\u` escapes, so invisible ones show up in a diff.
- `note` (optional): why the case is there.

Add a new case here, never as an inline list in a test. Behaviour that needs setup, such as a tag registered at runtime
or the linear-time scan, stays in its own test in `tests/test_framing.py`.

Benign XML that opens a system-voice tag, such as `<system>`, still counts as a lookalike: the note is harmless, and
the text itself reaches the model byte-for-byte.
