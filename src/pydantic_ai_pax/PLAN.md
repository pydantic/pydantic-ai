# Tell Pax users when a turn uses its last allowed request

For [#16702](https://github.com/pydantic/pydantic-ai/issues/16702).

Pax adds the wrap-up marker before the model answers. With `run.request_limit = 1`, a model can answer “What is 2 + 2?” correctly on its only request. The same marker appears when an agent has to summarize partial work.

## Proposed behavior

After a successful answer, check `wrapped_up_by(result.new_messages()) == 'request_limit'` and show this notice once:

> Pax used the final request allowed by `run.request_limit` to wrap up. If work remains, send another prompt to continue.

Show the notice in the interactive transcript. For `pax -p`, write it to stderr so scripts can still read the answer from stdout in text or JSON mode. Keep exit status 0 when Pax delivers an answer, since the marker also appears on successful completion.

## Regression cases

Extend the offline `FunctionModel` tests in `tests/pax/test_request_limit.py`.

- Complete a one-request calculation and wrap up a longer tool loop. Both should show the notice once after the answer.
- Check the interactive transcript and capture both headless streams. Verify the exact text or JSON answer on stdout, the notice on stderr and exit status 0.
- Finish early, resume after a capped turn or wrap up for another limit. None should show a request-limit notice.
- Cancel the last request or raise an exception during it. Check the cancellation or error path without a completion notice.
