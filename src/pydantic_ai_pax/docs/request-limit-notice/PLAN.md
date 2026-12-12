# Tell Pax users when a turn uses its last allowed request

For [#16702](https://github.com/pydantic/pydantic-ai/issues/16702).

On the last allowed model request, Pax disables tools and asks the model to answer with what it has so far. The user gets that answer and can reasonably think the agent finished everything they asked for.

## Proposed behavior

After the answer, show this notice once when `wrapped_up_by(result.new_messages()) == 'request_limit'`:

> Pax reached `run.request_limit` and used the last request to wrap up. Send another prompt to continue.

Show the notice in the interactive transcript. For `pax -p`, write it to stderr so that stdout still contains just the answer, including in JSON output mode. Check the current turn's messages so that resuming a conversation does not repeat an earlier notice.

I propose keeping exit status 0 when Pax delivers an answer. The existing headless regression test already asserts this behavior. Should a script instead get a distinct exit status for this case?

## Verification

Extend the existing `FunctionModel` tests in `tests/pax/test_request_limit.py` to check the transcript, stderr, stdout and exit status. Exercise a normal turn after a capped turn in the same session, plus a wrap-up caused by another limit. Only the turn capped by the request limit should display this notice.
