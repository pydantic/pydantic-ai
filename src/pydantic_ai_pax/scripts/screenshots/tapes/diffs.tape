# /diffs review browser with review checkpoints and inline line-anchored notes.
Source tapes/common.tape
Output shots/diffs.txt
Hide
Type 'pax-demo' Enter
Wait+Screen /\| ready/
Ctrl+L
Type 'Add a --units flag for Fahrenheit' Enter
Wait+Screen /All three tests still\s+pass/
Wait+Screen /\| ready/
Type '/diffs' Enter
Wait+Screen /Pax > Diffs/
Down 5
Ctrl+N
Type 'Add a unit test covering --units f.' Enter
Wait+Screen /Note: Add a unit test/
Show
Sleep 1s
Screenshot shots/diffs.png
Hide
Escape
Wait+Screen /Added 1 review note/
Ctrl+D
