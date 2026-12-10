# TEMPORARY tape for PR #17055: transcript diff with display.diff_blocks.
Source tapes/common.tape
Set Height 1800
Output shots/diff-blocks-off.txt
Hide
Type 'pax-demo' Enter
Wait+Screen /\| ready/
Type 'Add a --units flag for Fahrenheit' Enter
Wait+Screen /round\(celsius/
Show
Sleep 1s
Screenshot shots/diff-blocks-off.png
Hide
Ctrl+D
