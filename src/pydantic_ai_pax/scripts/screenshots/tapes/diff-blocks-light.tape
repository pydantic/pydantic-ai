# TEMPORARY tape for PR #17055: transcript diff with display.diff_blocks.
Source tapes/common.tape
Set Height 1800
Output shots/diff-blocks-light.txt
Hide
Type 'pax-demo' Enter
Wait+Screen /\| ready/
Type '/set display.theme github_light' Enter
Wait+Screen /Saved display\.theme/
Type '/set display.diff_blocks true' Enter
Wait+Screen /Saved display\.diff_blocks/
Type 'Add a --units flag for Fahrenheit' Enter
Wait+Screen /round\(celsius/
Show
Sleep 1s
Screenshot shots/diff-blocks-light.png
Hide
Ctrl+D
