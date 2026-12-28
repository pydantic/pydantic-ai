# The /set menu, searched: each setting with its value, default, and description.
Source tapes/common.tape
Output shots/set.txt
Hide
Type 'pax-demo' Enter
Wait+Screen /\| ready/
Type '/set' Enter
Wait+Screen /search:/
Type '/display.'
Sleep 500ms
Show
Sleep 1s
Screenshot shots/set.png
Hide
Escape
Hide
Ctrl+D
