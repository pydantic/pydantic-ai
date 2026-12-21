# Automatic compaction: the running row, the finished row, and its summary expanded.
Source tapes/common.tape
Output shots/compaction.txt
Hide
Type 'pax-demo' Enter
Wait+Screen /\| ready/
Type '/auto-compact 500' Enter
Sleep 1s
Type 'Add a --units flag for Fahrenheit' Enter
Wait+Screen /All three tests still\s+pass/
Wait+Screen /\| ready/
Type 'Explain how a forecast is fetched' Enter
Wait+Screen@20ms /Compacting history/
Screenshot shots/compaction-running.png
Wait+Screen /tests run offline/
Wait+Screen /\| ready/
Sleep 1s
Show
Screenshot shots/compaction-done.png
Hide
Ctrl+O
Sleep 1s
Show
Screenshot shots/compaction-expanded.png
Hide
Ctrl+D
