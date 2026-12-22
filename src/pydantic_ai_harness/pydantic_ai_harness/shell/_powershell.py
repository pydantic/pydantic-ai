"""The PowerShell side of `Job`, for a `'windows'` workspace, which has no `sh`, `setsid` or `kill`.

The launcher writes the command to `command.ps1` and the wrapper to `supervisor.ps1` in the job directory,
and starts the wrapper as a hidden PowerShell of its own. Each script reaches its PowerShell as a file, not
on the command line, where antivirus software flags an `-EncodedCommand` launch. The wrapper publishes
`status.json` as the `sh` one does, runs the command, copies its output into the log files byte for byte,
and publishes the exit code when it ends. Stopping a job runs `stop.ps1`, which ends the wrapper's process
tree with `taskkill`.
"""

from __future__ import annotations

import re

from pydantic_ai.workspaces.windows import powershell_script

MISSING_PROCESS = 128
"""`taskkill`'s exit status when no process has the PID."""

KILLED = 1
"""The exit code a stop publishes for a job `taskkill` ended, which `taskkill /F` gives it."""


_SINGLE_QUOTES = re.compile("['\u2018\u2019\u201a\u201b]")
"""The characters that end a PowerShell single-quoted string: `'` and the typographic single quotes."""


def literal(value: str) -> str:
    """`value` as a PowerShell string literal.

    PowerShell also ends a single-quoted string at a typographic single quote (U+2018 to U+201B), so those are
    doubled along with `'`.
    """
    return "'" + _SINGLE_QUOTES.sub(r'\g<0>\g<0>', value) + "'"


_PUBLISH = """function Publish($code, $owner = $PID) {
  $tmp = Join-Path $dir 'status.tmp'
  [IO.File]::WriteAllText($tmp, ('{"pid": ' + $owner + ', "exit_code": ' + $code + '}'))
  # A reader holding `status.json` open makes the replace fail for a moment, so it is retried.
  for ($try = 0; $try -lt 100; $try++) {
    try { Move-Item -LiteralPath $tmp -Destination (Join-Path $dir 'status.json') -Force -ErrorAction Stop; return }
    catch { Start-Sleep -Milliseconds 20 }
  }
}
"""
"""Publish `status.json` for the job in `$dir`: the exit code `$code` of process `$owner`, the wrapper by default."""

_WRAPPER = (
    _PUBLISH
    + """Publish 'null'
$handle = Join-Path $dir 'handle'
$launcher = [int][IO.File]::ReadAllText((Join-Path $dir 'launcher'))
while (-not (Test-Path -LiteralPath $handle)) {
  if (-not (Get-Process -Id $launcher -ErrorAction Ignore) -and -not (Test-Path -LiteralPath $handle)) { Publish 143; exit 143 }
  Start-Sleep -Milliseconds 100
}
if (Test-Path -LiteralPath (Join-Path $dir 'stop')) { Publish 143; exit 143 }
function Open-Log($name) {
  $stream = [IO.FileStream]::new((Join-Path $dir $name), 'Open', 'Write', 'ReadWrite, Delete')
  $null = $stream.Seek(0, 'End')
  $stream
}
function Add-Clear {
  $clears = [IO.File]::Open((Join-Path $dir 'log_clears'), 'Append', 'Write', 'ReadWrite, Delete')
  $clears.WriteByte(120)
  $clears.Dispose()
}
function Clear-Logs {
  $notice = [Text.Encoding]::UTF8.GetBytes("[Log exceeded max_log_bytes=$limit; earlier output was cleared.]`n")
  foreach ($stream in $logs.Values) {
    if ($stream.Length -gt $limit -and $stream.Length -gt $notice.Length) {
      Add-Clear
      $stream.SetLength(0)
      $stream.Position = 0
      $stream.Write($notice, 0, $notice.Length)
      $stream.Flush()
      Add-Clear
    }
  }
}
$start = [Diagnostics.ProcessStartInfo]::new((Get-Process -Id $PID).Path)
$start.Arguments = '-NoLogo -NoProfile -NonInteractive -Command "& ([ScriptBlock]::Create([IO.File]::ReadAllText(''{0}'')))"' -f `
  ((Join-Path $dir 'command.ps1') -replace '[''\\u2018-\\u201b]', '$0$0')
$start.WorkingDirectory = $cwd
$start.UseShellExecute = $false
$start.RedirectStandardInput = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
$process = [Diagnostics.Process]::Start($start)
# `exit $null` would exit 0, which the launcher reports as a command that passed.
if ($null -eq $process) { Publish 1; exit 1 }
$process.StandardInput.Close()
$logs = @{}
$pipes = @(@{ source = $process.StandardOutput.BaseStream; log = $out }, @{ source = $process.StandardError.BaseStream; log = $err })
foreach ($pipe in $pipes) {
  if (-not $logs.ContainsKey($pipe.log)) { $logs[$pipe.log] = Open-Log $pipe.log }
  $pipe.buffer = [byte[]]::new(65536)
  $pipe.read = $pipe.source.ReadAsync($pipe.buffer, 0, $pipe.buffer.Length)
}
$check = [DateTime]::UtcNow.AddSeconds($interval)
while ($open = @($pipes | Where-Object { $_.read })) {
  $null = [Threading.Tasks.Task]::WaitAny([Threading.Tasks.Task[]]@($open | ForEach-Object { $_.read }), 250)
  foreach ($pipe in $open) {
    if (-not $pipe.read.IsCompleted) { continue }
    try { $count = $pipe.read.Result } catch { $count = 0 }
    if ($count -le 0) { $pipe.read = $null; continue }
    $stream = $logs[$pipe.log]
    $stream.Write($pipe.buffer, 0, $count)
    $stream.Flush()
    $pipe.read = $pipe.source.ReadAsync($pipe.buffer, 0, $pipe.buffer.Length)
  }
  if ($limit -and [DateTime]::UtcNow -ge $check) { Clear-Logs; $check = [DateTime]::UtcNow.AddSeconds($interval) }
}
# Once more for the output since the last check, so a finished job's logs end within the limit.
if ($limit) { Clear-Logs }
foreach ($stream in $logs.Values) { $stream.Dispose() }
$process.WaitForExit()
$code = $process.ExitCode
# `exit $null` would exit 0, a pass: a process that left no exit code counts as a failure.
if ($null -eq $code) { $code = 1 }
Publish $code
exit $code
"""
)
"""The job's supervisor, given `$dir`, `$cwd`, the logs `$out` and `$err`, the log limit `$limit` (`0` for none),
and the seconds between log checks `$interval`.

It waits for the launcher to publish `handle`, like the `sh` wrapper, and never starts the command when its launcher
died first or a `stop` file appeared. It copies the command's output into the logs itself, so it can empty a log past the
limit the way the `sh` watcher does, notice and `log_clears` bytes included: a log another process writes keeps
that process's offset, so emptying it would leave the earlier bytes as zeros. The command reads `command.ps1` as
text rather than running it as a script file, so no execution policy applies to it.
"""

_LAUNCHER = """try {
  New-Item -ItemType Directory -Force -Path (Split-Path -LiteralPath $dir) -ErrorAction Stop | Out-Null
  # Without `-Force`, so of two launches that claim the same directory, only one creates it.
  New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
# `claimed` is the word `Job.launch` looks for (`_jobs._CLAIMED`).
} catch { if ($exclusive -and (Test-Path -LiteralPath $dir)) { [Console]::Out.Write('claimed') }; exit 125 }
# Owner-only, before any job file is written, as `umask 077` makes the `sh` side's: the command and its output
# may hold secrets, and a checkout's own ACL can let other local users read it.
try {
  $acl = [Security.AccessControl.DirectorySecurity]::new()
  $acl.SetAccessRuleProtection($true, $false)
  $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
    [Security.Principal.WindowsIdentity]::GetCurrent().User, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
  Set-Acl -LiteralPath $dir -AclObject $acl -ErrorAction Stop
} catch { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction Ignore; exit 125 }
foreach ($log in $logs) { [IO.File]::WriteAllBytes((Join-Path $dir $log), [byte[]]@()) }
[IO.File]::WriteAllText((Join-Path $dir 'command.ps1'), $script, [Text.UTF8Encoding]::new($true))
[IO.File]::WriteAllText((Join-Path $dir 'supervisor.ps1'), $supervisor, [Text.UTF8Encoding]::new($true))
# Held open for reading until this launcher exits, which is as long as it waits for a verdict: Windows refuses to write,
# delete or rename over a file held without `FileShare.Write`, so the wrapper reads the scripts written above.
$held = @()
foreach ($file in @(@('command.ps1', $script), @('supervisor.ps1', $supervisor))) {
  $stream = [IO.FileStream]::new((Join-Path $dir $file[0]), 'Open', 'Read', 'Read')
  $held += $stream
  $text = [IO.StreamReader]::new($stream, [Text.UTF8Encoding]::new($true), $true, 1024, $true).ReadToEnd()
  # Case-sensitive: `-ne` ignores case, and a case-only edit can change what a script does.
  if ($text -cne $file[1]) {
    foreach ($open in $held) { $open.Dispose() }
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction Ignore
    exit 125
  }
}
[IO.File]::WriteAllText((Join-Path $dir 'launcher'), "$PID")
$wrapper = Start-Process -FilePath (Get-Process -Id $PID).Path -WindowStyle Hidden -PassThru -ArgumentList (
  '-NoLogo -NoProfile -NonInteractive -Command "& ([ScriptBlock]::Create([IO.File]::ReadAllText(''{0}'')))"' -f `
  ((Join-Path $dir 'supervisor.ps1') -replace '[''\\u2018-\\u201b]', '$0$0'))
# Read before the wrapper can exit: `ExitCode` of a `Start-Process -PassThru` process is empty without an open handle.
$null = $wrapper.Handle
while (-not (Test-Path -LiteralPath (Join-Path $dir 'status.json'))) { Start-Sleep -Milliseconds 100 }
# Its start time tells the wrapper from a later process that reuses its PID, which Windows does soon.
[IO.File]::WriteAllText((Join-Path $dir 'wrapper.started'), "$($wrapper.StartTime.ToFileTimeUtc())")
[IO.File]::WriteAllText((Join-Path $dir 'stop.ps1'), $stop, [Text.UTF8Encoding]::new($true))
# Last, and renamed into place: the handle is the wrapper's signal to start the command, so a command never runs
# without the complete handle a retry attaches to. A scanner holding the new file open can refuse the rename a moment.
# Printed first, so nothing the started command writes into this launcher's output can come before it.
[Console]::Out.Write("$($wrapper.Id) -")
$handle = Join-Path $dir 'handle'
for ($try = 0; -not (Test-Path -LiteralPath $handle); $try++) {
  # A word after the handle makes the launch fail, rather than read as a command that exited 125.
  if ($try -eq 100) { [Console]::Out.Write("`nunpublished`n"); exit 125 }
  try {
    [IO.File]::WriteAllText("$handle.tmp", "$($wrapper.Id) -")
    Move-Item -LiteralPath "$handle.tmp" -Destination $handle -ErrorAction Stop
  } catch { Start-Sleep -Milliseconds 20 }
}
if ($wait) {
  # The wrapper's own exit code, which `Job.launch` reads from this script's exit status like the `sh` launcher's.
  if ($wrapper.WaitForExit([int]($wait * 1000))) {
    $code = $wrapper.ExitCode
    # As in the wrapper: `exit $null` would exit 0, so a wrapper that left no exit code counts as a failure.
    if ($null -eq $code) { $code = 1 }
    exit $code
  }
  [Console]::Out.Write("`ndetached`n")
  exit 124
}
"""
"""Create the job directory, write the command and the wrapper to it, start the wrapper, and print `<pid> -`.

Like the `sh` launcher, an exclusive launch exits 125 when it cannot create the directory, after printing
`claimed` when it exists already, exits 125 when it cannot publish `handle`, and it returns once the wrapper has
published its status. The `-` says there is no process group to signal: `Job.kill` ends the wrapper's process tree
instead.
"""


def launch_script(
    directory: str,
    cwd: str,
    command: str,
    *,
    exclusive: bool,
    combined: bool,
    log_limit: int | None,
    interval: float,
    wait: float,
) -> str:
    """The PowerShell that launches `command` as a job in `directory`, starting in `cwd`."""
    stdout_log, stderr_log = ('output.log', 'output.log') if combined else ('stdout.log', 'stderr.log')
    wrapper = (
        f'$dir = {literal(directory)}\n$cwd = {literal(cwd)}\n'
        f'$out = {literal(stdout_log)}\n$err = {literal(stderr_log)}\n'
        f'$limit = {log_limit or 0}\n$interval = {interval:g}\n' + _WRAPPER
    )
    logs = ', '.join(literal(log) for log in dict.fromkeys((stdout_log, stderr_log)))
    return (
        f'$dir = {literal(directory)}\n$exclusive = ${str(exclusive).lower()}\n$logs = @({logs})\n$wait = {wait:g}\n'
        f'$script = {literal(powershell_script(command))}\n$supervisor = {literal(wrapper)}\n'
        f'$stop = {literal(stop_script(directory))}\n' + _LAUNCHER
    )


def read_script(path: str, offset: int, length: int) -> str:
    """PowerShell printing, in base64, up to `length` bytes of `path` from `offset`; it exits 66 when `path` is missing.

    Like the `sh` side, it reads only those bytes, whatever the log's size, and exits 67 when the log is unreadable.
    """
    return f"""$path = {literal(path)}
if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {{ exit 66 }}
try {{ $file = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite, Delete') }}
catch {{ if (Test-Path -LiteralPath $path) {{ exit 67 }}; exit 66 }}
try {{
  $null = $file.Seek({offset}, 'Begin')
  $buffer = [byte[]]::new([Math]::Min({length}, [Math]::Max(0, $file.Length - {offset})))
  $read = 0
  while ($read -lt $buffer.Length) {{
    $count = $file.Read($buffer, $read, $buffer.Length - $read)
    if ($count -eq 0) {{ break }}
    $read += $count
  }}
}} finally {{ $file.Dispose() }}
[Console]::Out.Write([Convert]::ToBase64String($buffer, 0, $read))"""


def liveness_script(pid: int, started: int | None) -> str:
    """PowerShell that exits 0 only while the process with `pid` still has the start time `started`."""
    if started is None:
        return f'if (Get-Process -Id {pid} -ErrorAction Ignore) {{ exit 0 }} else {{ exit 1 }}'
    return (
        f'$started = {started}\n'
        f'try {{ $current = "$((Get-Process -Id {pid} -ErrorAction Stop).StartTime.ToFileTimeUtc())" }} catch {{ exit 1 }}\n'
        'if ($current -eq "$started") { exit 0 } else { exit 1 }'
    )


def stop_script(directory: str) -> str:
    """PowerShell that stops the job in `directory`, as `stop.ps1` there does for a model's `shell` command.

    It ends the wrapper's process tree with `taskkill`, but only while the wrapper's PID has the start time the
    launcher recorded: a wrapper that died without its status leaves its PID free, and Windows soon gives it to
    another process. `taskkill /F` gives the wrapper no chance to publish, so this publishes `KILLED` for it, and
    the job's status file never reads as running after a stop.
    """
    return f"""$dir = {literal(directory)}
{_PUBLISH}[IO.File]::WriteAllText((Join-Path $dir 'stop'), '')
$wrapper = [IO.File]::ReadAllText((Join-Path $dir 'handle')).Split(' ')[0]
$started = [IO.File]::ReadAllText((Join-Path $dir 'wrapper.started'))
try {{ $current = "$((Get-Process -Id $wrapper -ErrorAction Stop).StartTime.ToFileTimeUtc())" }} catch {{ $current = $null }}
if ($current -eq $started) {{
  taskkill /T /F /PID $wrapper | Out-Null
  if ($LASTEXITCODE -notin 0, {MISSING_PROCESS}) {{ exit $LASTEXITCODE }}
}}
if ([IO.File]::ReadAllText((Join-Path $dir 'status.json')) -match '"exit_code": null') {{ Publish {KILLED} $wrapper }}
exit 0"""
