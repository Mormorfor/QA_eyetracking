# Moves the restructure-era docs into docs\archive\restructure\. Moves only; deletes nothing.
#
# Run once, from the repo root (the folder that holds CLAUDE.md):
#   powershell -ExecutionPolicy Bypass -File docs\archive\move-old-docs.ps1
#
# Afterwards `git status` shows the old paths as deleted and the new ones as untracked.
# Staging both (for example `git add -A docs`) records them as renames.

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath 'CLAUDE.md') -or -not (Test-Path -LiteralPath 'docs\archive\README.md')) {
    throw 'Run this from the repo root: the folder that holds CLAUDE.md and docs\.'
}

$dest  = 'docs\archive\restructure'
$items = @(
    'docs\restructure-map.md',
    'docs\done_before_restructure.md',
    'docs\todo_after_restructure.md',
    'docs\todo.md',
    'docs\todo-quick.md',
    'docs\decisions'
)

# Check everything first, so that nothing moves unless everything can.
foreach ($item in $items) {
    if (-not (Test-Path -LiteralPath $item)) { throw "Not found: $item. Nothing was moved." }
    $target = Join-Path $dest (Split-Path $item -Leaf)
    if (Test-Path -LiteralPath $target) { throw "Already exists: $target. Nothing was moved." }
}

New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach ($item in $items) {
    Move-Item -LiteralPath $item -Destination $dest
    Write-Host "moved  $item  ->  $dest\$(Split-Path $item -Leaf)"
}
Write-Host 'Done. Nothing was deleted.'
