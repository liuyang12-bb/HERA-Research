param(
    [string] $Destination = 'upstream/rubick',
    [string] $Source = 'https://github.com/AlibabaPAI/reconfigurable-dl-scheduler.git'
)

$ErrorActionPreference = 'Stop'
$pin = '80e85248c65c1ae231e2cf8bbfe0918b7af45c98'
$destinationPath = [IO.Path]::GetFullPath($Destination)
if ((Test-Path -LiteralPath $destinationPath) -and
    (Get-ChildItem -Force -LiteralPath $destinationPath | Select-Object -First 1)) {
    throw "Expected an empty destination: $destinationPath"
}

git -c core.longpaths=true clone --no-checkout --single-branch --branch main $Source $destinationPath
if ($LASTEXITCODE -ne 0) { throw 'Rubick clone failed' }
git -C $destinationPath update-ref --no-deref HEAD $pin
if ($LASTEXITCODE -ne 0) { throw 'Pinned commit is unavailable' }

$excluded = @(
    'artifact/73_cluster_experiment/log/BP_2025-03-08_05:07:05.log',
    'artifact/73_cluster_experiment/log/Base_2025-03-08_05:06:04.log',
    'artifact/73_cluster_experiment/log/MT_2025-03-08_05:07:51.log'
)
$incompatible = @(git -C $destinationPath ls-tree -r --name-only $pin |
    Where-Object { $_ -match '[<>:*?|]' })
if ($LASTEXITCODE -ne 0 -or (Compare-Object $excluded $incompatible)) {
    throw 'Unexpected Windows-incompatible paths at the Rubick pin'
}
git -C $destinationPath config core.longpaths true
if ($LASTEXITCODE -ne 0) { throw 'Cannot configure long paths' }
git -C $destinationPath config core.sparseCheckout true
if ($LASTEXITCODE -ne 0) { throw 'Cannot configure sparse checkout' }
git -C $destinationPath config core.sparseCheckoutCone false
if ($LASTEXITCODE -ne 0) { throw 'Cannot configure sparse checkout patterns' }
$sparsePatterns = Join-Path $destinationPath '.git/info/sparse-checkout'
[IO.File]::WriteAllLines($sparsePatterns, @('/*', '!/artifact/73_cluster_experiment/log/*'))

# Prepare the index in memory/disk without checking out invalid Windows pathnames.
git -C $destinationPath -c core.protectNTFS=false -c core.sparseCheckout=false read-tree --reset $pin
if ($LASTEXITCODE -ne 0) { throw 'Cannot prepare the pinned index' }
git -C $destinationPath -c core.protectNTFS=false -c core.sparseCheckout=false update-index --skip-worktree -- $excluded
if ($LASTEXITCODE -ne 0) { throw 'Cannot mark the three archive logs as skipped' }

$skipped = @(git -C $destinationPath ls-files -t | Where-Object { $_ -match '^S ' } |
    ForEach-Object { $_.Substring(2) })
if ($LASTEXITCODE -ne 0 -or (Compare-Object $excluded $skipped)) {
    throw 'Refusing checkout with mismatched skip-worktree entries'
}
git -C $destinationPath checkout-index -a
if ($LASTEXITCODE -ne 0) { throw 'Cannot check out the compatible files' }
$status = git --no-optional-locks -C $destinationPath status --porcelain
if ($LASTEXITCODE -ne 0 -or $status) { throw 'Rubick checkout is not clean' }
