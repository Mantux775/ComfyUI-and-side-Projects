<#
  Stops a running Jeveration-Test (before an update or uninstall): asks every app on the ports 8134 to 8143 whether it
  is Jeveration-Test and tells it to quit. Quitting also stops its hidden ComfyUI. Only ASCII in this file.
#>
$ProgressPreference = "SilentlyContinue"
foreach ($port in 8134..8143) {
    $client = New-Object Net.Sockets.TcpClient
    try {
        # a closed port costs a second per try on Windows: test with a short timeout first
        $wait = $client.BeginConnect("127.0.0.1", $port, $null, $null)
        if (-not $wait.AsyncWaitHandle.WaitOne(300) -or -not $client.Connected) { continue }
    } catch { continue } finally { $client.Close() }
    try {
        $s = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/status" -TimeoutSec 3
        if ($s.app -eq "Jeveration-Test") {
            Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/api/quit" -Body "{}" -ContentType "application/json" -TimeoutSec 5 | Out-Null
            Start-Sleep -Seconds 4
        }
    } catch { }
}
