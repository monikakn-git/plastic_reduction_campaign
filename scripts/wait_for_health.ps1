param(
    [Parameter(Mandatory = $true)][string]$Url,
    [int]$TimeoutSeconds = 360
)

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

while ((Get-Date) -lt $deadline) {
    try {
        $response = Invoke-WebRequest -Uri $Url -Method Get -TimeoutSec 15 -UseBasicParsing
        if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 400) {
            Write-Output "Health check passed: $Url"
            exit 0
        }
    } catch {
        Write-Output "Waiting for service health: $($_.Exception.Message)"
    }
    Start-Sleep -Seconds 10
}

Write-Error "Service did not become healthy within $TimeoutSeconds seconds: $Url"
exit 1
