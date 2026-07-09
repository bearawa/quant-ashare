# Make QuantAdvisor/QuantReview bulletproof: run ASAP if missed + wake PC from sleep
$s = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -WakeToRun `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -RestartCount 2 `
    -RestartInterval (New-TimeSpan -Minutes 5)

foreach ($t in 'QuantAdvisor','QuantReview') {
    try {
        Set-ScheduledTask -TaskName $t -Settings $s | Out-Null
        $ts = Get-ScheduledTask -TaskName $t
        Write-Output ("{0}: StartWhenAvailable={1} WakeToRun={2} RestartCount={3}" -f `
            $t, $ts.Settings.StartWhenAvailable, $ts.Settings.WakeToRun, $ts.Settings.RestartCount)
    } catch {
        Write-Output ("{0} FAILED: {1}" -f $t, $_.Exception.Message)
    }
}
