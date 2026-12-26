# Keeps Windows from sleeping while this runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$t = Add-Type -MemberDefinition $sig -Name Pwr -Namespace W -PassThru
while ($true) { [void]$t::SetThreadExecutionState([uint32]"0x80000001"); Start-Sleep -Seconds 50 }
