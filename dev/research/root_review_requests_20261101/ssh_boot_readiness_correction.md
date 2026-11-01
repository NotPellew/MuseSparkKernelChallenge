# SSH boot-readiness correction for next owned attempt

Recorded 2026-11-01T02:18:00.305035+00:00. The02:07cloudattempt queuedZEROjobs, syncednosources and attemptednopacket. Sources/seals/OUTs remainfirst-use; preserves h200/results/testfirst_followup_20261101T0205Z_control/.

MEASURED: readinessloop overlapped start; lastprobe was~30s aftervmctl returned. Firstsuccessful priorboot SSH greeting was00:57:43UTC, afterearlierconnectiontimeouts. Newattempt'saddress/alias matched89.169.102.33. Authentication/key/network/guestcause remainsUNKNOWN; don'tassertbrokenSSHfromthisshortwindow.

Next attempt MUST await actual vmctl start command's rc0 completion BEFORE starting a fresh monotonic600s readinessbudget. Perprobe SSH timeout<=15s (ConnectTimeout8/BatchModeyes/ConnectionAttempts1), retainfullstdout/stderr+UTCstart/end/rc, retry ONLYthese read-only SSHchecks with5s gaps inside600s. Noearlyterminalnetworkfailure at30s; no secondVMstart. Successfulremotecommand/hostname/uptime needed beforeup/sync. Knownauthentication/host-key/config denial isterminal(notcapacityretry); noautomatickeychange/bypass. IfcloudreportsSTOPPING/STOPPEDorbudget600expires, stop/HOLD/preserve; actualcause mayremainUNKNOWN. Eachtoolyield<=60s; ownoperationreadinesschecksarenotmodel/delegatepolling. Useindependentlocalstopfusebeforestart+HOSTtimer/containerteardownafterreadiness.

Current nexteligibility03:07:04UTC, oneattempt/hour. StandingGOstrictprice<2/noidle; oldMondayexpiry superseded. Newcanary/currentcontainer/CUDA13physicalidentity required. Rootwillchoosecache/defaultCUDA_HOMEspellingonlywhenphysicallysame13.0nvcc; currentfailed3packetsnotrescued/numericalresultnotfabricated.
