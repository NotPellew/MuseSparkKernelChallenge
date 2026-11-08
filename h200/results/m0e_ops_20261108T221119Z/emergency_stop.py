"""Independent fuse: HOLD_START restoration, fetch-before-stop, and every command clipped to S+1800.
Not invoked by desk fixtures against any real VM. No credential material is read or transferred here.
"""
import argparse
import shutil
import sys
from pathlib import Path
import bounded
import stop_plan as SP

def execute(root, ops, start_epoch):
    deadline = start_epoch + SP.CONFIRM_END
    try:
        shutil.copy2(ops/'hold_original', root/'h200/HOLD_START')
        assert (ops/'hold_original').read_bytes() == (root/'h200/HOLD_START').read_bytes()
    except Exception as exc:
        message=('CRITICAL HOLD_START_RESTORE_FAILED: '+type(exc).__name__+'; FETCH/STOP/STATUS CONTINUE\n').encode()
        try:
            with (ops/'emergency_stop.log').open('ab') as log:log.write(message)
        except Exception:pass
        try:print(message.decode().strip(),file=sys.stderr,flush=True)
        except Exception:pass
    commands = [('date', ['date','-u'], 1),
                ('fetch', ['bash', str(ops/'fuse_fetch.sh')], SP.FUSE_FETCH_TIMEOUT),
                ('stop', ['bash', str(root/'h200/vmctl.sh'),'stop'], SP.FUSE_STOP_TIMEOUT),
                ('status', ['bash', str(root/'h200/vmctl.sh'),'status'], SP.FUSE_STATUS_TIMEOUT)]
    for label,args,cap in commands:
        rc,out,err = bounded.run(args, cap, deadline=deadline)
        # Diagnostic I/O, like HOLD_START restoration, must not suppress a later stop command.
        try:
            with (ops/'emergency_stop.log').open('ab') as log:
                log.write((label+' rc='+str(rc)+'\n').encode()+out+err)
        except Exception:pass
    # No trailing date/systemctl command after the last bounded status read.

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('root',type=Path); ap.add_argument('ops',type=Path); ap.add_argument('start_epoch',type=int)
    a=ap.parse_args(); execute(a.root,a.ops,a.start_epoch)
if __name__=='__main__': main()
