"""Optional Linux server resource sampling; explicit PID, no sudo or GPU model load."""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def process(pid):
    root=Path("/proc")/str(pid)
    stat=(root/"stat").read_text().rsplit(")",1)[1].split()
    status=dict(line.split(":",1) for line in (root/"status").read_text().splitlines() if ":" in line)
    return {"start_ticks":int(stat[19]),"cpu_seconds":(int(stat[11])+int(stat[12]))/os.sysconf("SC_CLK_TCK"),
            "rss_kib":int(status["VmRSS"].split()[0]),"threads":int(status["Threads"])}


def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r=subprocess.run(["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3,check=True)
        return [line.split(", ") for line in r.stdout.splitlines()]
    except (subprocess.SubprocessError,OSError):
        return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pid",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--interval",type=float,default=1)
    p.add_argument("--seconds",type=int,default=120)
    p.add_argument("--gpu",action="store_true")
    a=p.parse_args()
    if a.pid<1 or not 0.2<=a.interval<=60 or not 1<=a.seconds<=86400:
        p.error("Invalid sampling bounds")
    prev=process(a.pid)
    start=last=time.monotonic()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:
        while time.monotonic()-start<a.seconds:
            time.sleep(a.interval)
            now=time.monotonic()
            cur=process(a.pid)
            if cur["start_ticks"]!=prev["start_ticks"]:
                raise RuntimeError("PID reused")
            row={"unix_seconds":time.time(),"pid":a.pid,**cur,
                 "cpu_percent_one_core":100*(cur["cpu_seconds"]-prev["cpu_seconds"])/(now-last),
                 "gpu_device_rows":gpu() if a.gpu else None}
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
            prev,last=cur,now


if __name__=="__main__":
    main()
