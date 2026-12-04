"""Sample host + GPU (GTT / VRAM) memory every 0.5 s to a CSV: unix_ts, host_used_bytes (MemTotal - MemAvailable),
gtt_used, vram_used (amdgpu sysfs, summed over cards; -1 if absent)."""
import glob, sys, time
out = sys.argv[1]


def meminfo():
    d = {}
    with open("/proc/meminfo", encoding = "utf-8") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) * 1024
    return d["MemTotal"] - d["MemAvailable"]


def sysfs(name):
    vals = []
    for p in glob.glob(f"/sys/class/drm/card*/device/{name}"):
        try:
            vals.append(int(open(p, encoding = "utf-8").read().strip()))
        except Exception:
            pass
    return sum(vals) if vals else -1


with open(out, "w", encoding = "utf-8") as fh:
    fh.write("ts,host_used,gtt_used,vram_used\n")
    while True:
        fh.write(f"{time.time():.1f},{meminfo()},{sysfs('mem_info_gtt_used')},{sysfs('mem_info_vram_used')}\n")
        fh.flush()
        time.sleep(0.5)
