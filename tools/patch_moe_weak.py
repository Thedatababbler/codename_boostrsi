"""Mark the GLIBC_2.29 version need of vLLM's _moe_C.abi3.so as weak (VER_FLG_WEAK), after its only user (log2) had
its symbol version cleared; the loader then binds log2 to EL8's libm (same function). Original kept as .orig."""
import re, struct, subprocess, sys
L = sys.argv[1]
sec = subprocess.run(["readelf", "-SW", L], capture_output=True, text=True).stdout
m = re.search(r"\.gnu\.version_r\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)", sec)
off = int(m.group(1), 16)
ver = subprocess.run(["readelf", "-VW", L], capture_output=True, text=True).stdout
part = ver.split("Version needs section")[1]
hits = re.findall(r"(0x[0-9a-f]+):\s+Name: GLIBC_2\.29\s+Flags: (\S+)", part)
print("entries", hits)
b = bytearray(open(L, "rb").read())
for o, _ in hits:
    p = off + int(o, 16)
    vna_hash, vna_flags = struct.unpack_from("<IH", b, p)
    struct.pack_into("<H", b, p + 4, vna_flags | 0x2)
    print("patched at", hex(p), "hash", hex(vna_hash))
open(L, "wb").write(b)
