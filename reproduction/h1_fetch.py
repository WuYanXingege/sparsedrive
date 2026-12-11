"""Stream official nuScenes keyframes and selected CAN ZIP members into the frozen H1 root."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import gzip
import hashlib
from http.client import HTTPSConnection, HTTPException
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from threading import Lock, local
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import zipfile

ASSETS = Path("../reproduction_assets")
ROOT = ASSETS / "pnp_recording_holdout_v1"
DATA = ROOT / "nuscenes"
RUN = Path("work_dirs/pnp_recording_holdout_v1/acquisition")
REPORT = Path("docs/research/pnp_recording_holdout_v1/download_manifest.json")
NET = RUN / "network.jsonl"
MEMBERS = RUN / "members.jsonl"
PLAN = RUN / "object_plan.json"
CF = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/"
S3 = "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/"
ARCHIVES = [f"v1.0-trainval{i:02d}_keyframes.tgz" for i in range(1, 11)]
CHANNELS = {
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "LIDAR_TOP",
}
CAN_FIELDS = {"pose": {"utime", "accel", "rotation_rate", "vel"}, "steeranglefeedback": {"utime", "value"}}
REMAINING_OUTPUT_ALLOWANCE = 1500 * 2**20
RANGE = 2 * 2**20
THREAD = local()


def clock():
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=1)
def budgets():
    record = json.loads((RUN.parent / "start.json").read_text())
    net = min(45 * 2**30, record["network_limit_bytes"])
    floor = max(
        12 * 2**30,
        record["free_floor_bytes"],
        record["first_free_bytes"] - min(6 * 2**30, record["disk_limit_bytes"]),
    )
    return {"network": net, "body": net - 2**30, "floor": floor, "startup_free": record["first_free_bytes"]}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, separators=(",", ":")) + "\n")


def entries(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def archive_md5(name):
    catalog_path = RUN / "official_catalog.json"
    if not catalog_path.exists():
        return None
    source = json.loads(catalog_path.read_text()).get("official_checksum_file", {})
    hashes = dict(line.split()[::-1] for line in source.get("text", "").splitlines() if line.strip())
    return hashes.get(name)


class Meter:
    """Reserve each response before issuing it. A killed request costs its whole reservation on resume."""

    def __init__(self, direct=False, range_bytes=RANGE):
        self.lock = Lock()
        self.direct = direct
        self.range_bytes = range_bytes
        self.received = 0
        self.pending = {}
        self.next_id = 0
        for e in entries(NET):
            i = e["id"]
            self.next_id = max(self.next_id, i + 1)
            if "reserve" in e:
                self.pending[i] = e["reserve"]
            else:
                self.received += e["received"]
                self.pending.pop(i)
        self.uncertain = sum(self.pending.values())

    def open(self, name, start, count, route):
        with self.lock:
            if self.received + sum(self.pending.values()) + count + 2 * 2**20 > budgets()["body"]:
                raise RuntimeError("Network budget exhausted including in-flight and interrupted requests")
            uplink = sampled_host_bytes(live=True)
            if (
                uplink is not None
                and uplink + sum(self.pending.values()) + count + 64 * 2**20 > budgets()["network"]
            ):
                raise RuntimeError("Host uplink budget exhausted including in-flight requests")
            i = self.next_id
            self.next_id += 1
            self.pending[i] = count
            append(
                NET,
                {"id": i, "source": name, "route": route, "start": start, "reserve": count, "utc": clock()},
            )
        return i

    def close(self, i, count, error):
        with self.lock:
            append(NET, {"id": i, "received": count, "error": str(error)[:300] if error else None})
            self.pending.pop(i)
            self.received += count


def read_changing_json(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 9:
                raise
            time.sleep(0.05)


@lru_cache(maxsize=1)
def static_uplink_baseline():
    path = RUN / "host_baseline.json"
    if not path.exists():
        snapshot = read_changing_json(RUN.parent / "volume_samples.json")
        atomic_json(
            path, {k: snapshot[k] for k in ("start_uplink", "initial_metered_body_bytes", "monitor_start")}
        )
    return read_changing_json(path)


def sampled_host_bytes(live=False):
    record = static_uplink_baseline() if live else read_changing_json(RUN.parent / "volume_samples.json")
    bases = record["start_uplink"]
    if not bases:
        if live:
            raise RuntimeError("No starting host uplink counter")
        return None
    transferred = record.get("initial_metered_body_bytes", 0)
    for face, base in bases.items():
        latest = record.get("latest_uplink", {}).get(face, {})
        if live:
            stats = Path("/sys/class/net") / face / "statistics"
            latest = {key: int((stats / key).read_text()) for key in base}
            if any(latest[k] < value for k, value in base.items()):
                raise RuntimeError(f"Host uplink counter reset on {face}")
        transferred += sum(max(0, latest.get(key, value) - value) for key, value in base.items())
    return transferred


def host_bytes_for_report():
    for live in (True, False):
        try:
            return sampled_host_bytes(live=live)
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def watch_service_uplink():
    """Watch this acquisition service's physical budget even if the calling UI disconnects."""
    unit = "sparsedrive-h1-keyframes.service"
    cmd = ["systemctl", "--user"]
    pid = int(subprocess.check_output([*cmd, "show", unit, "-p", "MainPID", "--value"], text=True).strip())
    proc = Path("/proc") / str(pid)
    if not pid or b"reproduction.h1_fetch\x00fetch\x00" not in (proc / "cmdline").read_bytes():
        raise RuntimeError(f"No active H1 acquisition service: {unit}")
    started = (proc / "stat").read_text().split()[21]
    receipt = dict(service=unit, pid=pid, start_utc=clock(), safety_margin_bytes=256 * 2**20)
    path = RUN / "uplink_guard.json"
    static_uplink_baseline()
    tick = 0
    while proc.exists():
        try:
            if (proc / "stat").read_text().split()[21] != started:
                break
        except FileNotFoundError:
            break
        try:
            for attempt in range(5):
                try:
                    consumed = sampled_host_bytes(live=True)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.1)
            receipt["latest_host_bytes"] = consumed
            if consumed + receipt["safety_margin_bytes"] >= budgets()["network"]:
                raise RuntimeError("Host traffic reached the acquisition cutoff")
        except (OSError, RuntimeError) as e:
            receipt.update(end_utc=clock(), halt_reason=str(e))
            atomic_json(path, receipt)
            subprocess.run([*cmd, "stop", unit], check=True)
            return
        if tick % 10 == 0:
            receipt["checked_utc"] = clock()
            atomic_json(path, receipt)
        tick += 1
        time.sleep(1)
    receipt["end_utc"] = clock()
    atomic_json(path, receipt)


def range_response(source, headers, direct):
    if not direct:
        return urlopen(Request(source, headers=headers), timeout=35)
    url = urlsplit(source)
    connection = getattr(THREAD, "connection", None)
    if connection is None or connection.host != url.hostname:
        if connection is not None:
            connection.close()
        connection = HTTPSConnection(url.hostname, timeout=35)
        THREAD.connection = connection
    # A thread owns this connection and reuses it only after the entire response body.
    connection.request("GET", url.path, headers=headers)
    return connection.getresponse()


def count_small_error(response):
    """Account small S3/CloudFront error entities without accepting unbounded fallback bodies."""
    length = response.headers.get("Content-Length", "")
    if not length.isdecimal() or int(length) > 64 * 1024:
        return 0
    total = 0
    try:
        while total < int(length):
            block = response.read1(int(length) - total)
            if not block:
                break
            total += len(block)
    except (OSError, HTTPException):
        pass
    return total


def head(name):
    failures = []
    for base in (CF, S3):
        url = base + name
        try:
            with urlopen(
                Request(url, method="HEAD", headers={"Accept-Encoding": "identity"}), timeout=30
            ) as response:
                n = int(response.headers["Content-Length"])
                etag = response.headers["ETag"]
                if response.status != 200 or n <= 0 or not etag:
                    raise ValueError("Invalid anonymous HEAD metadata")
                return dict(
                    name=name,
                    url=url,
                    bytes=n,
                    etag=etag,
                    modified=response.headers.get("Last-Modified"),
                    checked_utc=clock(),
                    prior_head_failures=failures,
                )
        except (OSError, HTTPException, ValueError) as error:
            failures.append(f"{url}: {error}")
    return dict(name=name, head_failures=failures)


def plan():
    with ThreadPoolExecutor(max_workers=6) as pool:
        objects = list(pool.map(head, ARCHIVES + ["can_bus.zip"]))
    atomic_json(PLAN, objects)
    print([(o["name"], o.get("bytes"), o.get("etag")) for o in objects], flush=True)
    if any("bytes" not in o for o in objects):
        raise OSError("Anonymous official object HEAD checks incomplete")
    return objects


def catalog():
    """Look specifically for official object/member indices in the public v1.0 prefix."""
    path = RUN / "official_catalog.json"
    if path.is_file():
        result = json.loads(path.read_text())
        if "official_checksum_file" in result:
            return
    else:
        url = "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/?list-type=2&prefix=public%2Fv1.0%2F&max-keys=1000"
        with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30) as resp:
            payload = resp.read(1024 * 1024)
            if len(payload) >= 1024 * 1024:
                raise ValueError("Unexpectedly large official object listing")
        root = ET.fromstring(payload)
        keys = [node.text for node in root.findall("{*}Contents/{*}Key")]
        result = dict(
            url=url,
            utc=clock(),
            http_body_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            truncated=root.findtext("{*}IsTruncated"),
            keys=keys,
        )
        atomic_json(path, result)
    with urlopen(Request(CF + "md5.checksum", headers={"Accept-Encoding": "identity"}), timeout=30) as resp:
        data = resp.read(1024 * 1024)
        if len(data) >= 1024 * 1024:
            raise ValueError("Unexpectedly large archive checksum file")
    result["official_checksum_file"] = dict(
        url=CF + "md5.checksum",
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        text=data.decode(),
    )
    result["http_body_bytes"] += len(data)
    atomic_json(path, result)
    print(result["truncated"], len(result["keys"]), "objects", data.decode()[:350], flush=True)


def get_range(meter, obj, first, count):
    """Return verified HTTP ranges, resuming a truncated range at its precise compressed offset."""
    if not 0 < count <= 24 * 2**20:
        raise ValueError(f"Invalid bounded range length: {count}")
    data = bytearray()
    last = first + count - 1
    stalled = 0
    control = RUN / "transport.txt"
    preferred = (
        control.read_text().strip() if control.exists() else ("direct_s3" if meter.direct else "proxy_cf")
    )
    if preferred not in {"direct_s3", "direct_cf", "proxy_cf", "mixed_cf"}:
        raise ValueError("Unknown transport selection: " + preferred)
    if preferred == "mixed_cf":
        preferred = "direct_cf" if (first // meter.range_bytes) % 2 == 0 else "proxy_cf"
    while len(data) < count:
        before = len(data)
        pos = first + len(data)
        expected = f"bytes {pos}-{last}/{obj['bytes']}"
        seen = 0
        problem = None
        direct = preferred.startswith("direct") and stalled < 3
        if direct:
            source = (S3 if preferred == "direct_s3" else CF) + obj["name"]
        else:
            source = (
                obj["url"]
                if stalled < 3 or preferred.startswith("direct")
                else ((S3 if obj["url"].startswith(CF) else CF) + obj["name"])
            )
        route = ("direct:" if direct else "urllib:") + source
        i = meter.open(obj["name"], pos, last - pos + 1, route)
        try:
            headers = {
                "Range": f"bytes={pos}-{last}",
                "Accept-Encoding": "identity",
                "If-Match": obj["etag"],
            }
            with range_response(source, headers, direct) as r:
                if r.status >= 400:
                    seen += count_small_error(r)
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != expected
                    or r.headers.get("ETag") != obj["etag"]
                    or int(r.headers["Content-Length"]) != last - pos + 1
                ):
                    raise ValueError(
                        f"Unexpected range/identity: {r.status}, {r.headers.get('Content-Range')}, expected {expected}"
                    )
                while len(data) < count:
                    block = r.read1(min(256 * 1024, count - len(data)))
                    if not block:
                        raise OSError(f"Truncated range at {first+len(data)}")
                    seen += len(block)
                    data.extend(block)
        except HTTPError as e:
            seen += count_small_error(e)
            e.close()
            problem = e
        except (OSError, HTTPException, ValueError) as e:
            problem = e
        finally:
            if problem and direct:
                connection = getattr(THREAD, "connection", None)
                if connection is not None:
                    connection.close()
                    THREAD.connection = None
            meter.close(i, seen, problem)
        if problem:
            stalled = 0 if len(data) > before else stalled + 1
            if stalled >= 6:
                raise OSError(f"Failed range {obj['name']} {pos}-{last}: {problem}")
            time.sleep(min(1 + stalled, 5))
    return bytes(data)


class HTTPStream(io.RawIOBase):
    """Bounded parallel prefetch; gzip receives precisely the ordered compressed bytes, once."""

    def __init__(self, meter, obj, workers):
        self.meter, self.obj = meter, obj
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.future = deque()
        self.next = 0
        self.data = memoryview(b"")
        self.digest = hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)
        self.part_md5 = hashlib.md5(usedforsecurity=False)
        self.parts_md5 = hashlib.md5(usedforsecurity=False)
        self.part_bytes = 0
        self.part_count = 0
        self.delivered = 0
        self.start = time.monotonic()
        self.log_at = 256 * 2**20
        for _ in range(workers * 3):
            self.submit()

    def readable(self):
        return True

    def submit(self):
        size = min(self.meter.range_bytes, self.obj["bytes"] - self.next)
        if size:
            self.future.append(self.pool.submit(get_range, self.meter, self.obj, self.next, size))
            self.next += size

    def readinto(self, out):
        if not out:
            return 0
        if not self.data:
            if not self.future:
                return 0
            self.data = memoryview(self.future.popleft().result())
            self.submit()
        n = min(len(out), len(self.data))
        out[:n] = self.data[:n]
        self.digest.update(self.data[:n])
        self.md5.update(self.data[:n])
        block = self.data[:n]
        while block:
            take = min(len(block), 8 * 2**20 - self.part_bytes)
            self.part_md5.update(block[:take])
            self.part_bytes += take
            block = block[take:]
            if self.part_bytes == 8 * 2**20:
                self.parts_md5.update(self.part_md5.digest())
                self.part_count += 1
                self.part_md5 = hashlib.md5(usedforsecurity=False)
                self.part_bytes = 0
        self.data = self.data[n:]
        self.delivered += n
        if self.delivered >= self.log_at:
            print(
                self.obj["name"],
                "compressed MiB",
                self.delivered // 2**20,
                "MiB/s",
                round(self.delivered / 2**20 / (time.monotonic() - self.start), 2),
                flush=True,
            )
            self.log_at += 256 * 2**20
        return n

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True, cancel_futures=True)
            super().close()


def target(rel):
    p = PurePosixPath(rel)
    if (
        p.is_absolute()
        or ".." in p.parts
        or p.as_posix() != rel
        or not (DATA / p).resolve().is_relative_to(DATA.resolve())
    ):
        raise ValueError(f"Unsafe output: {rel}")
    return DATA / p


def sensor_format(path, rel):
    from PIL import Image

    if rel.startswith("samples/LIDAR_TOP/"):
        if path.stat().st_size % 20 or path.stat().st_size <= 0:
            raise ValueError(f"Invalid float32×5 LiDAR points: {rel}")
        return "float32x5_point_width"
    with Image.open(path) as image:
        if image.format != "JPEG" or image.size != (1600, 900):
            raise ValueError(f"Unexpected camera format for {rel}: {image.format} {image.size}")
        image.verify()
    with Image.open(path) as image:
        image.load()
    return "JPEG_decoded_1600x900"


def guard_disk(size):
    if shutil.disk_usage(ROOT).free - size < budgets()["floor"] + REMAINING_OUTPUT_ALLOWANCE:
        raise RuntimeError("Acquisition would consume disk floor or conversion/inference reserve")


def store_member(stream, size, rel, archive):
    path = target(rel)
    guard_disk(size)
    if not 0 < size <= 16 * 2**20 or path.is_symlink():
        raise ValueError(f"Unsafe sensor target or invalid member size {rel} ({size})")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".h1part")
    if part.is_symlink():
        raise ValueError(f"Unsafe partial sensor file {part}")
    h = hashlib.sha256()
    remaining = size
    with part.open("wb") as f:
        while remaining:
            block = stream.read(min(remaining, 256 * 1024))
            if not block:
                raise ValueError(f"Truncated tar member {rel}")
            f.write(block)
            h.update(block)
            remaining -= len(block)
    fmt = sensor_format(part, rel)
    digest = h.hexdigest()
    if path.exists():
        # A crash can occur between atomic rename and appending the receipt.
        if not path.is_file() or path.stat().st_size != size or sha(path) != digest:
            raise ValueError(f"Existing sensor differs from official member: {path}")
        part.unlink()
    else:
        part.replace(path)
    append(MEMBERS, dict(path=rel, archive=archive, bytes=size, sha256=digest, validation=fmt))


def scan(meter, obj, wanted, workers, recheck=None):
    receipt = RUN / (obj["name"] + ".json")
    if receipt.exists():
        return
    recheck = dict(recheck or {})
    previously_retained = len(recheck)
    n0 = len(wanted)
    start = clock()
    local = ASSETS / "trainval_interface" / obj["name"]
    computed_md5 = None
    expected_md5 = archive_md5(obj["name"])
    with contextlib.ExitStack() as stack:
        if local.exists():
            if local.stat().st_size != obj["bytes"]:
                raise ValueError("Cached archive length mismatch")
            source = stack.enter_context(local.open("rb"))
            source_digest = sha(local)
            old = json.loads((local.parent / "keyframe-download-manifest.json").read_text())
            if source_digest != old["sha256"] or obj["etag"].strip('"') != old["s3_multipart_etag"]:
                raise ValueError("Cached archive differs from its verified receipt")
            kind = "local_validated_archive"
        else:
            remote = stack.enter_context(HTTPStream(meter, obj, workers))
            source = stack.enter_context(io.BufferedReader(remote, 1024 * 1024))
            kind = "anonymous_HTTP_ordered_ranges"
        print("Scanning", obj["name"], kind, "wanted", n0, flush=True)
        with gzip.GzipFile(fileobj=source, mode="rb") as gz:
            with tarfile.open(fileobj=gz, mode="r|", bufsize=1024 * 1024) as archive:
                for member in archive:
                    name = member.name.removeprefix("./")
                    if name not in wanted and name not in recheck:
                        continue
                    if not member.isreg() or member.issparse():
                        raise ValueError("Whitelisted path is not a regular dense file: " + name)
                    with archive.extractfile(member) as stream:
                        if name in recheck:
                            previous = recheck.pop(name)
                            h = hashlib.sha256()
                            for data in iter(lambda: stream.read(256 * 1024), b""):
                                h.update(data)
                            if member.size != previous["bytes"] or h.hexdigest() != previous["sha256"]:
                                raise ValueError(
                                    f"Member from interrupted scan differs on recovery: {name}"
                                )
                        else:
                            store_member(stream, member.size, name, obj["name"])
                            wanted.remove(name)
            while gz.read(1024 * 1024):
                pass
        if not local.exists():
            if remote.delivered != obj["bytes"]:
                raise ValueError("Compressed stream not read to declared length")
            source_digest = remote.digest.hexdigest()
            computed_md5 = remote.md5.hexdigest()
            if remote.part_bytes:
                remote.parts_md5.update(remote.part_md5.digest())
                remote.part_count += 1
            multipart = remote.parts_md5.hexdigest() + "-" + str(remote.part_count)
            if multipart != obj["etag"].strip('"'):
                raise ValueError(f"Full stream 8 MiB multipart digest differs from official ETag for {obj['name']}")
    if recheck:
        raise ValueError(f"Previously verified files absent from {obj['name']}: {sorted(recheck)[:3]}")
    atomic_json(
        receipt,
        dict(
            archive=obj["name"],
            source=kind,
            start_utc=start,
            end_utc=clock(),
            etag=obj["etag"],
            rechecked_members_from_interrupted_scans=previously_retained,
            compressed_bytes=obj["bytes"],
            compressed_sha256=source_digest,
            gzip_eof_crc_verified=True,
            official_md5=expected_md5,
            computed_md5=computed_md5,
            full_stream_multipart_digest=multipart if not local.exists() else None,
            full_stream_multipart_etag_verified=not local.exists(),
            official_md5_status=("MATCH" if computed_md5 == expected_md5 else "PUBLIC_CHECKSUM_MISMATCH"),
            official_md5_verified=expected_md5 is not None and computed_md5 == expected_md5,
            official_sha256_available=False,
            retained_member_count=n0 - len(wanted),
        ),
    )
    print("Completed", obj["name"], "selected", n0 - len(wanted), "remaining", len(wanted), flush=True)


class ZipRanges(io.RawIOBase):
    def __init__(self, meter, obj):
        self.meter, self.obj, self.position = meter, obj, 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, off, whence=io.SEEK_SET):
        self.position = {0: 0, 1: self.position, 2: self.obj["bytes"]}[whence] + off
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        return self.position

    def read(self, n=-1):
        left = self.obj["bytes"] - self.position
        count = left if n < 0 else min(n, left)
        if count <= 0:
            return b""
        result = get_range(self.meter, self.obj, self.position, count)
        self.position += len(result)
        return result


def acquire_can(meter, obj, scenes):
    present = {}
    requested = {}
    roots = [
        ASSETS / "trainval06_eb_pnp_s1/nuscenes",
        ASSETS / "trainval_interface/nuscenes-trainval-subset",
        ASSETS / "nuscenes-mini",
    ]
    for scene in scenes:
        for kind in CAN_FIELDS:
            rel = f"can_bus/{scene}_{kind}.json"
            candidates = [r / rel for r in roots if (r / rel).is_file()]
            if candidates:
                dest = DATA / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.symlink_to(candidates[0].resolve())
                present[rel] = dict(source=str(candidates[0]), kind=kind)
            else:
                requested[rel] = kind
    manifest = RUN / "can.json"
    prior = json.loads(manifest.read_text()) if manifest.exists() else {}
    missing = {
        k: v
        for k, v in requested.items()
        if not (k in prior and (DATA / k).is_file() and sha(DATA / k) == prior[k]["sha256"])
    }
    if missing:
        with zipfile.ZipFile(ZipRanges(meter, obj)) as archive:
            for rel, kind in sorted(missing.items()):
                hits = [n for n in archive.namelist() if n == rel or n.endswith("/" + rel)]
                if len(hits) != 1:
                    raise ValueError(f"Missing or ambiguous official CAN member {rel}")
                info = archive.getinfo(hits[0])
                guard_disk(info.file_size)
                if info.file_size > 32 * 2**20:
                    raise ValueError(f"Oversized CAN member {rel}")
                payload = archive.read(info)  # zipfile checks member CRC32 at EOF
                dest = target(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_suffix(".h1part")
                part.write_bytes(payload)
                inspect_can(part, kind)
                part.replace(dest)
                prior[rel] = dict(
                    source=obj["url"],
                    zip_member=hits[0],
                    zip_crc32=f"{info.CRC:08x}",
                    bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    crc_verified=True,
                )
                atomic_json(manifest, prior)
    for rel, p in present.items():
        inspect_can(DATA / rel, p["kind"])
        prior[rel] = dict(
            source=p["source"],
            bytes=(DATA / rel).stat().st_size,
            sha256=sha(DATA / rel),
            locally_referenced=True,
        )
    atomic_json(manifest, prior)


def inspect_can(path, kind):
    messages = json.loads(path.read_bytes())
    if (
        not messages
        or any(not CAN_FIELDS[kind] <= x.keys() for x in messages)
        or any(a["utime"] > b["utime"] for a, b in zip(messages, messages[1:]))
    ):
        raise ValueError(f"Invalid official CAN payload {path}")


def report(status, error=None):
    objects = json.loads(PLAN.read_text()) if PLAN.exists() else []
    journal = entries(NET)
    ledger = entries(MEMBERS)
    opened = {e["id"]: e["reserve"] for e in journal if "reserve" in e}
    finished = [e for e in journal if "received" in e]
    unfinished = set(opened) - {e["id"] for e in finished}
    selected = (
        {p.strip() for p in (ROOT / "required_sensor_files.txt").read_text().splitlines()}
        if (ROOT / "required_sensor_files.txt").exists()
        else set()
    )
    receipts = [json.loads(p.read_text()) for p in sorted(RUN.glob("*.tgz.json"))]
    for receipt in receipts:
        receipt.setdefault("etag", next(o["etag"] for o in objects if o["name"] == receipt["archive"]))
        receipt.setdefault("official_md5", archive_md5(receipt["archive"]))
        receipt.setdefault("computed_md5", None)
        receipt.setdefault("official_md5_verified", False)
    can = json.loads((RUN / "can.json").read_text()) if (RUN / "can.json").exists() else {}
    sensors = sum(r["bytes"] for r in ledger)
    retained_can = sum(r["bytes"] for r in can.values() if not r.get("locally_referenced"))
    listing_path = RUN / "official_catalog.json"
    listing = json.loads(listing_path.read_text()) if listing_path.exists() else None
    body = sum(e["received"] for e in finished) + (listing["http_body_bytes"] if listing else 0)
    requests = {e["id"]: e for e in journal if "reserve" in e}
    request_sources = {i: row["source"] for i, row in requests.items()}
    per_object = {}
    per_route = {}
    for e in finished:
        name = request_sources[e["id"]]
        per_object[name] = per_object.get(name, 0) + e["received"]
        route = requests[e["id"]].get("route", "initial_CloudFront_with_S3_fallback_endpoint_not_logged")
        per_route[route] = per_route.get(route, 0) + e["received"]
    failures = [e for e in finished if e["error"]]
    if listing:
        per_object["official_v1.0_catalog"] = listing["http_body_bytes"]
        per_route["official_control_object_listing_and_checksum_file"] = listing["http_body_bytes"]
    transport_changes = []
    interruption_path = RUN / "interrupted_requests.json"
    if interruption_path.exists():
        transport_changes.extend(json.loads(interruption_path.read_text()))
    transport_changes.extend(entries(RUN / "transport_events.jsonl"))
    direct_requests = [e for e in requests.values() if e.get("route", "").startswith("direct:")]
    legacy_requests = [e for e in requests.values() if "route" not in e]
    if direct_requests and legacy_requests:
        first_direct = direct_requests[0]
        old_next = {e["id"] for e in legacy_requests if e["source"] == first_direct["source"]}
        transport_changes.append(
            dict(
                event="switched_to_regional_S3_keepalive_after_archive_01",
                first_direct_utc=first_direct["utc"],
                first_direct_source=first_direct["source"],
                first_direct_offset=first_direct["start"],
                same_object_previous_requests=len(old_next),
                same_object_previous_confirmed_body_bytes=sum(
                    e["received"] for e in finished if e["id"] in old_next
                ),
                same_object_previous_unresolved_upper_bound_bytes=sum(
                    opened[i] for i in old_next & unfinished
                ),
            )
        )
    inventory = ASSETS / "trainval_interface/trainval06-archive-inventory.txt"
    local06 = (
        {p.removeprefix("./") for p in inventory.read_text().splitlines()} if inventory.is_file() else set()
    )
    missing = sorted(selected - {r["path"] for r in ledger})
    unresolved_bytes = sum(opened[i] for i in unfinished)
    recovery_plan_path = RUN / "archive_recovery_order.json"
    out = dict(
        status=status,
        checksum_investigation=(
            json.loads((RUN / "checksum_investigation.json").read_text())
            if (RUN / "checksum_investigation.json").is_file() else None
        ),
        updated_utc=clock(),
        error=error,
        objects=objects,
        archive_receipts=receipts,
        official_catalog=listing,
        recovery_events=transport_changes,
        range_failure_ledger=str(NET),
        local_archive_06_inventory=dict(
            path=str(inventory),
            sha256=sha(inventory) if inventory.is_file() else None,
            target_members=len(local06 & selected),
        ),
        maps=dict(
            root=str(DATA / "maps"), shared_source=str((DATA / "maps").resolve()), network_body_bytes=0
        ),
        official_release="https://registry.opendata.aws/motional-nuscenes/",
        ordered_archive_plan=ARCHIVES,
        interrupted_archive_recovery_plan=(
            json.loads(recovery_plan_path.read_text()) if recovery_plan_path.exists() else None
        ),
        ready_required_count=len(selected),
        verified_sensor_members=len(ledger),
        missing_sensor_count=len(missing),
        missing_examples=missing[:20],
        member_receipt_path=str(MEMBERS),
        member_receipt_sha256=sha(MEMBERS) if MEMBERS.exists() else None,
        can_members=can,
        frozen_selection_sha256=(
            sha(ROOT / "selection.json") if (ROOT / "selection.json").exists() else None
        ),
        required_filenames_sha256=(
            sha(ROOT / "required_sensor_files.txt")
            if (ROOT / "required_sensor_files.txt").exists()
            else None
        ),
        retained_sensor_bytes=sensors,
        new_retained_can_bytes=retained_can,
        retained_payload_bytes=sensors + retained_can,
        actual_http_body_bytes_including_failed_attempts=body,
        confirmed_http_body_lower_bound_bytes=body,
        http_body_upper_bound_including_interrupted_reservations_bytes=body + unresolved_bytes,
        exact_aggregate_http_body_known=not unfinished,
        http_body_bytes_by_object=per_object,
        http_body_bytes_by_route=per_route,
        body_bytes_from_failed_requests=sum(e["received"] for e in failures),
        unknown_interrupted_response_upper_bound_bytes=unresolved_bytes,
        sampled_host_rx_tx_bytes_including_other_work=host_bytes_for_report(),
        get_requests=len(opened),
        failed_closed_requests=len(failures),
        http_meter_path=str(NET),
        http_meter_sha256=sha(NET) if NET.exists() else None,
        physical_network_budget_bytes=budgets()["network"],
        metered_http_entity_limit_bytes=budgets()["body"],
        unmetered_transport_and_control_margin_bytes=2**30,
        startup_free_bytes=budgets()["startup_free"],
        effective_disk_floor_bytes=budgets()["floor"],
        comments="HEAD checks are response-body free. Bytes count all HTTP bodies read, including partial failures. "
        "An interrupted open reservation is charged in full. TCP/TLS and control headers are not measured; "
        "one GiB left unused for transport overhead. No full new archive persisted. Archive ETags treated as opaque.",
    )
    if status == "ACQUISITION_INCOMPLETE":
        out["missing_sensor_files"] = missing
    atomic_json(REPORT, out)
    print(status, body, "HTTP body bytes", sensors + retained_can, "retained bytes", flush=True)


def run(workers, direct=False, range_bytes=RANGE):
    objects = {o["name"]: o for o in json.loads(PLAN.read_text())}
    if any("bytes" not in o for o in objects.values()):
        raise ValueError("Incomplete HEAD plan")
    selection = json.loads((ROOT / "selection.json").read_text())
    acquisition_split = selection.get("acquisition_split", "val")
    scenes = [s["name"] for s in selection["splits"][acquisition_split]["scenes"]]
    whitelist = ROOT / "required_sensor_files.txt"
    if sha(whitelist) != selection["required_sensor_files_sha256"]:
        raise ValueError("Filename whitelist differs from the model-blind selection")
    wanted = set(whitelist.read_text().splitlines())
    if (
        len(wanted) != selection["required_sensor_file_count"]
        or not wanted
        or any(
            len(PurePosixPath(p).parts) != 3
            or PurePosixPath(p).parts[0] != "samples"
            or PurePosixPath(p).parts[1] not in CHANNELS
            for p in wanted
        )
    ):
        raise ValueError("Invalid frozen whitelist")
    resume = {}
    for rec in entries(MEMBERS):
        dest = target(rec["path"])
        if (
            rec["path"] not in wanted
            or not dest.is_file()
            or dest.stat().st_size != rec["bytes"]
            or sha(dest) != rec["sha256"]
        ):
            raise ValueError(f"Recovery member differs from frozen selection/receipt: {dest}")
        wanted.remove(rec["path"])
        if not (RUN / (rec["archive"] + ".json")).is_file():
            resume.setdefault(rec["archive"], {})[rec["path"]] = rec
    meter = Meter(direct=direct, range_bytes=range_bytes)
    if meter.pending:
        path = RUN / "interrupted_requests.json"
        history = json.loads(path.read_text()) if path.exists() else []
        tokens = sorted(meter.pending)
        if not any(e["unclosed_request_ids"] == tokens for e in history):
            history.append(
                dict(
                    event="resume_after_process_termination",
                    recovery_utc=clock(),
                    unclosed_request_ids=tokens,
                    uncertain_response_body_upper_bound_bytes=sum(meter.pending.values()),
                    prior_confirmed_body_bytes=meter.received,
                    resume_policy="New request bytes are counted again; incomplete gzip archives restart at offset zero.",
                )
            )
            atomic_json(path, history)
    acquire_can(meter, objects["can_bus.zip"], scenes)
    inventory = ASSETS / "trainval_interface/trainval06-archive-inventory.txt"
    local_names = {x.removeprefix("./") for x in inventory.read_text().splitlines()}
    order = ARCHIVES
    deferred = RUN / "archive_recovery_order.json"
    if deferred.exists():
        order = json.loads(deferred.read_text())["remaining_scan_order"]
        if sorted(order) != sorted(ARCHIVES):
            raise ValueError("Recovery order must retain all official archives")
    for name in order:
        if not wanted and not resume:
            break
        if not wanted and name not in resume:
            continue
        if name == ARCHIVES[5] and not wanted.intersection(local_names) and name not in resume:
            print("Existing verified 06 inventory has zero required members", flush=True)
            continue
        scan(meter, objects[name], wanted, workers, resume.pop(name, None))
        report("ACQUISITION_IN_PROGRESS")
    if wanted:
        raise ValueError(f"{len(wanted)} frozen keyframes missing after acquisition")
    for name in {r["archive"] for r in entries(MEMBERS)}:
        receipt = RUN / (name + ".json")
        if not receipt.exists() or not json.loads(receipt.read_text())["gzip_eof_crc_verified"]:
            raise ValueError(f"Selected members without an archive EOF/CRC receipt: {name}")
    report("FROZEN_SENSOR_AND_CAN_FILES_VERIFIED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "catalog", "fetch", "status", "guard"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--direct-s3",
        action="store_true",
        help="Use anonymous regional S3 with thread-local persistent HTTPS connections; fallback to CloudFront.",
    )
    parser.add_argument("--range-mib", type=int, choices=(1, 2, 4, 8), default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 48:
        parser.error("--workers must be 1..48")
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == "guard":
        watch_service_uplink()
        return
    if args.stage == "catalog":
        catalog()
        return
    if args.stage == "status":
        records = entries(NET)
        print(
            json.dumps(
                dict(
                    http_body_bytes_closed_requests=sum(r.get("received", 0) for r in records),
                    verified_sensors=len(entries(MEMBERS)),
                    verified_can=(
                        len(json.loads((RUN / "can.json").read_text()))
                        if (RUN / "can.json").exists()
                        else 0
                    ),
                    archive_receipts=len(list(RUN.glob("*.tgz.json"))),
                ),
                indent=2,
            )
        )
        return
    with (RUN / "fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.stage == "plan":
                plan()
                report("OFFICIAL_OBJECT_LENGTHS_ETAGS_CHECKED")
            else:
                run(args.workers, args.direct_s3, args.range_mib * 2**20)
        except Exception as e:
            report("ACQUISITION_INCOMPLETE", str(e))
            raise


if __name__ == "__main__":
    main()
