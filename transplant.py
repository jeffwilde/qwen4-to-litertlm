#!/usr/bin/env python3
"""Write the weights of a litert-torch Qwen4 export into the graph of a published .litertlm file.

A Qwen4 file exported with the public litert-torch converter holds the right weight bytes but
keeps quantization markers that LiteRT-LM cannot execute. The file Google published (the donor)
loads fine. This tool copies the donor and overwrites its weight buffers and per-channel scale
tables with those of the export, so the result has the donor's graph, metadata and tokenizer and
the export's weights.

Two commands:

  map    donor + export of the UNMODIFIED base checkpoint  ->  map.json
         Pairs every donor buffer with the export buffer that has the same bytes. Done once per
         donor file; the map for litert-community/Qwen4-35B-A3B ships with this tool.

  apply  donor + export of a fine-tune + map.json  ->  new .litertlm
         Checks that the donor is the mapped file and that the export has the mapped layout, then
         copies each mapped buffer whose bytes differ.

Nothing is written to the donor or to an export.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from litert_lm_builder import litertlm_peek
from litert_lm_builder import tflite_schema_py_generated as tflite

MAP_VERSION = 1
HEADER_SPAN = 16384  # the section table lives before the first section
TYPE_NAMES = {v: k for k, v in vars(tflite.TensorType).items() if isinstance(v, int)}


def log(msg: str) -> None:
  print(time.strftime("%H:%M:%S ") + msg, flush=True)


def read_sections(path: str) -> list[dict]:
  buf = io.StringIO()
  litertlm_peek.peek_litertlm_file(path, None, buf)
  secs, cur = [], None
  for line in buf.getvalue().splitlines():
    s = line.strip()
    if s.startswith("Section "):
      cur = {"items": {}}
      secs.append(cur)
    elif cur is not None:
      m = re.match(r"Key: (\w+), Value \(\w+\): (.*)", s)
      if m:
        cur["items"][m.group(1)] = m.group(2)
      for key in ("Begin Offset", "End Offset", "Data Type"):
        if s.startswith(key + ":"):
          cur[key] = s.split(":", 1)[1].strip()
  out = []
  for s in secs:
    if "Begin Offset" in s:
      out.append({
          "type": s["Data Type"],
          "model_type": s["items"].get("model_type"),
          "sha256": s["items"].get("sha256"),
          "begin": int(s["Begin Offset"]),
          "end": int(s["End Offset"]),
      })
  return out


def digest(view) -> str:
  h = hashlib.blake2b(digest_size=16)
  for i in range(0, len(view), 1 << 26):
    h.update(view[i:i + (1 << 26)])
  return h.hexdigest()


def scale_vector_span(tensor, section_begin: int) -> tuple[int, int] | None:
  """File offset and element count of a tensor's float32 per-channel scale vector."""
  q = tensor.Quantization()
  if q is None or q.ScaleLength() == 0:
    return None
  off = q._tab.Offset(8)  # QuantizationParameters.scale
  if off == 0:
    return None
  return section_begin + q._tab.Vector(off), q.ScaleLength()


class Container:
  """Buffers of every TFLite model in a .litertlm file, with the tensors that use them.

  A buffer is stored in one of three ways: inside the flatbuffer (`Buffer.data`), appended after
  it (`Buffer.offset/size`), or in a separate weights section (`Tensor.external_buffer`).
  """

  def __init__(self, path: str, writable: bool = False):
    self.path = path
    self.file = open(path, "r+b" if writable else "rb")
    self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ)
    self.view = memoryview(self.mm)
    self.sections = read_sections(path)
    weights = {s["model_type"]: s for s in self.sections if s["type"] == "TFLiteWeights"}
    self.ranges: dict[tuple[int, int], dict] = {}
    for s in self.sections:
      if s["type"] != "TFLiteModel":
        continue
      model = tflite.Model.GetRootAsModel(self.view[s["begin"]:], 0)
      by_buffer: dict[tuple[str, int], tuple[int, int]] = {}
      for i in range(model.BuffersLength()):
        b = model.Buffers(i)
        if b.Size() > 0 and b.Offset() > 1:
          by_buffer[("b", i)] = (s["begin"] + b.Offset(), b.Size())
        elif b.DataLength() > 0:
          by_buffer[("b", i)] = (s["begin"] + b._tab.Vector(b._tab.Offset(4)), b.DataLength())
      if model.ExternalBuffersLength() and s["model_type"] in weights:
        wbegin = weights[s["model_type"]]["begin"]
        for i in range(model.ExternalBuffersLength()):
          e = model.ExternalBuffers(i)
          by_buffer[("e", e.Id())] = (wbegin + e.Offset(), e.Length())
      for si in range(model.SubgraphsLength()):
        sg = model.Subgraphs(si)
        for ti in range(sg.TensorsLength()):
          t = sg.Tensors(ti)
          key = ("e", t.ExternalBuffer()) if t.ExternalBuffer() else ("b", t.Buffer())
          span = by_buffer.get(key)
          if span is None:
            continue
          rec = self.ranges.setdefault(span, {
              "section": s["model_type"],
              "shape": tuple(t.Shape(i) for i in range(t.ShapeLength())),
              "type": t.Type(),
              "scale_spans": [],
          })
          sv = scale_vector_span(t, s["begin"])
          if sv is not None and sv not in rec["scale_spans"]:
            rec["scale_spans"].append(sv)
      for span in by_buffer.values():
        self.ranges.setdefault(span, {"section": s["model_type"], "shape": (), "type": -1, "scale_spans": []})

  def bytes_of(self, span) -> memoryview:
    return self.view[span[0]:span[0] + span[1]]

  def section_of(self, offset: int) -> dict:
    for s in self.sections:
      if s["begin"] <= offset < s["end"]:
        return s
    raise ValueError(f"offset {offset} is in no section")

  def layout_fingerprint(self) -> str:
    """Digest of where every buffer sits. Equal for two exports of the same architecture."""
    h = hashlib.sha256()
    for s in self.sections:
      h.update(f"{s['type']}|{s['model_type']}|{s['begin']}|{s['end']};".encode())
    for span in sorted(self.ranges):
      r = self.ranges[span]
      h.update(f"{span[0]}|{span[1]}|{r['section']}|{r['shape']}|{r['type']}|{sorted(r['scale_spans'])};".encode())
    return h.hexdigest()

  def close(self) -> None:
    self.mm.flush()
    try:
      self.view.release()
      self.mm.close()
    except BufferError:  # numpy views of the mapping are still alive; the OS unmaps at exit
      pass
    self.file.close()


def describe(span, rec: dict) -> dict:
  return {"offset": span[0], "bytes": span[1], "section": rec["section"], "shape": list(rec["shape"]),
          "type": TYPE_NAMES.get(rec["type"], rec["type"])}


def sha256_range(path: str, begin: int, end: int) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    f.seek(begin)
    left = end - begin
    while left:
      chunk = f.read(min(left, 1 << 24))
      h.update(chunk)
      left -= len(chunk)
  return h.hexdigest()


def cmd_map(args) -> int:
  donor, base = Container(args.donor), Container(args.base_export)
  log(f"hashing donor ({len(donor.ranges)} buffers) and base export ({len(base.ranges)} buffers)")
  dd = {span: digest(donor.bytes_of(span)) for span in donor.ranges}
  bd = {span: digest(base.bytes_of(span)) for span in base.ranges}
  by_digest = collections.defaultdict(list)
  for span in sorted(base.ranges):
    by_digest[(bd[span], span[1])].append(span)

  pairs, donor_unmapped, used = [], [], set()
  for dspan in sorted(donor.ranges):
    cands = by_digest.get((dd[dspan], dspan[1]), [])
    # Equal bytes at several places (for example all-zero tensors): pair them in file order.
    bspan = next((c for c in cands if c not in used), None)
    if bspan is None:
      donor_unmapped.append(describe(dspan, donor.ranges[dspan]))
      continue
    used.add(bspan)
    drec, brec = donor.ranges[dspan], base.ranges[bspan]
    scale = None
    if drec["scale_spans"] and brec["scale_spans"]:
      b_off, b_n = brec["scale_spans"][0]
      b_scale = np.frombuffer(base.view, dtype="<f4", count=b_n, offset=b_off)
      for d_off, d_n in drec["scale_spans"]:
        d_scale = np.frombuffer(donor.view, dtype="<f4", count=d_n, offset=d_off)
        if d_n != b_n or not np.array_equal(d_scale, b_scale):
          raise SystemExit(f"buffer at donor offset {dspan[0]} has equal bytes but different scales")
      scale = {"count": b_n, "source": b_off, "donor": [o for o, _ in drec["scale_spans"]]}
    pairs.append({"donor": dspan[0], "source": bspan[0], "bytes": dspan[1],
                  "section": drec["section"], "shape": list(drec["shape"]),
                  "type": TYPE_NAMES.get(drec["type"], drec["type"]), "scale": scale})
  source_unmapped = [{**describe(span, base.ranges[span]), "digest": bd[span]}
                     for span in sorted(base.ranges) if span not in used]

  result = {
      "map_version": MAP_VERSION,
      "donor": {"name": os.path.basename(args.donor), "bytes": os.path.getsize(args.donor),
                "sections": [{k: s[k] for k in ("type", "model_type", "begin", "end", "sha256")} for s in donor.sections]},
      "source_layout": {"bytes": os.path.getsize(args.base_export), "fingerprint": base.layout_fingerprint()},
      "pairs": pairs,
      "donor_unmapped": donor_unmapped,
      "source_unmapped": source_unmapped,
  }
  with open(args.map, "w") as f:
    json.dump(result, f, separators=(",", ":"))
  mapped = sum(p["bytes"] for p in pairs)
  log(f"mapped {len(pairs)} of {len(donor.ranges)} donor buffers, {mapped / 1e9:.3f} GB; "
      f"{sum(1 for p in pairs if p['scale'])} carry a per-channel scale table")
  for d in donor_unmapped:
    log(f"  donor buffer with no twin in the base export (kept as donor): {d}")
  log(f"  {len(source_unmapped)} export buffers have no twin in the donor, "
      f"{sum(d['bytes'] for d in source_unmapped)} bytes in all")
  log(f"wrote {args.map}")
  return 0


def cmd_apply(args) -> int:
  m = json.load(open(args.map))
  if m.get("map_version") != MAP_VERSION:
    raise SystemExit(f"map version {m.get('map_version')} is not {MAP_VERSION}")
  donor, source = Container(args.donor), Container(args.source)

  want = [(s["type"], s["model_type"], s["begin"], s["end"], s["sha256"]) for s in m["donor"]["sections"]]
  have = [(s["type"], s["model_type"], s["begin"], s["end"], s["sha256"]) for s in donor.sections]
  if os.path.getsize(args.donor) != m["donor"]["bytes"] or want != have:
    raise SystemExit("the donor is not the file this map was made for (size or section table differs)")
  if not args.skip_donor_check:
    log("checking donor section digests")
    for s in donor.sections:
      if s["sha256"] and sha256_range(args.donor, s["begin"], s["end"]) != s["sha256"]:
        raise SystemExit(f"donor section {s['type']} {s['model_type']} does not match its recorded sha256")
  if source.layout_fingerprint() != m["source_layout"]["fingerprint"]:
    raise SystemExit("the export does not have the mapped layout: it is not the same architecture, preset "
                     "or exporter version as the base export the map was made from")

  log(f"comparing {len(m['pairs'])} mapped buffers")
  copies, scale_writes, groups = [], [], collections.Counter()
  for p in m["pairs"]:
    d, s, n = p["donor"], p["source"], p["bytes"]
    if digest(donor.view[d:d + n]) != digest(source.view[s:s + n]):
      copies.append((d, s, n))
      groups[(p["section"], tuple(p["shape"]), p["type"], n)] += 1
    sc = p["scale"]
    if sc:
      src = bytes(source.view[sc["source"]:sc["source"] + 4 * sc["count"]])
      for d_off in sc["donor"]:
        if bytes(donor.view[d_off:d_off + 4 * sc["count"]]) != src:
          scale_writes.append((d_off, sc["source"], sc["count"]))
  not_carried = [u for u in m["source_unmapped"]
                 if digest(source.view[u["offset"]:u["offset"] + u["bytes"]]) != u["digest"]]

  summary = {
      "donor": args.donor, "source": args.source, "out": args.out, "map": args.map,
      "mapped_buffers": len(m["pairs"]),
      "copied_buffers": len(copies), "copied_bytes": sum(c[2] for c in copies),
      "scale_tables_rewritten": len(scale_writes),
      "copied_groups": [{"count": c, "section": k[0], "shape": list(k[1]), "type": k[2], "bytes": k[3]}
                        for k, c in sorted(groups.items(), key=lambda kv: -kv[0][3] * kv[1])],
      "donor_buffers_kept": m["donor_unmapped"],
      "export_values_not_carried": [{k: u[k] for k in ("section", "shape", "type", "bytes", "offset")} for u in not_carried],
  }
  log(f"to copy: {len(copies)} buffers, {summary['copied_bytes'] / 1e9:.3f} GB; scale tables: {len(scale_writes)}")
  for g in summary["copied_groups"]:
    log(f"  copy {g['count']:4d} x {g['bytes']:>11d}  {g['section']} {g['shape']} {g['type']}")
  for d in m["donor_unmapped"]:
    log(f"  kept from donor: {d['section']} {d['shape']} {d['type']} {d['bytes']} bytes")
  if not_carried:
    log(f"  NOT CARRIED OVER: {len(not_carried)} export buffers differ from the base export and have no "
        f"place in the donor ({sum(u['bytes'] for u in not_carried)} bytes). See the report.")

  if args.dry_run:
    if args.report:
      json.dump(summary, open(args.report, "w"), indent=1)
    return 0

  log(f"copying donor to {args.out}")
  if subprocess.call(["cp", "--reflink=auto", args.donor, args.out]) != 0:
    shutil.copyfile(args.donor, args.out)
  os.chmod(args.out, 0o644)
  touched = set()
  with open(args.out, "r+b") as f:
    for d, s, n in copies:
      f.seek(d)
      f.write(source.view[s:s + n])
      touched.add(donor.section_of(d)["begin"])
    for d_off, s_off, n in scale_writes:
      f.seek(d_off)
      f.write(source.view[s_off:s_off + 4 * n])
      touched.add(donor.section_of(d_off)["begin"])
    f.flush()
    os.fsync(f.fileno())

  # The header records a sha256 per section. Rewrite the ones whose bytes changed.
  rehashed = []
  with open(args.out, "r+b") as f:
    header = bytearray(f.read(HEADER_SPAN))
    for s in donor.sections:
      if s["begin"] not in touched or not s["sha256"]:
        continue
      new = sha256_range(args.out, s["begin"], s["end"])
      old = s["sha256"].encode()
      if header.count(old) != 1:
        raise SystemExit(f"section digest {s['sha256']} found {header.count(old)} times in the header")
      pos = header.index(old)
      header[pos:pos + len(old)] = new.encode()
      rehashed.append({"section": s["model_type"], "type": s["type"], "old": s["sha256"], "new": new})
    f.seek(0)
    f.write(header)
  summary["rehashed_sections"] = rehashed
  for r in rehashed:
    log(f"  digest {r['type']} {r['section']}: {r['old'][:12]} -> {r['new'][:12]}")
  if args.report:
    json.dump(summary, open(args.report, "w"), indent=1)
  log("done")
  return 0


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="command", required=True)
  mp = sub.add_parser("map", help="pair donor buffers with an export of the unmodified base checkpoint")
  mp.add_argument("--donor", required=True)
  mp.add_argument("--base_export", required=True)
  mp.add_argument("--map", required=True)
  mp.set_defaults(func=cmd_map)
  apl = sub.add_parser("apply", help="write a fine-tune export's weights into a copy of the donor")
  apl.add_argument("--donor", required=True)
  apl.add_argument("--source", required=True, help="model.litertlm written by the litert-torch Qwen4 exporter")
  apl.add_argument("--map", required=True)
  apl.add_argument("--out", required=True)
  apl.add_argument("--report", default="")
  apl.add_argument("--dry_run", action="store_true", help="compare and report, write nothing")
  apl.add_argument("--skip_donor_check", action="store_true", help="do not re-hash the donor's sections")
  apl.set_defaults(func=cmd_apply)
  args = ap.parse_args()
  return args.func(args)


if __name__ == "__main__":
  sys.exit(main())
