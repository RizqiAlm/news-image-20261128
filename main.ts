#!/usr/bin/env node
/**
 * Entry shipper for the 28 November 2026 news-image entry.
 *
 * The front page itself is drawn by build_image.py (PIL, deterministic) and
 * lives next to this file as entry.png. This program does one job: prove the
 * file on disk is exactly that front page, then hand it to the harness.
 *
 * What "prove" means, in order:
 *   1. The file starts with the 8-byte PNG signature.
 *   2. Its first chunk is a 13-byte IHDR describing a 1024x1024 image with
 *      8-bit samples and colour type 2 (RGB) or 6 (RGBA), compression 0,
 *      filter 0, interlace 0 or 1. Anything else is not our page.
 *   3. Every chunk is walked from the signature to IEND. Each chunk's
 *      CRC-32 (over type + data) must match the CRC stored after the data,
 *      so a single flipped bit anywhere in the file is caught.
 *   4. A second IHDR is refused, a zero-length IDAT is refused, and at
 *      least one IDAT must exist, so the file really carries pixel data.
 *   5. The file must end exactly at IEND: bytes after IEND mean trailing
 *      garbage, and reaching the end of the file without IEND means the
 *      file was cut short.
 *   6. The whole file must fit in 1 MiB.
 *
 * Delivery is atomic on purpose: the bytes are written to a temporary file
 * in the destination directory and renamed over entry.png, so a reader
 * never sees a half-written page. After the rename the delivered copy is
 * read back and checked again — same byte size, same SHA-256, same chunk
 * structure — before this program reports success.
 *
 * Usage:
 *   node main.ts [--verbose] [--help]
 *   MAKEFUN_OUTPUT_DIR=/some/dir node main.ts
 *
 * The destination defaults to /output/entry.png when MAKEFUN_OUTPUT_DIR is
 * not set. Only the Node standard library is used; there are no
 * dependencies to install and nothing is downloaded.
 */

import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

// ---------------------------------------------------------------------------
// Expectations for this entry.
// ---------------------------------------------------------------------------

const IMAGE_NAME = "entry.png";
const EXPECTED_WIDTH = 1024;
const EXPECTED_HEIGHT = 1024;
const MAX_BYTES = 1024 * 1024; // 1 MiB, the competition's image limit
const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const CRC_POLYNOMIAL = 0xedb88320; // reversed 0x04c11db7, the PNG standard

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

/** Stop with a clear message on stderr and a non-zero exit code. */
function fail(message: string): never {
  console.error(`error: ${message}`);
  process.exit(1);
}

/** SHA-256 of a buffer, as lowercase hex. */
function sha256Hex(data: Buffer): string {
  return createHash("sha256").update(data).digest("hex");
}

// ---------------------------------------------------------------------------
// CRC-32 (IEEE, the variant PNG stores after every chunk).
// ---------------------------------------------------------------------------

let cachedTable: Uint32Array | null = null;

/** The 256-entry table for the polynomial above, built once on first use. */
function crcTable(): Uint32Array {
  if (cachedTable !== null) return cachedTable;
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? CRC_POLYNOMIAL ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c;
  }
  cachedTable = table;
  return table;
}

/** CRC-32 of the given bytes, as an unsigned 32-bit number. */
function crc32(data: Uint8Array): number {
  const table = crcTable();
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = table[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// ---------------------------------------------------------------------------
// PNG structure check.
// ---------------------------------------------------------------------------

interface ChunkSummary {
  type: string;
  offset: number;
  length: number;
}

interface PngReport {
  width: number;
  height: number;
  bytes: number;
  sha256: string;
  chunks: ChunkSummary[];
  idatChunks: number;
}

/**
 * Walk a buffer as a PNG and return a report, or stop with fail() on the
 * first thing that is not a well-formed 1024x1024 page. When verbose is
 * set, every chunk is listed on stdout as it is checked.
 */
function inspectPng(bytes: Buffer, verbose: boolean): PngReport {
  if (bytes.length > MAX_BYTES) {
    fail(`file is ${bytes.length} bytes, over the ${MAX_BYTES} byte limit`);
  }
  if (bytes.length < 8 + 12 + 12) {
    fail(`file is only ${bytes.length} bytes, too short to be a PNG`);
  }
  for (let i = 0; i < PNG_MAGIC.length; i++) {
    if (bytes[i] !== PNG_MAGIC[i]) {
      fail(`bad PNG signature (byte ${i} is 0x${bytes[i].toString(16)}, expected 0x${PNG_MAGIC[i].toString(16)})`);
    }
  }

  const chunks: ChunkSummary[] = [];
  let offset = 8; // past the signature
  let seenIhdr = false;
  let seenIend = false;
  let idatChunks = 0;
  let width = 0;
  let height = 0;

  while (offset < bytes.length) {
    if (offset + 8 > bytes.length) {
      fail(`truncated chunk header at byte ${offset}`);
    }
    const length = bytes.readUInt32BE(offset);
    const type = bytes.toString("latin1", offset + 4, offset + 8);
    if (offset + 12 + length > bytes.length) {
      fail(`truncated ${type} chunk at byte ${offset}: claims ${length} bytes of data`);
    }
    const data = bytes.subarray(offset + 8, offset + 8 + length);
    const storedCrc = bytes.readUInt32BE(offset + 8 + length);
    const actualCrc = crc32(Buffer.concat([Buffer.from(type, "latin1"), data]));
    if (storedCrc !== actualCrc) {
      fail(`${type} chunk at byte ${offset} fails its CRC-32 check`);
    }
    chunks.push({ type, offset, length });
    if (verbose) {
      console.log(`chunk ${type} at byte ${offset}, ${length} bytes of data, crc ok`);
    }

    if (type === "IHDR") {
      if (seenIhdr) fail("second IHDR chunk");
      if (length !== 13) fail(`IHDR chunk is ${length} bytes, expected 13`);
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const bitDepth = data[8];
      const colourType = data[9];
      const compression = data[10];
      const filter = data[11];
      const interlace = data[12];
      if (width !== EXPECTED_WIDTH || height !== EXPECTED_HEIGHT) {
        fail(`image is ${width}x${height}, expected ${EXPECTED_WIDTH}x${EXPECTED_HEIGHT}`);
      }
      if (bitDepth !== 8) fail(`bit depth is ${bitDepth}, expected 8`);
      if (colourType !== 2 && colourType !== 6) {
        fail(`colour type is ${colourType}, expected 2 (RGB) or 6 (RGBA)`);
      }
      if (compression !== 0) fail(`compression method is ${compression}, expected 0`);
      if (filter !== 0) fail(`filter method is ${filter}, expected 0`);
      if (interlace !== 0 && interlace !== 1) {
        fail(`interlace method is ${interlace}, expected 0 or 1`);
      }
      seenIhdr = true;
    }

    if (type === "IDAT") {
      if (length === 0) fail("zero-length IDAT chunk");
      idatChunks += 1;
    }

    if (type === "IEND") {
      if (length !== 0) fail(`IEND chunk is ${length} bytes, expected 0`);
      seenIend = true;
      offset += 12 + length;
      break;
    }

    offset += 12 + length;
  }

  if (!seenIhdr) fail("no IHDR chunk");
  if (!seenIend) fail("no IEND chunk: file ends before the image does");
  if (offset !== bytes.length) {
    fail(`${bytes.length - offset} trailing bytes after IEND`);
  }
  if (idatChunks === 0) fail("no IDAT chunk: image has no pixel data");

  return {
    width,
    height,
    bytes: bytes.length,
    sha256: sha256Hex(bytes),
    chunks,
    idatChunks,
  };
}

// ---------------------------------------------------------------------------
// Delivery.
// ---------------------------------------------------------------------------

function printUsage(): void {
  console.log(`usage: node main.ts [--verbose] [--help]
  Verifies entry.png next to this file, then ships it to
  $MAKEFUN_OUTPUT_DIR/entry.png (default /output/entry.png).

  --verbose   list every PNG chunk as it is checked
  --help      show this text`);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  if (args.includes("--help") || args.includes("-h")) {
    printUsage();
    return;
  }
  const verbose = args.includes("--verbose") || args.includes("-v");

  const here = dirname(fileURLToPath(import.meta.url));
  const source = join(here, IMAGE_NAME);
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const destination = join(outDir, IMAGE_NAME);

  let bytes: Buffer;
  try {
    bytes = await readFile(source);
  } catch (err) {
    fail(`cannot read ${source}: ${(err as Error).message}`);
  }

  const report = inspectPng(bytes, verbose);
  console.log(
    `verified ${IMAGE_NAME}: ${report.width}x${report.height}, ` +
      `${report.bytes} bytes, ${report.chunks.length} chunks, ` +
      `${report.idatChunks} IDAT, sha256 ${report.sha256}`,
  );

  try {
    await mkdir(outDir, { recursive: true });
  } catch (err) {
    fail(`cannot create ${outDir}: ${(err as Error).message}`);
  }

  // Write beside the destination, then rename over it, so the delivered
  // file is never observed half-written.
  const tempPath = join(outDir, `.${IMAGE_NAME}.tmp-${process.pid}`);
  try {
    await writeFile(tempPath, bytes);
    await rename(tempPath, destination);
  } catch (err) {
    fail(`cannot deliver to ${destination}: ${(err as Error).message}`);
  }

  // Read the delivered copy back and check it is byte-for-byte the file
  // that was verified above.
  let delivered: Buffer;
  try {
    delivered = await readFile(destination);
  } catch (err) {
    fail(`cannot read back ${destination}: ${(err as Error).message}`);
  }
  if (delivered.length !== report.bytes) {
    fail(`delivered file is ${delivered.length} bytes, expected ${report.bytes}`);
  }
  if (sha256Hex(delivered) !== report.sha256) {
    fail("delivered file sha256 does not match the verified source");
  }
  inspectPng(delivered, false);

  console.log(`delivered ${destination} (${delivered.length} bytes, sha256 ${report.sha256})`);
}

main().catch((err: unknown) => {
  fail(err instanceof Error ? err.message : String(err));
});
