# RHAN CO3D 403 Diagnostic Report

## Summary

The prior 1,200 frame fetches returned HTTP 403 because they used **direct frame URLs** (`https://dl.fbaipublicfiles.com/co3dv2_231130/<cat>/<seq>/images/frame*.jpg`), which the host denies. The official CO3Dv2 distribution mechanism is **zip archives fetched via byte-range requests** using local central-directory (CD) indexes. That mechanism returns HTTP 206 with valid CRC32 and is proven by candidate (316 seqs / 2040 frames) and reference acquisitions.

Classification: **Client/request implementation problem.** Host, DNS, and TLS are healthy.

## Step 1 — Failed requests

- Exact failed URL pattern: `https://dl.fbaipublicfiles.com/co3dv2_231130/<category>/<sequence_id>/images/frame00000N.jpg`
- Hostname: `dl.fbaipublicfiles.com` (CloudFront → S3).
- Status: 403 Forbidden for all attempts (GET and HEAD).
- Response: `Content-Type: application/xml`, body `<?xml ...?><Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>` (111 bytes).
- Headers: `Server: AmazonS3`, `X-Cache: Error from cloudfront`, `Via: ...cloudfront.net`.
- No redirect chain (direct 403). No credentials/tokens involved.

## Step 2 — Controlled endpoint tests

| Test | URL | Method | Status | Notes |
|---|---|---|---|---|
| Direct frame URL GET | `…/apple/589_88111_174224/images/frame000001.jpg` | GET | 403 | AccessDenied |
| Direct frame URL HEAD | same | HEAD | 403 | AccessDenied |
| Base URL GET | `…/co3dv2_231130/` | GET | 403 | AccessDenied (no listing) |
| Small archive range | `…/banana_001.zip` bytes 0-1023 | GET Range | 206 | valid zip header, Accept-Ranges: bytes |
| Official archive byte-range | `…/apple_005.zip` bytes 2043571260-2043574669 | GET Range | 206 | payload 3034 bytes, CRC32 match, valid JPEG |

- DNS: resolves to 18.66.196.x / 2600:9000:… (ok).
- TLS: TLSv1.3, cert `*.fbaipublicfiles.com`, issuer DigiCert (ok).
- Partial content supported: yes (`Accept-Ranges: bytes`, `Content-Range` returned).
- Reproducible script: `scripts/co3d_403_diagnostic.py`; log: `logs/co3d_403_diagnostic.log`; machine-readable: `RHAN_CO3D_403_DIAGNOSTIC.json`.

## Step 3 — Official downloader

- Official mechanism: local CD indexes (`research/stage1c_acquisition_v1/cd_<category>_<n>.zip.json`) map each member (e.g. `apple/589_88111_174224/images/frame000001.jpg`) to `{offset, compress_size, file_size, crc32, method}`; fetcher issues `Range: bytes=<offset>-<end>` on `https://dl.fbaipublicfiles.com/co3dv2_231130/<archive>.zip`, parses the local zip header, decompresses, verifies size and CRC32.
- Category filtering: CD indexes are per-category archives; only required archives need be touched.
- SHA-256/CRC32 manifest: per-member CRC32 in CD indexes; candidate/reference acquisitions verify CRC32 (and SHA-256 in manifests).
- The 150 selected R4e sequences are all present in the CD indexes (150/150), across 201 frames each for images (plus depth_masks etc.). Required frames can be extracted without materializing unrelated data via byte ranges.
- Storage estimate: 150 seqs × 8 frames × ~150 KB ≈ 180 MB images; plus masks/metadata. Candidate track acquired 2040 frames (~? MB) successfully.

## Step 4 — Cause classification

- **Client/request implementation problem.** The host is healthy and serves archives via byte ranges. Direct frame URLs are not a supported access path (no public per-file URLs). No DNS/TLS/network/intermediary issue. No evidence of host denial for the supported mechanism.

## Legitimate next steps

- Use the official archive/byte-range mechanism (as in `scripts/download_holdout.py`) to materialize the selected sequences. No aggressive retries, no mirrors, no access-control circumvention. Checksums verified, not disabled.
- If the host later denies even archive ranges, escalate through the dataset's official distribution channel (CO3D GitHub / FAIR).
