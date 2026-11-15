# Theory: SSD, NAND, controller, SMART, SATA vs NVMe

Background for practical assignment (stage 1). Sources listed at the end.

## 1. What is an SSD

**SSD (Solid State Drive)** - a storage device without moving parts: data is stored
in flash memory **NAND**, and control is performed by a **controller** with firmware.
Instead of magnetic platters and heads - an array of memory cells, an address
translation table, and wear-leveling algorithms.

SSD composition:

| component | role |
|---|---|
| NAND chips | data storage (SLC/MLC/TLC/QLC) |
| Controller | protocol (NVMe/SATA), ECC, FTL, management |
| DRAM/SRAM cache | FTL table, write buffers (not present on all - DRAM-less SSD) |
| Firmware | wear-leveling, GC, TRIM, bad-block management |
| Power supply/independent memory | FTL copy for safe power-off (FTL cache) |

## 2. NAND memory

- **Cell types** (bits per cell): SLC (1 bit, ~100k P/E), MLC (2, ~10k),
  TLC (3, ~3k), QLC (4, ~1k). More bits -> cheaper capacity, but fewer
  **erase cycles (P/E)** and lower speed/reliability.
- **Write principle**: writes go in pages (4-16 KB), erase in blocks (several MB).
  You cannot overwrite a cell "in place" - you must first erase the block.
- **Retention**: data holds due to charge in transistors; charge degrades over time
  and with each P/E cycle. Hence the "storage life of an off SSD" and the dependence
  of reliability on wear.
- **Wear and alignment**: the controller distributes writes across all blocks
  (**wear-leveling**) so the resource is consumed evenly.
- **Over-provisioning (OP)**: part of the NAND is hidden from the user (usually 7-28%)
  - reserve for replacing bad blocks and speeding up GC. Important for recovery:
  "old" data may remain in the OP zone.
- **Metrics**: **TBW** (how many TB can be written under warranty), **DWPD**
  (how many times the disk can be rewritten per day during warranty).

## 3. Controller and firmware

- **FTL (Flash Translation Table)**: a table mapping LBA (user addresses) to physical
  addresses in NAND. Its behavior explains why "deleted files" on SSD are often
  unrecoverable: after TRIM the controller marks pages as free, and GC then
  physically erases them.
- **ECC / LDPC**: error correction codes; as the drive wears, LDPC operates at the
  limit - hence the **media_errors** field in SMART (uncorrectable read errors).
- **Bad-block management**: blocks fail out of the spare pool (spare blocks),
  hence the `available_spare` metric and its threshold.
- **Garbage Collection (GC)**: collects free pages, merges blocks.
- **TRIM**: OS command "these data no longer exist" -> the controller pre-prepares
  pages for erasure and does not waste resource on garbage copy.
- **Safe power-off**: FTL cache is flushed; **unsafe shutdowns** in SMART -
  counter of emergency power-offs (risk of FTL desync).

## 4. SMART

**SMART** (Self-Monitoring, Analysis and Reporting Technology) - an internal drive
diagnostics system: the controller maintains counters and thresholds, and programs
(`smartctl`, `nvme`) read them.

### Key SATA attributes (ATA SMART)

| ID | Name | Meaning |
|---|---|---|
| 5 | Reallocated_Sector_Ct | sectors moved to reserve |
| 9 | Power_On_Hours | hours of operation |
| 194/199 | Temperature | temperature |
| 197 | Pending_Sector | unstable sectors (awaiting verification) |
| 198 | Offline_Uncorrectable | uncorrectable on read |
| 173/233/231 | Wear/Life Left | wear / remaining SSD resource |
| 241/242 | Host Writes | total host writes |
| 233-242 (vendor) | SSR/program/erase fail | NAND operation errors |

Normalized value (value) - "higher is better", raw - "raw" number.
Attributes with value below **thresh** are considered alarming.

### NVMe SMART/Health Log (page 02h)

Fields instead of attribute numbers:

- `critical_warning` - bitmask: 0) spare below threshold, 1) overheating, 2) reliability
  degradation, 3) controller in read-only mode, 4) non-volatile memory failure;
- `percentage_used` - resource wear in % (can exceed 100);
- `available_spare` / `available_spare_threshold` - reserve blocks and threshold;
- `media_errors` / `num_err_log_entries` - uncorrectable errors;
- `data_units_read/written` - read/write volume (1 data unit = 512,000 bytes);
- `power_on_hours`, `power_cycles`, `unsafe_shutdowns`, `temperature`.

Difference from SATA: fields are standardized for all NVMe drives, SATA attributes
depend partially on the vendor.

### State assessment in smartly-rs

`smartctl -j -a` (SATA and NVMe) or `nvme smart-log` -> a single `Health` structure
→ 8 normalized features → ML model + expert rules.

## 5. SATA vs NVMe

| | SATA (AHCI) | NVMe (PCIe) |
|---|---|---|
| Bus | SATA III (6 Gbit/s, ~550 MB/s) | PCIe (x4 Gen3 ~3.5 GB/s, Gen4 ~7 GB/s) |
| Protocol | AHCI: designed for HDD | NVMe: designed for flash |
| Command queue | 1 queue, up to 32 requests | up to 64,000 queues x 64,000 commands |
| Latency | higher (AHCI workarounds) | lower (direct PCIe path) |
| Form factors | 2.5", mSATA, M.2 (B+M key) | M.2 (M key), U.2, PCIe cards |
| Power management | limited | multilevel states |
| Sanitize/Secure Erase | ATA Secure Erase / Sanitize (ACS-3+) | Format NVM + Sanitize (crypto/block/overwrite erase) |

Practical consequence: NVMe drives behave differently on failures (commands
`nvme format`, `nvme sanitize` instead of `hdparm --security-erase`), so smartly-rs
selects diagnostic and erase methods based on the device transport.

## 6. Data erasure on SSD without recovery possibility

- **TRIM + discard** - "logical" erasure: data is inaccessible via the FS, but physical
  pages (and OP zone) may remain. Usually insufficient for forensic protection,
  sufficient for quick "cleaning".
- **ATA Secure Erase / ATA Sanitize (SATA)**: the controller erases all pages, including
  reserve zones. Reliable.
- **NVMe Format NVM (--ses=1 user-data / --ses=2 crypto) and Sanitize)
  (-a 1 block erase, -a 2 crypto erase, -a 3 overwrite)**: standard NVMe commands;
  crypto-erase destroys encryption keys - data becomes unreadable immediately.
- **Encryption (SED/LUKS)**: the fastest way - destroy the key
  (`cryptsetup luksKillSlot`, SED key erasure). Recovery is impossible, even if
  physical pages remain.
- **Why `shred` on SSD is bad**: wear-leveling mixes physical addresses, writes
  "over" do not guarantee overwriting old pages.

## 7. Data recovery from SSD

1. Read as little as possible: each read of a dying block is stress.
2. Take an **image** (`ddrescue`) from another machine, directly, without USB bridges.
3. Damaged disk: several ddrescue passes, on physical controller failure - a lab
   (PC-3000, DeepSpar).
4. Deleted files: on an SSD with TRIM they are usually **unrecoverable** - this is normal
   behavior, not a malfunction.
5. Always - backup in advance (3-2-1: 3 copies, 2 media, 1 off-site).

## Sources

- NVMe Base Specification (SMART / Health Information log page 02h, Format NVM,
  Sanitize) - nvmexpress.org.
- smartmontools manual: `smartctl(8)`, JSON output, ATA attributes -
  https://www.smartmontools.org/
- AHCI/ACS ATA spec (Secure Erase, Sanitize Device) - T13.
- Backblaze Drive Stats (SSD/HDD failure statistics) -
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
- MS TechNet SSD wear/over-provisioning FAQ, Western Digital KB (TRIM, GC).
- Utilities: `lsblk(8)`, `hdparm(8)`, `nvme-cli(1)`, `ddrescue(1)`.
