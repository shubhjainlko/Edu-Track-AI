# Edu Track AI — Disaster Recovery & Failover Runbook

## 1. Recovery Objectives (RPO & RTO)
- **Recovery Point Objective (RPO):**
  - **PostgreSQL (`DATABASE_URL`):** <= 15 minutes (via managed Neon/PostgreSQL PITR & scheduled snapshots).
  - **Local SQLite (`dataset/edutrack.db`):** <= 24 hours (or on-demand before schema/CSV bulk imports via `src/backup.py`).
- **Recovery Time Objective (RTO):**
  - **Read Failover (`READ_DATABASE_URL` -> Primary / SQLite):** Automatic (< 5 seconds) via `src/failover.py` and `src/db.py::get_read_connection`.
  - **Full Restore:** <= 15 minutes.

## 2. Backup Cadence & Verification
- **Automated / On-Demand SQLite Snapshots:**
  - `create_db_backup(db_path, backup_dir="dataset/backups", keep_last=10)` uses Python's transaction-safe `sqlite3.Connection.backup()` API.
  - Verify every snapshot with `verify_sqlite_backup(backup_path)` (`PRAGMA integrity_check` + core table row counts).
- **PostgreSQL Verification:**
  - Run `verify_postgres_recovery_readiness()` or check **Admin Panel -> System Overview & Health** without exposing connection strings.

## 3. Step-by-Step Recovery Procedures
### A. Database Read Failover
1. If `READ_DATABASE_URL` becomes unreachable, `get_read_connection()` and `resolve_read_target()` automatically route reads to primary `DATABASE_URL` or local SQLite (`EDUTRACK_ALLOW_SQLITE_FAILOVER=1`).
2. Inspect **Admin Panel -> Failover & Subsystem Health** (`get_failover_status()`) to confirm `active_mode` and `last_failover_reason`.

### B. SQLite Snapshot Restore
1. Stop active writes / Streamlit worker if performing a full file swap.
2. Verify the candidate backup:
   ```python
   from src.backup import verify_sqlite_backup, restore_db_backup
   assert verify_sqlite_backup("dataset/backups/edutrack_backup_YYYYMMDD.db")["ok"]
   ```
3. Restore via `restore_db_backup(backup_path, db_path)` and run `init_db(db_path)` to confirm schema alignment.

## 4. Secret & Credential Rotation
- Rotate `DATABASE_URL`, `READ_DATABASE_URL`, `GEMINI_API_KEY`, `YOUTUBE_API_KEY`, and `ERROR_TRACKING_DSN` in `.env` or deployment secrets (never committed to Git).
- All user passwords are stored exclusively as salted **Argon2id** hashes; Admins can trigger individual password resets from **User Management & Privacy**.
