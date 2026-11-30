# Edu Track AI — CAP Theorem, Partition Tolerance & Horizontal/Vertical Scaling

## 1. CAP Theorem Trade-Offs (`src/cap_policy.py`)
During a network or database partition (`is_partitioned=True`), Edu Track AI applies operation-specific CAP policies via `evaluate_partition_mode(operation_type, is_partitioned, cache_available)`:

- **Consistency-First (`CP`) Operations**:
  - Applies to `auth_login`, `auth_password_reset`, `marks_write`, `attendance_write`, `intervention_write`, `user_admin`, and `audit_write`.
  - **Behavior during partition:** Rejects unsafe partial writes (`action="reject_503"`) so marks, attendance, and credentials cannot diverge or suffer split-brain corruption.
- **Availability / Graceful Degradation (`AP`) Operations**:
  - Applies to `dashboard_read`, `recommendations_read`, `analytics_read`, `study_materials_read`, and `export_cached_read`.
  - **Behavior during partition:** Serves cached/stale data (`action="serve_cached"`, `stale=True`) when `cache_available=True`, with a clear UI notice that data is cached until the primary database reconnects.

## 2. Vertical Scaling (Single-Node Capacity)
- **Compute & Memory:** Increase Streamlit worker vCPU/RAM for larger scikit-learn batch inference (`predict_batch`) and `Argon2id` concurrency (`memory_cost=65536` KiB per login).
- **Storage & IOPS:** Use SSD/NVMe storage for SQLite WAL/backups or provisioned IOPS on managed PostgreSQL.
- **Connection Pooling (`src/db.py::get_pool_config`):**
  - `pool_pre_ping=True` validates pooled connections before checkout.
  - Tune `DB_POOL_SIZE` (default `5`), `DB_MAX_OVERFLOW` (default `10`), `DB_POOL_TIMEOUT` (default `30s`), and `DB_POOL_RECYCLE` (default `1800s`).

## 3. Horizontal Scaling (Multi-Worker, Replicas, Sharding & Partitioning)
- **Stateless Workers & Load Balancing:**
  - [`deploy/nginx_lb.conf`](nginx_lb.conf) configures `ip_hash` sticky sessions, WebSocket upgrade headers for `/_stcore/stream`, `/_stcore/health` checks, and `limit_req` throttling.
  - Swap `InMemorySessionStore` in `app.py` for `RedisSessionStore` (`src/security/auth.py`) when running multiple Streamlit workers.
- **Read Replicas (`src/failover.py` & `src/db.py::get_read_connection`):**
  - Set `READ_DATABASE_URL` to route read-heavy analytics/dashboard queries to a PostgreSQL read replica, with automatic failover to primary `DATABASE_URL` or local SQLite.
- **Database Indexing (`src/db_scaling.py::ensure_scaling_indexes`):**
  - Idempotent B-tree indexes on `students(student_id, section, department)`, `academic_records(student_id, subject_code)`, `attendance_records(student_id, session_date)`, and `audit_logs(created_at)`.
- **Table Partitioning (`src/db_scaling.py::build_partition_ddl`):**
  - Declarative PostgreSQL `RANGE` (by `session_date` / `recorded_date` / `created_at`) and `LIST` (by `subject_code`) partitioning DDL for high-growth tables.
- **Logical Sharding (`src/db_scaling.py::resolve_shard_key` & `get_shard_engine`):**
  - Deterministic shard routing across `Cluster-1`..`Cluster-5` and `Sec-A`..`Sec-C` (`SHARD_1_DATABASE_URL`..`SHARD_5_DATABASE_URL`) with automatic fallback to primary/SQLite.
- **Denormalization (`student_performance_summary`):**
  - `refresh_student_performance_summary()` pre-aggregates attendance %, assessment averages, and risk/cluster indicators for fast cohort dashboards.
- **Load Testing:** Run Locust using [`load_tests/locustfile.py`](../load_tests/locustfile.py).
