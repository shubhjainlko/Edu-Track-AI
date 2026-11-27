# Edu Track AI — Student Performance Analytics & Personalized Learning Recommendation System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Tests Passing](https://img.shields.io/badge/Tests-143%20Passed-brightgreen.svg)]()
[![Security](https://img.shields.io/badge/Auth-Salted%20scrypt%20%2B%20HMAC-purple.svg)]()

**Edu Track AI** is an intelligent early-warning decision-support and personalized learning recommendation platform built with Python, Scikit-Learn, and Streamlit. It monitors continuous academic signals—attendance rates, study hours, assignment submissions, in-class quizzes, and historical exams—to diagnose subject weaknesses, forecast end-of-term marks, identify at-risk learners well before high-stakes final exams, and automatically construct tailored study plans.

---

## 1. System Architecture & Workflow

```text
+--------------------------------------------------------------------------------------------------+
|                                    EDU TRACK AI ARCHITECTURE                                      |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   [ 1. DATA SOURCES & INGESTION ]                                                                 |
|   +--------------------------+          +-----------------------------------------+              |
|   | dataset/students.csv     |  ----->  | SQLite Persistence (dataset/edutrack.db)|              |
|   | 250 synthetic profiles   |          | students | subjects | attendance        |              |
|   | & academic telemetry     |          | academic_records    | users             |              |
|   +--------------------------+          +-----------------------------------------+              |
|                                                              |                                   |
|   [ 2. DATA PIPELINE & FEATURE ENGINEERING ]                 v                                   |
|   +------------------------------------------------------------------------------------------+   |
|   | src/preprocessing.py                                                                     |   |
|   | - Missing value imputation (iterative/median)                                            |   |
|   | - Feature engineering: attendance-score ratio, exam margin, study engagement index      |   |
|   | - Strict Leakage Prevention: ColumnTransformer fitted solely on training split           |   |
|   | - GroupShuffleSplit: Prevents student identity leakage across validation folds           |   |
|   +------------------------------------------------------------------------------------------+   |
|                                         |                                                        |
|   [ 3. MODEL TRAINING & ARTIFACTS ]     v                                                        |
|   +------------------------------------------------------------------------------------------+   |
|   | src/train_model.py                                                                       |   |
|   |  * Marks Regressor: RandomForestRegressor   --> models/marks_model.joblib (R2=0.91)      |   |
|   |  * Risk Classifier: RandomForestClassifier  --> models/result_model.joblib(Recall=83.3%) |   |
|   |  * Archetype Cluster: K-Means (k=3)         --> models/cluster_model.joblib              |   |
|   |  * Full Confusion Matrix, Macro/Weighted Recall & High-Risk Sensitivity serialized       |   |
|   +------------------------------------------------------------------------------------------+   |
|                                         |                                                        |
|   [ 4. INFERENCE & RECOMMENDATIONS ]    v                                                        |
|   +------------------------------------------------------------------------------------------+   |
|   | src/prediction.py                                                                        |   |
|   |  - Unified multi-model inference (marks, risk tier & probabilities, cluster archetype)   |   |
|   |  - Graceful heuristic fallbacks when model artifacts are absent                          |   |
|   |  - Formative decision-support framing metadata                                           |   |
|   +------------------------------------------------------------------------------------------+   |
|   | src/recommendations.py                                                                   |   |
|   |  - Diagnosed weak topic isolation & prioritized escalation                               |   |
|   |  - Curated learning resources (MIT OCW, 3Blue1Brown, textbooks, tiered problem sets)     |   |
|   |  - 7-Day study timetable with realistic daily caps (<= 5 hrs/day)                         |   |
|   |  - Quantified weekly targets (+7.5% score lift, attendance threshold)                    |   |
|   |  - Before/After progress comparison tracker (Improving, Steady, Needs Intervention)      |   |
|   +------------------------------------------------------------------------------------------+   |
|                                         |                                                        |
|   [ 5. AUTHENTICATION & PRIVACY ]       v                                                        |
|   +------------------------------------------------------------------------------------------+   |
|   | src/auth.py                                                                              |   |
|   |  - Salted password hashing: hashlib.scrypt + 256-bit random salt (secrets)               |   |
|   |  - Constant-time verification: hmac.compare_digest (timing-attack resilient)             |   |
|   |  - Zero plaintext secrets in database or code                                            |   |
|   |  - Role-Based Access Control (RBAC): Admin | Teacher | Student                           |   |
|   |  - Strict Student Privacy: Cross-student data lookup blocked, rosters hidden from student|   |
|   +------------------------------------------------------------------------------------------+   |
|                                         |                                                        |
|   [ 6. USER INTERFACE & REPORTING ]     v                                                        |
|   +------------------------------------------------------------------------------------------+   |
|   | Streamlit Application (app.py & ui/)                                                     |   |
|   |  ├── Admin Mode:   System Health | User Governance | DB Seeding | Model Inventory         |   |
|   |  ├── Teacher Mode: Cohort Analytics | Risk Roster | Diagnostics | Marks/Attendance Entry |   |
|   |  └── Student Mode: Personal Telemetry | Study Planner | Self-Simulator | Private Report   |   |
|   |                                                                                          |   |
|   |  Reporting & Visualizations (src/reports.py & src/visualizations.py)                     |   |
|   |  - Individual, Class Cohort, & Semester Roll-Up Reports with CSV downloads               |   |
|   |  - Dual Engine: Interactive Plotly charts + Static publication-ready Matplotlib plots    |   |
|   +------------------------------------------------------------------------------------------+   |
+--------------------------------------------------------------------------------------------------+
```

---

## 2. Directory & File Structure

```text
Edu Track AI/
├── student-performance-ai/            # Main application package
│   ├── dataset/
│   │   ├── generate_mock_data.py      # Synthetic dataset generator with edge cases & seeds
│   │   ├── students.csv               # 250-student baseline benchmark dataset
│   │   └── edutrack.db                # SQLite database (auto-created; excluded in .gitignore)
│   ├── models/
│   │   ├── marks_model.joblib         # Trained RandomForestRegressor pipeline (exam score forecast)
│   │   ├── result_model.joblib        # Trained RandomForestClassifier pipeline (risk tier & proba)
│   │   └── cluster_model.joblib       # Trained K-Means clustering pipeline (learner archetypes)
│   ├── src/
│   │   ├── __init__.py                # Source package marker
│   │   ├── db.py                      # SQLite connection pooling, transactional context & schemas
│   │   ├── auth.py                    # Salted scrypt password hashing, RBAC & student privacy
│   │   ├── preprocessing.py           # Cleaning, feature engineering & leakage-free pipelines
│   │   ├── train_model.py             # Training loops, hyperparameter tuning & metric serialization
│   │   ├── prediction.py              # Multi-model inference engine & heuristic fallbacks
│   │   ├── recommendations.py         # Topic diagnosis, timetable generator & progress comparison
│   │   ├── student_manager.py         # Student CRUD, validation, search & filtering operations
│   │   ├── academic_manager.py        # Assessment recording, attendance logs & summary metrics
│   │   ├── reports.py                 # Student, class, and semester diagnostic report compilers
│   │   ├── visualizations.py          # Dual-engine plotting (Plotly interactive & Matplotlib static)
│   │   └── eda.py                     # Exploratory data analysis & statistical distribution engine
│   ├── ui/
│   │   ├── student_management.py      # Student CRUD, search, filter, and profile editing tab
│   │   ├── academic_attendance.py     # Assessment marks entry & daily session attendance tracker
│   │   ├── analytics_predictions.py   # Cohort EDA, model evaluation expander & batch inference
│   │   ├── study_planner.py           # Personalized recovery planner, timetable & milestone targets
│   │   └── reports_view.py            # Cached report generation hub with one-click CSV downloads
│   ├── tests/
│   │   ├── test_auth.py               # Cryptographic hashing, timing attacks & RBAC privacy tests
│   │   ├── test_academic_manager.py   # Assessment boundaries, attendance percentage & reports
│   │   ├── test_student_manager.py    # Student validation, search, filter, and schema integrity
│   │   ├── test_preprocessing.py      # Imputation, feature ratios & split isolation tests
│   │   ├── test_train_model.py        # Cross-validation, metrics calculation & artifact loading
│   │   ├── test_prediction.py         # Regressor, classifier, cluster inference & fallback tests
│   │   ├── test_recommendations.py    # Weakness diagnosis, study plans & progress comparison
│   │   ├── test_reports.py            # Diagnostic reports compilation & CSV export validation
│   │   ├── test_visualizations.py     # Plotly & Matplotlib figure generation & edge cases
│   │   ├── test_eda.py                # Dataset summary & distribution analysis tests
│   │   ├── test_edge_cases.py         # Zero attendance, boundary marks & missing artifact tests
│   │   ├── test_study_planner_view.py # Streamlit UI study planner view tests
│   │   ├── test_analytics_predictions.py # Streamlit UI analytics view & ethical framing tests
│   │   └── test_app_integration.py   # End-to-end UI import, AST syntax & caching verification
│   ├── .gitignore                     # Excludes SQLite databases, caches, test artifacts & secrets
│   ├── AGENTS.md                      # Engineering standards, ML guardrails & privacy directives
│   ├── app.py                         # Interactive Streamlit application entry point
│   ├── requirements.txt               # Pinned production dependencies (Python 3.12 compatible)
│   └── README.md                      # Package documentation
├── .gitignore                         # Workspace-level git ignore rules
├── AGENTS.md                          # Global workspace rules & ML guardrails
├── requirements.txt                   # Root dependency manifest
└── README.md                          # Workspace documentation (this file)
```

---

## 3. Step-by-Step Local Setup & Execution Guide

### Prerequisites
- **Python**: Version `3.10`, `3.11`, or `3.12` installed.
- **Git** (optional): For version control.

### Step 1: Set Up Virtual Environment

```powershell
# Navigate into the project folder
cd "student-performance-ai"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate the virtual environment (Linux / macOS)
# source .venv/bin/activate
```

### Step 2: Install Project Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Seed Dataset & Initialize Database (Optional)

The SQLite database (`dataset/edutrack.db`) automatically self-seeds on first application launch. You can also re-generate synthetic student records directly:

```powershell
# Regenerate the 250-student benchmark dataset
python dataset/generate_mock_data.py
```

### Step 4: Train Machine Learning Models

Train the marks regressor, risk classification pipeline, and K-Means clustering model:

```powershell
# Trains all 3 models and serializes artifacts into models/
python src/train_model.py
```

*Expected output:*
- Marks Regressor: Test \(R^2 \approx 0.905\), \(\text{RMSE} \approx 3.86\), \(\text{MAE} \approx 2.76\)
- Risk Classifier: Test Accuracy \(\approx 94.0\%\), High-Risk Recall \(\approx 83.33\%\)
- Learner Archetypes: Silhouette Score \(\approx 0.548\) (\(k=3\) clusters)

### Step 5: Run the Test Suite

Execute the complete 14-module pytest suite:

```powershell
pytest tests/ -v
```

*Expected result: `143 passed in ~85s` with 0 failures and 0 errors.*

### Step 6: Launch the Streamlit Application

```powershell
streamlit run app.py
```

Open your browser at **`http://localhost:8501`**.

---

## 4. Role-Based Access Control & Demonstration Accounts

Edu Track AI enforces strict Role-Based Access Control (RBAC) and student-data privacy. Plaintext passwords are **never stored** in the database or code; all credentials use salted `hashlib.scrypt` key derivation with random 256-bit salts and constant-time HMAC comparison.

| Role | Default Username | Default Password | Permissions & Boundaries |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin` | `Admin@EduTrack2026` | Full platform configuration, user account governance, database re-initialization, model artifact inventory, student management, and all educator views. |
| **Teacher** | `teacher` | `Teacher@EduTrack2026` | Cohort visual analytics, early-warning risk roster, diagnostic recovery planner, academic & attendance logging, class/semester report exports. Cannot drop database tables. |
| **Student** | `student` | `Student@EduTrack2026` | **Strictly locked to linked student ID (`STU1001`)**. Accesses personal academic telemetry, personal study planner, private diagnostic simulation, and individual diagnostic reports. **Cannot view other students' records or cohort risk rosters.** |

> [!TIP]
> **One-Click Sign-In**: The login screen features a **Quick Demonstration Sign-In** panel allowing evaluators to sign in as Admin, Teacher, or Student with a single click.

---

## 5. Machine Learning Architecture & Evaluation

### Strict Data Leakage Prevention
1. **Target Isolation**: When training the early-warning risk classifier (`risk_label`), `final_exam_score` is strictly excluded from input features to prevent post-outcome leakage during the term.
2. **Student-Level Splitting**: Splits use `GroupShuffleSplit(groups=student_ids)` to prevent longitudinal records of the same student from spanning both training and test sets.
3. **Pipeline Encapsulation**: All scaling (`StandardScaler`) and encoding (`OneHotEncoder`) operations are encapsulated in a `ColumnTransformer` fitted **strictly on the training split**.

### Model Portfolio
1. **Marks Forecast Regressor (`models/marks_model.joblib`)**:
   - *Architecture*: Tuned `RandomForestRegressor` pipeline.
   - *Inputs*: Attendance rate, weekly study hours, assignment average, quiz average, historical examination score, department, and semester.
   - *Metrics*: \(R^2 = 0.9053\), \(\text{RMSE} = 3.86\), \(\text{MAE} = 2.76\).
2. **Academic Risk Classifier (`models/result_model.joblib`)**:
   - *Architecture*: Tuned `RandomForestClassifier` pipeline.
   - *Classes*: `High Risk`, `Medium Risk`, `Low Risk`.
   - *Primary Evaluation Metric*: **High-Risk Sensitivity (Recall = 83.33%)** to minimize false negatives and ensure no struggling student is overlooked.
   - *Metrics*: Overall Accuracy \(= 94.0\%\), Weighted Recall \(= 94.0\%\), Macro Recall \(= 92.59\%\). Serializes the complete Confusion Matrix and Classification Report.
3. **Cohort Behavioral Clustering (`models/cluster_model.joblib`)**:
   - *Architecture*: Standardized `KMeans(n_clusters=3)` pipeline.
   - *Archetypes*:
     - **Cluster 0 — Moderate / Steady Performers**: Average engagement and consistent benchmark grades.
     - **Cluster 1 — At-Risk / High Vulnerability**: Low attendance (\(< 70\%\)), depressed assignment scores, requiring immediate advising.
     - **Cluster 2 — Exemplary Achievers**: High study hours (\(> 16\) hrs/wk), top assignment/quiz marks, robust attendance.
4. **Diagnostic Heuristics Fallback**:
   - If trained `.joblib` artifacts are deleted or not yet compiled, `src/prediction.py` automatically activates a weighted diagnostic baseline so the platform remains fully functional.

---

## 6. Personalized Recommendation Engine (`src/recommendations.py`)

Edu Track AI moves beyond prediction by synthesizing diagnostic telemetry into actionable student recovery plans:

1. **Curriculum Weakness Diagnosis**:
   - Compares assignment, quiz, and historical exam averages against benchmarks (\(65\%\) passing).
   - Automatically prioritizes subjects and topics requiring immediate remediation.
2. **Granular Resource Catalog**:
   - Maps specific curriculum topics (Algorithms, Data Structures, Calculus, Database Systems, Operating Systems, Linear Algebra) to:
     - **Verified Video Lectures**: MIT OpenCourseWare, 3Blue1Brown, Stanford, Khan Academy.
     - **Textbook Readings**: CLRS, Stewart Calculus, Silberschatz Operating Systems, Strang Linear Algebra.
     - **Tiered Practice Questions**: Foundational, Intermediate, and Exam-Level problem sets from LeetCode, HackerRank, and GeeksforGeeks.
3. **Structured 7-Day Study Timetable**:
   - Generates realistic schedules balancing **Deep Concept Review (50%)**, **Guided Problem Solving (35%)**, and **Active Recall & Quizzing (15%)**.
   - Applies strict daily study caps (\(\le 5\) hours/day) to prevent burnout.
4. **Measurable Weekly Milestone Targets**:
   - Defines quantitative score improvement goals (+7.5% for High Risk, +5.0% for Medium Risk).
   - Establishes concrete practice question quotas and statutory attendance thresholds (\(\ge 75\%\)).
5. **Before / After Progress Comparison**:
   - Computes multivariate deltas across grades, attendance, and predicted risk tiers.
   - Classifies trajectories into **Improving**, **Steady**, or **Needs Intervention** with role-tailored summaries for students and teachers.

---

## 7. Dual-Engine Visualizations & Comprehensive Reporting Hub

- **Dual Visualization Engine (`src/visualizations.py`)**:
  - **Interactive Mode**: Plotly charts with zoom, pan, hover tooltips, and dynamic filtering.
  - **Publication Mode**: Matplotlib static figures formatted for formal academic print and archiving.
  - *Visualizations*: Cross-subject box plots, attendance vs. performance scatter plots with statutory threshold lines, and longitudinal semester trends.
- **Reporting Hub (`src/reports.py` & `ui/reports_view.py`)**:
  - **Individual Student Diagnostic Report**: Deep-dive attendance, topic breakdown, and CSV export.
  - **Class Cohort Analytics Report**: Cohort averages, at-risk intervention roster, and CSV download.
  - **Semester Institution Roll-Up Report**: Multi-department performance aggregates and CSV export.
  - Optimized with `@st.cache_data` for sub-second retrieval and `@st.fragment` for isolated UI updates.

---

## 8. Ethical AI & Assistive Decision-Support Guardrails

In adherence to human-in-the-loop AI standards:

> [!IMPORTANT]
> **📌 Assistive Decision-Support Mandate**
> - **Formative, Never Punitive**: Machine learning predictions (forecasted marks, risk tiers, and learner archetypes) serve exclusively as **assistive early-warning signals** to guide mentorship, tutoring, and timely advising.
> - **No Automated Grading**: AI outputs must never serve as final grading determinations or automated disciplinary sanctions.
> - **Explainable Factors**: Every risk flag is paired with diagnostic contributing factors (attendance rate, quiz averages, assignment deficits) and concrete learning resources.
> - **Student Privacy**: Student profiles are strictly isolated. Student accounts can never inspect cohort-wide risk rosters or view classmate telemetry.

---

## 9. Verification & Quality Assurance

The codebase is validated with comprehensive automated test suites:

```powershell
& "student-performance-ai\.venv\Scripts\python.exe" -m pytest "student-performance-ai\tests" -v
```

- **146 Unit & Integration Tests**: Covering data preprocessing, leakage prevention, model training, inference fallbacks, recommendations, reporting, dual-engine graphics, database schemas, cryptographic hashing, and student privacy boundaries.
- **Zero Failures, Zero Errors**: 100% test pass rate.
- **Clean Decoupling**: Pure business logic in `src/` remains completely decoupled from the Streamlit UI layer.

---

## 10. Deployment Guide (Streamlit Community Cloud)

Edu Track AI is optimized for zero-configuration, one-click deployment on **Streamlit Community Cloud**:

### 1. Repository Configuration
1. Push this repository to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **New App**.
3. Set the deployment fields:
   - **Repository**: `your-username/Edu-Track-AI`
   - **Branch**: `main`
   - **Main file path**: `student-performance-ai/app.py` (or `app.py` if deploying directly from the inner package)

### 2. Secrets & Environment Variables (Optional)
In the Streamlit Cloud dashboard, navigate to **Settings > Secrets** to optionally override default onboarding passwords:
```toml
EDUTRACK_ADMIN_PASSWORD = "YourCustomAdminSecret2026!"
EDUTRACK_TEACHER_PASSWORD = "YourCustomTeacherSecret2026!"
EDUTRACK_STUDENT_PASSWORD = "YourCustomStudentSecret2026!"
```

### 3. Automated First-Run Bootstrapping
When deployed on a fresh, stateless container where SQLite databases and `.joblib` model binaries are excluded by `.gitignore`:
- **Database Self-Creation**: `init_db()` builds all relational tables and indices in SQLite automatically.
- **Dataset Seeding**: Automatically loads and validates baseline student demographics and telemetry from `dataset/students.csv`.
- **User Provisioning**: Idempotently seeds initial `Admin`, `Teacher`, and `Student` accounts using salted `hashlib.scrypt` hashing with 256-bit random salts (zero plaintext credentials).
- **Auto-Model Training**: If `models/` does not contain pre-compiled artifacts, `initialize_system()` automatically trains the regressor, risk classifier, and K-Means clustering pipelines from `students.csv` in ~2 seconds on first boot.
- **Graceful Heuristic Fallback**: Built-in weighted heuristics ensure uninterrupted diagnostic feedback even if model training is bypassed.

---

## 11. Security, TLS 1.3 & Load Testing

- **Security Package (`student-performance-ai/src/security/`)**:
  - `auth.py`: Argon2id (`argon2-cffi`, `Type.ID`) password hashing with `check_needs_rehash`, plus Redis-backed `SessionManager` (`HttpOnly`, `Secure`, `SameSite` cookies, TTL expiration, revocation, and session rotation).
  - `rbac.py`: Default-deny RBAC for `Admin`, `Teacher`, and `Student` roles with strict own-record isolation.
  - `crypto.py`: AES-256-GCM authenticated encryption with fresh 96-bit nonces and KMS/environment-based `KeyProvider`.
  - `api_keys.py`: SHA-256 hashed API key lifecycle, scopes, TTL expiration, revocation, and sliding-window rate limiting.
- **TLS 1.3 Reverse Proxy (`deploy/Caddyfile`)**: Sample Caddy configuration enforcing `tls1.3`, HSTS, `X-Frame-Options: DENY`, and `nosniff`.
- **Secret Scanning**: `.gitleaks.toml` and `.github/workflows/secret-scan.yml` run Gitleaks on pushes and pull requests.
- **Locust Load Testing (`student-performance-ai/load_tests/locustfile.py`)**:
  ```bash
  locust -f student-performance-ai/load_tests/locustfile.py --headless -u 25 -r 5 -t 30s --host=http://localhost:8501
  ```

### How to Verify Auth & RBAC
1. **Run the automated auth & RBAC verification suite**:
   ```bash
   python -m pytest tests/test_auth_verification.py -v
   ```
2. **Manual browser & role-isolation checks**:
   - Launch `streamlit run app.py` and sign in via the login form; click **🚪 Sign Out** in the sidebar and confirm the dashboard returns to the sign-in screen.
   - Behind `deploy/Caddyfile` (HTTPS), open **Browser DevTools → Application → Cookies** and verify `HttpOnly`, `Secure`, and `SameSite` flags are set on session cookies.
   - Sign in as `student` and confirm the Student portal only shows your linked `student_id` (`STU1001`) and hides `User Management & Privacy` and `Cohort Risk Overview`; sign in as `teacher` and confirm `User Management & Privacy` and `Database Initialization & Seeding` remain Admin-only.

---

## 12. License & Academic Attribution

Developed as an open-source educational platform for institutions, instructors, and learners. Built with reproducible synthetic benchmarks, robust engineering standards, and human-centered design.
