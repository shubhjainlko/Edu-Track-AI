# Edu Track AI — Cross-Platform Packaging Guide (Android, iOS, Windows & macOS)

Edu Track AI runs as a responsive Streamlit web application (`student-performance-ai/app.py`) with mobile-friendly viewport styling (`@media (max-width: 768px)` in `ui/styles.py`). For native mobile and desktop distribution, wrap the deployed HTTPS Streamlit URL (recommended) or local server using **Capacitor** (Android & iOS) and **Tauri** (Windows & macOS).

---

## 1. Mobile Apps (Android & iOS via Capacitor)

Config template: [`capacitor/capacitor.config.json`](capacitor/capacitor.config.json)

### Prerequisites
- Node.js 18+ and npm
- **Android:** Android Studio + Android SDK (works on Windows, macOS, and Linux)
- **iOS:** **macOS + Xcode** are strictly required by Apple for iOS simulator builds, device provisioning, and App Store signing.

### Steps
1. Deploy `student-performance-ai/app.py` to an HTTPS host (e.g. Streamlit Community Cloud, Render, or institutional reverse proxy) and set `server.url` in `capacitor/capacitor.config.json` to your HTTPS endpoint.
2. Initialize Capacitor in a clean wrapper directory and copy `capacitor.config.json`:
   ```bash
   npm init -y
   npm install @capacitor/core @capacitor/cli @capacitor/android @capacitor/ios
   npx cap add android
   npx cap add ios   # Requires macOS
   npx cap sync
   ```
3. Open native IDEs to build & sign:
   - `npx cap open android` (Android Studio → APK / AAB)
   - `npx cap open ios` (macOS Xcode → IPA / TestFlight / App Store)

---

## 2. Desktop Apps (Windows & macOS via Tauri)

Config template: [`tauri/tauri.conf.json`](tauri/tauri.conf.json)

### Prerequisites
- Rust toolchain (`rustup`) + Node.js 18+
- **Windows:** WebView2 Runtime + Visual Studio C++ Build Tools (produces `.msi` / `.exe`)
- **macOS:** **macOS + Xcode Command Line Tools** are required to compile and sign `.app` / `.dmg` bundles.

### Steps
1. Point `build.devUrl` / `app.windows[0].url` in `tauri/tauri.conf.json` to your deployed HTTPS URL (or a locally spawned `http://127.0.0.1:8501` sidecar).
2. Run `cargo tauri build` inside a Tauri project initialized with `tauri/tauri.conf.json`.

