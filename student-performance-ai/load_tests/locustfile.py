"""
load_tests/locustfile.py - Locust Load & Resilience Test Suite for Edu Track AI.

Simulates realistic educator/student/API workflows against a running Edu Track AI
instance or API gateway:
1. Session/health check & login page load
2. Analytics & prediction query endpoints
3. API key-authenticated requests

Usage:
    locust -f student-performance-ai/load_tests/locustfile.py --host=http://localhost:8501
    locust -f student-performance-ai/load_tests/locustfile.py --headless -u 25 -r 5 -t 30s --host=http://localhost:8501
"""

import os
from locust import HttpUser, between, task


class EduTrackUser(HttpUser):
    """Simulated Edu Track AI web/API user."""

    wait_time = between(1.0, 3.0)

    def on_start(self) -> None:
        self.api_key = os.getenv("EDUTRACK_TEST_API_KEY", "")
        self.headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    @task(3)
    def load_dashboard_home(self) -> None:
        """Simulate opening the main Streamlit dashboard and health check."""
        self.client.get("/_stcore/health", name="Health Check")
        self.client.get("/", name="Dashboard Home")

    @task(2)
    def query_analytics_and_predictions(self) -> None:
        """Simulate querying analytics/prediction view or endpoint."""
        with self.client.get(
            "/?view=analytics",
            headers=self.headers,
            name="Analytics & Predictions",
            catch_response=True,
        ) as resp:
            if resp.status_code in (200, 304):
                resp.success()

    @task(1)
    def api_key_protected_check(self) -> None:
        """Simulate API-key authenticated status check."""
        with self.client.get(
            "/_stcore/host-config",
            headers=self.headers,
            name="API Session / Host Config",
            catch_response=True,
        ) as resp:
            if resp.status_code in (200, 401, 403):
                resp.success()
