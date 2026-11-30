"""Locust load-testing script for Edu Track AI Streamlit & health endpoints."""

from __future__ import annotations

from locust import HttpUser, between, task


class EduTrackUser(HttpUser):
    """Simulates concurrent institutional users hitting landing and health endpoints."""

    wait_time = between(1.0, 3.0)

    @task(3)
    def load_dashboard_home(self) -> None:
        self.client.get("/", name="GET / (Landing & Split Login)")

    @task(2)
    def query_analytics_and_predictions(self) -> None:
        self.client.get("/?view=analytics", name="GET /?view=analytics")

    @task(2)
    def check_streamlit_health(self) -> None:
        self.client.get("/_stcore/health", name="GET /_stcore/health")
