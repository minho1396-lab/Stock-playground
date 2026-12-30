"""Run via uvicorn dashboard_server:app --no-proxy-headers behind Tailscale Serve."""
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st
from dashboard_sessions import Dashboard, Sessions

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT/".env")
os.environ["MINHO_AUTH_GATEWAY"]="1"
app = Dashboard(st.App(ROOT/"app.py"),os.environ["MINHO_DASH_HOST"],
                Sessions(ROOT/"data"/"dashboard_sessions.sqlite3"),
                os.getenv("APP_ACCESS_PASSWORD","").strip())

